"""Per-kernel GPU time and DRAM traffic with Nsight Compute.

For each contestant, runs one forward pass (after compilation and warm-up) under `ncu`,
restricted to that single call with cudaProfilerStart/Stop, and records per kernel:

  time_us     gpu__time_duration.sum
  read_MB     dram__bytes_read.sum
  write_MB    dram__bytes_write.sum

ncu replays each kernel in isolation with caches flushed, so these are cold-cache,
per-kernel numbers: they add up to more than the steady-state latency in bench.py,
but they are comparable across compilers and show where each one spends time and bytes.

Writes results/adhoc/ncu_<scope>_<B>x<T>.csv (or --out) and prints a per-contestant summary.

Usage:
    uv run scripts/2_fusion_analysis/profile_kernels.py --scope block --shape 4x512
    # PyTorch matmuls through autotuned cuBLASLt (TunableOp), as XLA does:
    uv run scripts/2_fusion_analysis/profile_kernels.py --contestants torch_compile --torch-blas cublaslt \
        --torch-tunableop 8 --tag tunableop
Needs ncu on PATH, in $NCU, or under /opt/nvidia/nsight-compute/.
"""

import argparse
import csv
import glob
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

METRICS = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum"]
# Tensor-core utilization on Hopper: wgmma (gmma) and mma.sync (hmma) pipes, % of peak while the SM
# is active. Asked for only on sm_90; if this ncu doesn't know them, the profile is taken without.
TC_METRICS = ["sm__pipe_tensor_op_gmma_cycles_active.avg.pct_of_peak_sustained_active",
              "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"]
CONTESTANTS = ("torch_eager", "torch_compile", "jax_jit", "own_compile", "torchax_jit")
ALL_CONTESTANTS = CONTESTANTS + ("torch_compile_cudagraphs", "own_tk", "own_tk_attn")


def find_ncu() -> str:
    if os.environ.get("NCU"):
        return os.environ["NCU"]
    if (p := shutil.which("ncu")):
        return p
    found = sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu"))
    if not found:
        sys.exit("ncu not found: put it on PATH or set NCU=/path/to/ncu")
    return found[-1]


def child(contestant: str, scope: str, batch: int, seq: int, blas: str, tunableop: int, model: str) -> None:
    """Runs inside ncu: compile, warm up, then profile exactly one call."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import torch

    from fusion_lab.bench import Models, _inputs, configure_torch_blas, make_runner

    configure_torch_blas(blas, tunableop)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    jax.config.update("jax_default_matmul_precision", "highest")

    from fusion_lab import models as model_registry
    models = Models.__new__(Models)
    models.spec = model_registry.get(model)
    if contestant != "jax_jit":
        models.torch_model = models.spec.load()
    else:
        from fusion_lab.models import gpt2_jax as jax_gpt2
        params = jax_gpt2.load_params()
        models.jax_params = params if scope == "model" else {"blocks": [params["blocks"][0]]}

    run = make_runner(contestant, scope, models, _inputs(scope, batch, seq, model=model))
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    run()
    torch.cuda.profiler.stop()


def _hopper() -> bool:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        return out.strip().startswith("9.")
    except OSError:
        return False


def profile(ncu: str, contestant: str, scope: str, batch: int, seq: int,
            blas: str, tunableop: int, model: str = "gpt2") -> list[dict]:
    if _hopper():
        try:
            return _profile(ncu, contestant, scope, batch, seq, blas, tunableop, model, METRICS + TC_METRICS)
        except SystemExit:
            print("ncu failed with the tensor-core metrics; profiling without them", file=sys.stderr)
    return _profile(ncu, contestant, scope, batch, seq, blas, tunableop, model, METRICS)


def _tc(r: dict) -> float | None:
    vals = [float(r[m]) for m in TC_METRICS if r.get(m) not in (None, "", "n/a")]
    return round(sum(vals), 2) if vals else None


def _profile(ncu: str, contestant: str, scope: str, batch: int, seq: int,
             blas: str, tunableop: int, model: str, metrics: list[str]) -> list[dict]:
    cmd = [ncu, "--profile-from-start", "off", "--metrics", ",".join(metrics),
           "--csv", "--print-units", "base", "--page", "raw",
           sys.executable, __file__, "--child", contestant, "--scope", scope, "--shape", f"{batch}x{seq}",
           "--torch-blas", blas, "--torch-tunableop", str(tunableop), "--model", model]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          env={**os.environ, "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1"})
    lines = [l for l in proc.stdout.splitlines() if l.startswith('"')]
    if proc.returncode != 0 or not lines:
        sys.stderr.write(proc.stdout[-3000:] + proc.stderr[-3000:])
        sys.exit(f"ncu failed for {contestant}")
    rows = list(csv.DictReader(io.StringIO("\n".join(lines))))
    rows = [r for r in rows if r.get("ID", "").isdigit()]  # drop the units row
    return [{
        "contestant": contestant,
        "idx": i,
        "kernel": r["Kernel Name"],
        "grid": r.get("Grid Size", ""),
        "block": r.get("Block Size", ""),
        "time_us": float(r["gpu__time_duration.sum"]) / 1e3,
        "read_MB": float(r["dram__bytes_read.sum"]) / 1e6,
        "write_MB": float(r["dram__bytes_write.sum"]) / 1e6,
        "tensor_pct": _tc(r),
    } for i, r in enumerate(rows)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", help="gpt2 | smollm2 | bert")
    parser.add_argument("--scope", choices=["block", "model"], default="block")
    parser.add_argument("--shape", default="4x512")
    parser.add_argument("--contestants", nargs="+", choices=ALL_CONTESTANTS, default=list(CONTESTANTS))
    parser.add_argument("--torch-blas", choices=["default", "cublas", "cublaslt"], default="default")
    parser.add_argument("--torch-tunableop", type=int, default=0, metavar="N")
    parser.add_argument("--tag", default="", help="suffix for the output CSV name")
    parser.add_argument("--out", type=Path, default=None,
                        help="output CSV (default results/adhoc/ncu_<scope>_<shape>[_tag].csv)")
    parser.add_argument("--child", choices=ALL_CONTESTANTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    batch, seq = (int(v) for v in args.shape.lower().split("x"))

    if args.child:
        child(args.child, args.scope, batch, seq, args.torch_blas, args.torch_tunableop, args.model)
        return 0

    ncu = find_ncu()
    rows = []
    print(f"{'contestant':<14} {'kernels':>7} {'sum time ms':>11} {'read MB':>9} {'write MB':>9}")
    for c in args.contestants:
        r = profile(ncu, c, args.scope, batch, seq, args.torch_blas, args.torch_tunableop, args.model)
        rows += r
        print(f"{c:<14} {len(r):>7} {sum(x['time_us'] for x in r) / 1e3:>11.3f} "
              f"{sum(x['read_MB'] for x in r):>9.1f} {sum(x['write_MB'] for x in r):>9.1f}")

    out = args.out or Path(f"results/adhoc/ncu_{args.scope}_{batch}x{seq}{'_' + args.tag if args.tag else ''}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
