"""Per-step GPU time of the own compiler under Nsight Compute: the estimator's calibration.

Compiles the model with the given optimization flags, warms up, then profiles one call
under ncu with a marker kernel (torch.cuda._sleep) before every step of the plan, so each
kernel is attributed to its step (a library call can launch several kernels: split-K,
cuBLASLt epilogues). Writes one CSV row per kernel, markers included.

Usage:
    uv run scripts/6_guided_optimization/profile_steps.py --options none --out results/adhoc/steps_none.csv
    uv run scripts/6_guided_optimization/profile_steps.py --options all --torch-blas cublaslt --torch-tunableop 8 \
        --out results/adhoc/steps_all.csv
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


def find_ncu() -> str:
    if os.environ.get("NCU"):
        return os.environ["NCU"]
    if (p := shutil.which("ncu")):
        return p
    found = sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu"))
    if not found:
        sys.exit("ncu not found: put it on PATH or set NCU=/path/to/ncu")
    return found[-1]


def child(args, batch: int, seq: int) -> None:
    import torch

    from fusion_lab import compiler
    from fusion_lab.bench import configure_torch_blas
    from fusion_lab import models as model_registry
    from fusion_lab import precision

    configure_torch_blas(args.torch_blas, args.torch_tunableop)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = model_registry.get(args.model)
    model = spec.load()
    module = model if args.scope == "model" else spec.block(model)
    x = precision.torch_input(spec.inputs(args.scope, batch, seq))
    c = compiler.compile(module, (x,), options=args.options)
    with torch.no_grad():
        for _ in range(3):
            c(x)
        torch.cuda.synchronize()
        c.executable.marker = lambda: torch.cuda._sleep(1)
        torch.cuda.profiler.start()
        c(x)
        torch.cuda.profiler.stop()
        torch.cuda.synchronize()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--options", default="all")
    parser.add_argument("--model", default="gpt2", help="gpt2 | smollm2 | bert")
    parser.add_argument("--scope", choices=["block", "model"], default="model")
    parser.add_argument("--shape", default="4x512")
    parser.add_argument("--torch-blas", choices=["default", "cublas", "cublaslt"], default="default")
    parser.add_argument("--torch-tunableop", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    batch, seq = (int(v) for v in args.shape.lower().split("x"))
    if args.child:
        child(args, batch, seq)
        return 0

    cmd = [find_ncu(), "--profile-from-start", "off", "--metrics", ",".join(METRICS),
           "--csv", "--print-units", "base", "--page", "raw",
           sys.executable, __file__, "--child", "--options", args.options, "--scope", args.scope,
           "--shape", args.shape, "--model", args.model, "--torch-blas", args.torch_blas, "--torch-tunableop", str(args.torch_tunableop),
           "--out", str(args.out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l for l in proc.stdout.splitlines() if l.startswith('"')]
    if proc.returncode != 0 or not lines:
        sys.stderr.write(proc.stdout[-3000:] + proc.stderr[-3000:])
        return 1
    rows = [r for r in csv.DictReader(io.StringIO("\n".join(lines))) if r.get("ID", "").isdigit()]
    out = [{"idx": i, "kernel": r["Kernel Name"], "grid": r.get("Grid Size", ""), "block": r.get("Block Size", ""),
            "time_us": float(r["gpu__time_duration.sum"]) / 1e3,
            "read_MB": float(r["dram__bytes_read.sum"]) / 1e6, "write_MB": float(r["dram__bytes_write.sum"]) / 1e6}
           for i, r in enumerate(rows)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    marks = sum("spin_kernel" in r["kernel"] for r in out)
    work = [r for r in out if "spin_kernel" not in r["kernel"]]
    print(f"{args.options}: {marks} steps, {len(work)} kernels, {sum(r['time_us'] for r in work) / 1e3:.3f} ms")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
