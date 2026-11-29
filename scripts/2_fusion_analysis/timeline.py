"""Per-forward-pass GPU timeline: busy time, gaps between kernels, overhead outside them.

Nsight Systems records no GPU activity under WSL2 (CUDA API calls only), so this uses the
same CUPTI activity records through torch.profiler. CUPTI is process-wide, so XLA's kernels
are captured too. A tiny marker kernel (torch.cuda._sleep) before each call, outside the
timed region, splits the kernel stream into calls. For each contestant, after warm-up, it profiles `--iters` calls (each
synchronized, as in bench.py) and splits the kernel stream into calls. Per call:

  wall_ms     host wall time of the call (perf_counter, includes synchronization)
  span_ms     first kernel start -> last kernel end on the GPU
  busy_ms     sum of kernel durations inside the span
  gaps_ms     span - busy: GPU idle between kernels, waiting for the host to launch
  outside_ms  wall - span: before the first kernel (dispatch, launch) and after the last (sync)

Writes results/adhoc/timeline_<scope>_<B>x<T>[_tag].json (or --out) and, with --trace, a Chrome/Perfetto
trace per contestant (open in https://ui.perfetto.dev).

Usage:
    uv run scripts/2_fusion_analysis/timeline.py --scope block --shape 4x512
    uv run scripts/2_fusion_analysis/timeline.py --scope block --shape 4x512 --torch-blas cublaslt --torch-tunableop 8 --tag tunableop
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

CONTESTANTS = ("torch_eager", "torch_compile", "jax_jit", "own_compile", "torchax_jit")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", help="gpt2 | smollm2 | bert")
    parser.add_argument("--scope", choices=["block", "model"], default="block")
    parser.add_argument("--shape", default="4x512")
    parser.add_argument("--contestants", nargs="+", choices=CONTESTANTS + ("torch_compile_cudagraphs", "own_tk", "own_tk_attn"), default=list(CONTESTANTS))
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--torch-blas", choices=["default", "cublas", "cublaslt"], default="default")
    parser.add_argument("--torch-tunableop", type=int, default=0, metavar="N")
    parser.add_argument("--xla-flags", default="", help="extra XLA_FLAGS, e.g. --xla_gpu_enable_command_buffer=")
    parser.add_argument("--tag", default="")
    parser.add_argument("--trace", type=Path, default=None, help="directory for Perfetto traces")
    parser.add_argument("--out", type=Path, default=None,
                        help="output JSON (default results/adhoc/timeline_<scope>_<shape>[_tag].json)")
    args = parser.parse_args()

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")
    if args.xla_flags:
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + args.xla_flags).strip()
    import jax
    import torch
    from torch.profiler import ProfilerActivity, profile

    from fusion_lab.bench import Models, _inputs, configure_torch_blas, is_gpu_event, make_runner

    configure_torch_blas(args.torch_blas, args.torch_tunableop)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    jax.config.update("jax_default_matmul_precision", "highest")

    batch, seq = (int(v) for v in args.shape.lower().split("x"))
    models = Models(model=args.model)
    x_np = _inputs(args.scope, batch, seq, model=args.model)
    results = {}

    for c in args.contestants:
        run = make_runner(c, args.scope, models, x_np)
        for _ in range(args.warmup):
            run()
        walls = []
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(args.iters):
                # Marker kernel between calls: splits the kernel stream exactly, outside the timing.
                torch.cuda._sleep(1)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                run()
                walls.append((time.perf_counter() - t0) * 1e3)
        if args.trace:
            args.trace.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(str(args.trace / f"{args.scope}_{args.shape}_{c}{'_' + args.tag if args.tag else ''}.json"))

        events = sorted(
            (e.time_range.start, e.time_range.end, e.name) for e in prof.events()
            if is_gpu_event(e) and not e.name.startswith(("Memset", "Memcpy")))
        groups, cur = [], None
        for ev in events:
            if "spin_kernel" in ev[2]:
                cur = []
                groups.append(cur)
            elif cur is not None:
                cur.append(ev)
        if len(groups) != args.iters or len({len(g) for g in groups}) != 1:
            print(f"note: {c}: kernels per call vary: {[len(g) for g in groups]}")
        per_call = round(statistics.median(len(g) for g in groups))
        calls = []
        for i, ks in enumerate(groups):
            span = (ks[-1][1] - ks[0][0]) / 1e3
            busy = sum(e - s for s, e, _ in ks) / 1e3
            gaps = sorted(((ks[j + 1][0] - ks[j][1]) / 1e3, ks[j][2], ks[j + 1][2]) for j in range(len(ks) - 1))
            calls.append({"wall": walls[i], "span": span, "busy": busy, "gaps": span - busy,
                          "outside": walls[i] - span, "largest_gap": gaps[-1] if gaps else None})
        med = lambda k: statistics.median(cl[k] for cl in calls)
        r = {"kernels_per_call": per_call, **{f"{k}_ms": med(k) for k in ("wall", "span", "busy", "gaps", "outside")},
             "largest_gap_ms": calls[len(calls) // 2]["largest_gap"][0],
             "largest_gap_between": calls[len(calls) // 2]["largest_gap"][1:]}
        r["mean_gap_us"] = 1e3 * r["gaps_ms"] / max(per_call - 1, 1)
        results[c] = r
        print(f"{c:<14} kernels={per_call:>4}  wall={r['wall_ms']:8.3f}  span={r['span_ms']:8.3f}  "
              f"busy={r['busy_ms']:8.3f}  gaps={r['gaps_ms']:7.3f} (mean {r['mean_gap_us']:5.1f} us)  "
              f"outside={r['outside_ms']:6.3f}  ms")

    out = args.out or Path(f"results/adhoc/timeline_{args.scope}_{batch}x{seq}{'_' + args.tag if args.tag else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(args) | {"trace": str(args.trace), "out": os.path.relpath(out), "XLA_FLAGS": os.environ.get("XLA_FLAGS", "")}, "results": results}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
