"""JAX's fixed per-call cost: a trivial jitted function at growing output sizes.

The timeline (timeline.py) shows every jax.jit call paying ~1-2 ms outside its kernels. This
isolates that cost from the model: `jax.jit(lambda x: x + 1)` launches one tiny elementwise
kernel, so the wall time of a synchronized call is almost all dispatch + synchronization.

For each allocator setting (each in a fresh process, since XLA reads them at start-up) and
each output size, it times --iters calls after warm-up, in two variants:

  hold   the previous output stays alive until the next call returns (out = f(x))
  free   the output is deleted explicitly before the next call

and records median and p90 wall time per call. As a lower bound it also times the same
calls back to back with a single synchronization at the end ("pipelined"): the cost per call
when nothing waits for the result.

Writes JSON (default results/adhoc/jax_overhead.json).

Usage:
    uv run scripts/2_fusion_analysis/jax_overhead.py
    uv run scripts/2_fusion_analysis/jax_overhead.py --sizes-mb 1 2 4 8 --settings bfc platform
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

# name -> environment for the child process
SETTINGS = {
    "bfc": {"XLA_PYTHON_CLIENT_ALLOCATOR": "default", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
    "bfc_prealloc": {"XLA_PYTHON_CLIENT_ALLOCATOR": "default", "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
                     # A quarter of the GPU: under WSL2 the Windows desktop holds part of it.
                     "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.25"},
    "platform": {"XLA_PYTHON_CLIENT_ALLOCATOR": "platform", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
    "cuda_async": {"XLA_PYTHON_CLIENT_ALLOCATOR": "cuda_async", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
}
DEFAULT_SIZES_MB = [0.25, 0.5, 1, 2, 3, 4, 6, 8, 16, 32]


def child(sizes_mb: list[float], iters: int, warmup: int) -> list[dict]:
    import jax
    import jax.numpy as jnp

    f = jax.jit(lambda x: x + 1)
    rows = []
    for mb in sizes_mb:
        n = int(mb * 2**20 / 4)
        x = jnp.zeros((n,), jnp.float32)
        jax.block_until_ready(f(x))
        row = {"size_mb": mb}
        for variant in ("hold", "free"):
            out = None
            for _ in range(warmup):
                out = jax.block_until_ready(f(x))
                if variant == "free":
                    out.delete()
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                out = jax.block_until_ready(f(x))
                times.append((time.perf_counter() - t0) * 1e3)
                if variant == "free":
                    out.delete()
            times.sort()
            row[f"{variant}_median_ms"] = statistics.median(times)
            row[f"{variant}_p90_ms"] = times[int(0.9 * (len(times) - 1))]
            del out
        # Throughput bound: many calls back to back, one sync at the end. Approximates the
        # per-call GPU + launch cost without the per-call synchronization.
        outs = [f(x) for _ in range(5)]
        jax.block_until_ready(outs)
        t0 = time.perf_counter()
        for _ in range(iters):
            outs.append(f(x))
            outs.pop(0)
        jax.block_until_ready(outs)
        row["pipelined_ms_per_call"] = (time.perf_counter() - t0) * 1e3 / iters
        del outs, x
        rows.append(row)
        print(f"  {mb:>6g} MB  hold {row['hold_median_ms']:.3f}  free {row['free_median_ms']:.3f}  "
              f"pipelined {row['pipelined_ms_per_call']:.3f} ms", flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes-mb", type=float, nargs="+", default=DEFAULT_SIZES_MB)
    parser.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/adhoc/jax_overhead.json"))
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        print(json.dumps(child(args.sizes_mb, args.iters, args.warmup)), file=sys.stderr)
        return 0

    results, failed = {}, {}
    for name in args.settings:
        print(f"{name}: {SETTINGS[name]}", flush=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("XLA_PYTHON_CLIENT_")}
        proc = subprocess.run([sys.executable, __file__, "--child", "--iters", str(args.iters),
                               "--warmup", str(args.warmup), "--sizes-mb", *map(str, args.sizes_mb)],
                              env={**env, **SETTINGS[name]}, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr[-3000:])
            print(f"  {name} failed (exit {proc.returncode}), recorded in 'failed'")
            failed[name] = {"env": SETTINGS[name], "exit": proc.returncode,
                            "error": next((l for l in proc.stderr.splitlines() if "Error" in l or "error" in l), "")[:300]}
            continue
        results[name] = {"env": SETTINGS[name], "rows": json.loads(proc.stderr.strip().splitlines()[-1])}

    import jax  # only for the version
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"jax": jax.__version__, "iters": args.iters, "warmup": args.warmup,
                                    "function": "jax.jit(lambda x: x + 1), float32 vector",
                                    "settings": results, "failed": failed}, indent=2))
    print(f"wrote {args.out}")
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
