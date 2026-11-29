"""Benchmark PyTorch eager, torch.compile, jax.jit, the own compiler and torchax on one model (--model).

Usage:
    uv run scripts/1_baseline/bench.py                       # block and full model, default shapes
    uv run scripts/1_baseline/bench.py --scope block --shapes 1x128 8x128
    uv run scripts/1_baseline/bench.py --out results/adhoc/bench.json

    # Stage 2 experiments (see docs/2_fusion_analysis/kernel_profile.md):
    uv run scripts/1_baseline/bench.py --scope model --shapes 4x512 --xla-autotune-level 0 --out /tmp/a.json
    uv run scripts/1_baseline/bench.py --scope model --shapes 4x512 --torch-blas cublaslt --out /tmp/b.json
    uv run scripts/1_baseline/bench.py --scope model --shapes 4x512 --contestants torch_compile_autotune \
        --torch-blas cublaslt --out /tmp/c.json
    uv run scripts/1_baseline/bench.py --scope model --shapes 4x512 --torch-blas cublaslt --torch-tunableop 64 \
        --out /tmp/d.json

Shapes are BATCHxSEQ. See fusion_lab/bench.py for what each column means.
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

DEFAULT_SHAPES = ["1x128", "8x128", "1x512", "4x512"]
# Keep in sync with fusion_lab.bench (imported later, after the environment is set).
CONTESTANTS = ("torch_eager", "torch_compile", "jax_jit", "own_compile", "torchax_jit")
EXTRA_CONTESTANTS = ("torch_compile_autotune", "torch_compile_cudagraphs", "own_tk", "own_tk_attn")


def parse_shape(s: str) -> tuple[int, int]:
    b, t = s.lower().split("x")
    return int(b), int(t)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", help="gpt2 | smollm2 | bert (fusion_lab/models)")
    parser.add_argument("--scope", choices=["block", "model", "both"], default="both")
    parser.add_argument("--shapes", nargs="+", default=DEFAULT_SHAPES)
    parser.add_argument("--contestants", nargs="+", choices=CONTESTANTS + EXTRA_CONTESTANTS,
                        default=list(CONTESTANTS),
                        help="torch_compile_autotune is opt-in: minutes of autotuning per shape")
    parser.add_argument("--attn-impl", choices=["manual", "sdpa"], default="manual")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--torch-blas", choices=["default", "cublas", "cublaslt"], default="default",
                        help="BLAS library PyTorch uses for matmuls (eager and Inductor's extern mm)")
    parser.add_argument("--torch-tunableop", type=int, default=0, metavar="N",
                        help="enable PyTorch TunableOp: time N cuBLASLt candidates per matmul shape "
                             "on first use and keep the fastest (needs --torch-blas cublaslt)")
    parser.add_argument("--xla-autotune-level", type=int, default=None,
                        help="XLA --xla_gpu_autotune_level; 0 disables GEMM algorithm autotuning")
    parser.add_argument("--out", type=Path, default=Path("results/adhoc/bench.json"))
    args = parser.parse_args()

    # Environment must be set before jax / torch are imported.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    # Measure cold compiles: Inductor otherwise reuses graphs cached on disk by earlier
    # runs, while JAX (no persistent cache configured) always compiles from scratch.
    os.environ.setdefault("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")
    if args.xla_autotune_level is not None:
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                                   f" --xla_gpu_autotune_level={args.xla_autotune_level}").strip()

    import jax
    import torch

    from fusion_lab.bench import HEADER, Models, configure_torch_blas, run_benchmark

    if args.torch_tunableop and args.torch_blas != "cublaslt":
        parser.error("--torch-tunableop tunes cuBLASLt candidates; add --torch-blas cublaslt")
    configure_torch_blas(args.torch_blas, args.torch_tunableop)

    shapes = [parse_shape(s) for s in args.shapes]
    scopes = ["block", "model"] if args.scope == "both" else [args.scope]

    env = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "jax": jax.__version__,
        "python": platform.python_version(),
        "attn_impl": args.attn_impl,
        "torch_blas": str(torch.backends.cuda.preferred_blas_library()),
        "torch_tunableop_algos": args.torch_tunableop,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "inductor_caches_disabled": os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] == "1",
        "warmup": args.warmup,
        "iters": args.iters,
    }
    print(", ".join(f"{k}={v}" for k, v in env.items()))
    print(HEADER)

    models = Models(args.attn_impl, args.model)
    results = []
    for scope in scopes:
        results += run_benchmark(scope, shapes, args.contestants, args.attn_impl,
                                 args.warmup, args.iters, models)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"env": env, "results": [r.as_dict() for r in results]}, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
