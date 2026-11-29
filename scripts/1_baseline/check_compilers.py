"""Numerical check of every implementation of one model (--model) against Hugging Face, on the GPU.

Runs the same GPT-2 small forward pass, with the same weights and the same
fixed-shape input batch, through each implementation and compares its logits with
Hugging Face transformers (GPT2LMHeadModel, eager attention, fp32):

  eager      PyTorch eager                    attn_impl="manual" and "sdpa"
  inductor   torch.compile (TorchInductor)    attn_impl="manual" and "sdpa"; mode="reduce-overhead"
  xla        jax.jit (XLA)
  own        the Stage 4 compiler (fusion_lab.compiler)   attn_impl="manual"
  own_tk     the own compiler with ThunderKittens kernels (Hopper only, Stage 7): GEMMs and
             attention, and attention only (backend "tk_attn")
  torchax    the PyTorch model through XLA via torchax    attn_impl="manual"

Reports max |logits - reference| and the fraction of positions whose argmax agrees.
fp32 (default): all must be within --tol; matmuls in true fp32 (no TF32) on both sides.
bf16 (FUSION_LAB_DTYPE=bf16): within precision.BF16_FACTOR times eager bf16's own error.

Usage:
    uv run scripts/1_baseline/check_compilers.py                  # all implementations
    uv run scripts/1_baseline/check_compilers.py --impl xla --out results/adhoc/accuracy_xla.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Let PyTorch and JAX share the GPU: no XLA up-front preallocation.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

IMPLS = ("eager", "inductor", "xla", "own", "own_tk", "torchax")


EAGER_ERR = None     # bf16: eager bf16's max |logits - reference|, the scale of the bound


def compare(label: str, logits, ref, tol: float, first_call_s: float | None) -> dict:
    import numpy as np

    from fusion_lab import precision
    diff = float(np.abs(logits - ref).max())
    argmax_agree = float((logits.argmax(-1) == ref.argmax(-1)).mean())
    ok, _ = precision.judge(diff, EAGER_ERR, tol)
    extra = f"  (first call {first_call_s:.1f}s)" if first_call_s is not None else ""
    print(f"[{'OK' if ok else 'FAIL'}] {label:<28} max |diff| = {diff:.2e}  "
          f"argmax agree = {argmax_agree:.4f}{extra}")
    return {"variant": label, "max_abs_diff": diff, "argmax_agree": argmax_agree, "ok": ok,
            "first_call_s": first_call_s}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", help="gpt2 | smollm2 | bert")
    parser.add_argument("--impl", nargs="+", choices=IMPLS, default=None, help="default: all the model has")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--tol", type=float, default=None,
                        help="default: fusion_lab.precision.TOL (1e-3 in fp32, BF16_TOL in bf16)")
    parser.add_argument("--out", type=Path, default=None, help="write results as JSON")
    args = parser.parse_args()
    if args.impl is None:
        args.impl = [i for i in IMPLS if (i != "xla" or args.model == "gpt2") and i != "own_tk"]

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch

    from fusion_lab.models import gpt2_jax as jax_gpt2
    from fusion_lab import models as model_registry
    from fusion_lab import precision

    if args.tol is None:
        args.tol = precision.TOL

    spec = model_registry.get(args.model)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    jax.config.update("jax_default_matmul_precision", "highest")

    device = torch.device("cuda")
    print(f"{spec.label}; torch {torch.__version__} on {torch.cuda.get_device_name(device)}; "
          f"jax {jax.__version__} on {jax.devices()[0]}")
    print(f"input: batch={args.batch} seq={args.seq}, {precision.NAME}, tol={args.tol:g}\n")

    idx_np = spec.inputs("model", args.batch, args.seq)
    idx_t = torch.from_numpy(idx_np).to(device)

    with torch.no_grad():
        hf = spec.reference()
        ref = hf(idx_t).logits.float().cpu().numpy()
        del hf
        torch.cuda.empty_cache()
    print(f"[ref ] Hugging Face transformers     logits {ref.shape}")
    global EAGER_ERR
    if precision.BF16:
        model = spec.load("manual")
        with torch.no_grad():
            EAGER_ERR = float(np.abs(precision.to_numpy(model(idx_t)) - ref).max())
        del model
        torch.cuda.empty_cache()
        print(f"[ref ] eager bf16 error {EAGER_ERR:.3e}: bound {precision.BF16_FACTOR:g} x that")

    results = []
    if "eager" in args.impl or "inductor" in args.impl:
        model = spec.load("manual")
        for attn_impl in ("manual", "sdpa"):
            spec.set_attn_impl(model, attn_impl)
            with torch.no_grad():
                if "eager" in args.impl:
                    results.append(compare(f"torch eager ({attn_impl})", precision.to_numpy(model(idx_t)),
                                           ref, args.tol, None))
                if "inductor" in args.impl:
                    torch._dynamo.reset()
                    compiled = torch.compile(model, dynamic=False)
                    t0 = time.perf_counter()
                    out = compiled(idx_t)
                    torch.cuda.synchronize()
                    results.append(compare(f"torch.compile ({attn_impl})", precision.to_numpy(out), ref,
                                           args.tol, time.perf_counter() - t0))
                    del compiled, out
        if "inductor" in args.impl:
            # CUDA Graphs: the output of a graph replay (third call: warm-up, record, replay).
            spec.set_attn_impl(model, "manual")
            torch._dynamo.reset()
            compiled = torch.compile(model, dynamic=False, mode="reduce-overhead")
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(3):
                    torch.compiler.cudagraph_mark_step_begin()
                    out = compiled(idx_t).clone()
            torch.cuda.synchronize()
            results.append(compare("torch.compile reduce-overhead (manual)", precision.to_numpy(out), ref,
                                   args.tol, time.perf_counter() - t0))
            del compiled, out
        del model
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    for impl, backend, label in (("own", "cuda", "own compiler"), ("own_tk", "tk", "own compiler + TK"),
                                 ("own_tk", "tk_attn", "own compiler + TK attention")):
        if impl not in args.impl:
            continue
        from fusion_lab import compiler
        model = spec.load("manual")
        t0 = time.perf_counter()
        compiled = compiler.compile(model, (idx_t,), backend=backend)
        out = compiled(idx_t)
        torch.cuda.synchronize()
        results.append(compare(label, precision.to_numpy(out), ref, args.tol, time.perf_counter() - t0))
        results[-1]["plan"] = compiled.pass_stats[-1]      # steps, kernels, library calls, TK steps
        del model, compiled, out
        torch.cuda.empty_cache()

    if "torchax" in args.impl:
        from fusion_lab.models.gpt2_torchax import torchax_function
        model = spec.load("manual")
        fn, states = torchax_function(model)
        t0 = time.perf_counter()
        out = jax.block_until_ready(fn(states, jnp.asarray(idx_np.astype(np.int32))))
        results.append(compare("torchax + jax.jit", precision.to_numpy(out), ref, args.tol, time.perf_counter() - t0))
        del model, fn, states, out
        torch.cuda.empty_cache()

    if "xla" in args.impl:
        if not spec.has_jax_port:
            parser.error(f"{spec.name} has no JAX port; use --impl torchax")
        params = jax_gpt2.load_params()
        fwd = jax.jit(jax_gpt2.forward)
        idx_j = jnp.asarray(idx_np.astype(np.int32))
        t0 = time.perf_counter()
        out = jax.block_until_ready(fwd(params, idx_j))
        results.append(compare("jax.jit", precision.to_numpy(out), ref, args.tol, time.perf_counter() - t0))

    ok = all(r["ok"] for r in results)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"model": args.model, "reference": f"transformers {spec.hf_id} (eager attention, fp32)",
                                        "batch": args.batch, "seq": args.seq, "tol": args.tol, "dtype": precision.NAME,
                                        "eager_bf16_err": EAGER_ERR, "bf16_factor": precision.BF16_FACTOR if precision.BF16 else None,
                                        "results": results}, indent=2))
        print(f"wrote {args.out}")
    print("\nall OK" if ok else "\nFAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
