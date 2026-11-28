"""Numerical check across the three contestants on the GPU.

Runs the same GPT-2 small forward pass, with the same weights and the same
fixed-shape input batch, through:
  - PyTorch eager            (reference)
  - torch.compile (Inductor)  for attn_impl="manual" and "sdpa"
  - jax.jit (XLA)

and reports max |logits - reference| for each. All must be within --tol.
Matmuls are kept in true fp32 (no TF32) on both sides.

Usage:
    uv run scripts/1_baseline/check_compilers.py [--batch 4] [--seq 128] [--tol 1e-3]
"""

import argparse
import os
import sys
import time

# Let PyTorch and JAX share the 6 GB GPU: no XLA up-front preallocation.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import torch

from fusion_lab.config import GPT2_SMALL
from fusion_lab import jax_gpt2
from fusion_lab.torch_gpt2 import GPT2


def report(label: str, logits: np.ndarray, ref: np.ndarray, tol: float, extra: str = "") -> bool:
    diff = float(np.abs(logits - ref).max())
    argmax_agree = float((logits.argmax(-1) == ref.argmax(-1)).mean())
    ok = diff <= tol
    print(f"[{'OK' if ok else 'FAIL'}] {label:<28} max |diff| = {diff:.2e}  "
          f"argmax agree = {argmax_agree:.4f}{extra}")
    return ok


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    jax.config.update("jax_default_matmul_precision", "highest")

    device = torch.device("cuda")
    print(f"torch {torch.__version__} on {torch.cuda.get_device_name(device)}; "
          f"jax {jax.__version__} on {jax.devices()[0]}")
    print(f"input: batch={args.batch} seq={args.seq}, tol={args.tol:g}\n")

    rng = np.random.default_rng(0)
    idx_np = rng.integers(0, GPT2_SMALL.vocab_size, size=(args.batch, args.seq), dtype=np.int64)
    idx_t = torch.from_numpy(idx_np).to(device)

    ok = True

    # Reference: PyTorch eager, manual attention.
    model = GPT2.from_pretrained("gpt2", attn_impl="manual").to(device)
    ref = model(idx_t).cpu().numpy()
    print(f"[ref ] torch eager (manual)       logits {ref.shape}")

    for attn_impl in ("manual", "sdpa"):
        for block in model.transformer.h:
            block.attn.attn_impl = attn_impl
        torch._dynamo.reset()
        compiled = torch.compile(model)
        t0 = time.perf_counter()
        out = compiled(idx_t)
        torch.cuda.synchronize()
        compile_s = time.perf_counter() - t0
        ok &= report(f"torch.compile ({attn_impl})", out.cpu().numpy(), ref, args.tol,
                     f"  (first call {compile_s:.1f}s)")
        del compiled, out

    del model
    torch._dynamo.reset()
    torch.cuda.empty_cache()

    # JAX / XLA.
    params = jax_gpt2.load_params()
    fwd = jax.jit(jax_gpt2.forward)
    idx_j = jnp.asarray(idx_np.astype(np.int32))
    t0 = time.perf_counter()
    out = jax.block_until_ready(fwd(params, idx_j))
    compile_s = time.perf_counter() - t0
    ok &= report("jax.jit", np.asarray(out), ref, args.tol, f"  (first call {compile_s:.1f}s)")

    print("\nall OK" if ok else "\nFAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
