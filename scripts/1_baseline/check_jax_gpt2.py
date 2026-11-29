"""Verify that the JAX GPT-2 port matches Hugging Face logits.

Checks:
  - JAX eager (interpreted) forward pass
  - jax.jit compiled forward pass
Both must agree with the HF reference within 1e-3.
Also prints a short greedy continuation to confirm coherent output.

Usage:
  uv run scripts/1_baseline/check_jax_gpt2.py
"""

import os
import sys

# Don't preallocate all GPU memory — leave room for PyTorch weights during load.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from fusion_lab.config import GPT2_SMALL
from fusion_lab.models.gpt2_jax import forward, load_params

PROMPT = "Hello, I'm a language model,"
TOL = 1e-3


def hf_logits(input_ids: torch.Tensor) -> np.ndarray:
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()
    with torch.no_grad():
        return model(input_ids).logits.float().numpy()


def check(label: str, jax_logits: np.ndarray, ref: np.ndarray) -> bool:
    diff = float(np.abs(jax_logits - ref).max())
    ok = diff < TOL
    print(f"[{'OK' if ok else 'FAIL'}] {label:<30} max |logits - hf| = {diff:.2e}")
    return ok


def greedy(params, input_ids: np.ndarray, steps: int = 20) -> str:
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    ids = input_ids[0].tolist()
    jit_fwd = jax.jit(forward)
    for _ in range(steps):
        idx = jnp.array([ids])
        logits = np.array(jit_fwd(params, idx))
        next_id = int(logits[0, -1].argmax())
        ids.append(next_id)
    return tok.decode(ids)


def main() -> int:
    print(f"JAX devices: {jax.devices()}")

    tok = GPT2Tokenizer.from_pretrained("gpt2")
    input_ids = tok(PROMPT, return_tensors="pt").input_ids  # [1, T]

    print("Loading HF reference...")
    ref = hf_logits(input_ids)

    print("Loading JAX params...")
    params = load_params()
    jax_input = jnp.array(input_ids.numpy())

    all_ok = True

    # Eager
    logits_eager = np.array(forward(params, jax_input))
    all_ok &= check("eager", logits_eager, ref)

    # jit
    jit_fwd = jax.jit(forward)
    logits_jit = np.array(jit_fwd(params, jax_input))
    all_ok &= check("jit", logits_jit, ref)

    print()
    print("greedy continuation:")
    print(greedy(params, input_ids.numpy()))

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
