"""Floating-point precision of a run: environment variable FUSION_LAB_DTYPE = fp32 (default) | bf16.

fp32 is the GTX 1660 Ti setup (no tensor cores; TF32 off). bf16 is the Hopper setup (Stage 7):
weights, activations and logits in bfloat16, matmuls on tensor cores with fp32 accumulation,
the same for every implementation. The setting is read once, at import, so a whole process
(one pipeline trial) runs at one precision; the pipeline passes it to every trial.

Accuracy. fp32: max |logits - reference| <= 1e-3 against the Hugging Face fp32 reference.
bf16: an absolute bound means nothing (one bf16 ulp of a GPT-2 logit near 128 is 0.5, and 30
layers of SmolLM2 drift by 17% of the largest logit), so an implementation passes if its error
against the fp32 reference is at most BF16_FACTOR times PyTorch eager's bf16 error on the
same inputs, measured in the same run (see judge()).
"""

from __future__ import annotations

import os

import numpy as np

NAME = os.environ.get("FUSION_LAB_DTYPE", "fp32")
if NAME not in ("fp32", "bf16"):
    raise ValueError(f"FUSION_LAB_DTYPE={NAME!r}: expected fp32 or bf16")
BF16 = NAME == "bf16"
TOL = 1e-3                 # fp32
BF16_FACTOR = 2.0          # bf16: allowed error, relative to eager bf16's error


def judge(err: float, eager_err: float | None, tol: float = TOL) -> tuple[bool, float]:
    """(passed, bound) for an error against the reference. fp32: err <= tol. bf16: err <=
    BF16_FACTOR * eager_err (eager_err: PyTorch eager at bf16 against the same reference)."""
    bound = tol if not BF16 else BF16_FACTOR * eager_err
    return err <= bound, bound


def torch_dtype():
    import torch
    return torch.bfloat16 if BF16 else torch.float32


def jax_dtype():
    import jax.numpy as jnp
    return jnp.bfloat16 if BF16 else jnp.float32


def torch_input(x_np: np.ndarray):
    """A model input (token ids or block activations) on the GPU, floats at the run's precision."""
    import torch
    x = torch.from_numpy(x_np).cuda()
    return x.to(torch_dtype()) if x.is_floating_point() else x


def jax_input(x_np: np.ndarray):
    import jax.numpy as jnp
    if np.issubdtype(x_np.dtype, np.integer):
        return jnp.asarray(x_np.astype(np.int32))
    return jnp.asarray(x_np).astype(jax_dtype())


def to_numpy(t) -> np.ndarray:
    """fp32 NumPy copy of a torch or JAX array (NumPy has no bfloat16)."""
    if hasattr(t, "detach"):
        return t.detach().float().cpu().numpy()
    return np.asarray(t).astype(np.float32)


def cast_module(m):
    return m.to(torch_dtype()) if BF16 else m


def cast_jax_tree(tree):
    if not BF16:
        return tree
    import jax
    import jax.numpy as jnp
    return jax.tree.map(lambda a: a.astype(jnp.bfloat16) if jnp.issubdtype(a.dtype, jnp.floating) else a, tree)
