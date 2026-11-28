"""The unchanged PyTorch GPT-2 run through XLA, via torchax (Stage 5).

torchax runs PyTorch code on top of JAX: every ATen op becomes jax.numpy / lax, so tracing the
module under jax.jit hands XLA the PyTorch model itself rather than the separate JAX port in
jax_gpt2.py. If XLA builds the same kernels from both, the port isn't biasing the comparison.

    fn, states = torchax_function(module)
    y = fn(states, x)        # x: jax array; y: jax array

torchax is imported lazily: it changes global PyTorch state on import (registers the "jax"
device, disables the MHA fast path), so it should only be loaded in processes that use it.
"""

from __future__ import annotations

import os


def torchax_function(module):
    """(jitted fn(states, x) -> y, states): the module as a pure JAX function plus its weights."""
    # torchax sets this to "1" for the TPU runtime; nothing on GPU needs it.
    os.environ["ENABLE_RUNTIME_UPTIME_TELEMETRY"] = "0"
    import jax
    import torchax

    states, fn = torchax.extract_jax(module)
    return jax.jit(lambda s, x: fn(s, (x,))), states
