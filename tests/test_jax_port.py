"""The pure-JAX GPT-2 port matches the PyTorch model (random weights, CPU)."""

import numpy as np
import torch

from fusion_lab.models import gpt2_jax


def test_jax_port_matches_torch(tiny):
    import jax.numpy as jnp
    m = tiny("gpt2")
    params = gpt2_jax.params_from_state_dict(m.state_dict(), m.config)
    idx = np.random.default_rng(0).integers(0, m.config.vocab_size, (2, 32))
    with torch.no_grad():
        ref = m(torch.from_numpy(idx)).numpy()
    out = np.asarray(gpt2_jax.forward(params, jnp.asarray(idx, dtype=jnp.int32), m.config))
    np.testing.assert_allclose(out, ref, atol=2e-4, rtol=1e-4)
