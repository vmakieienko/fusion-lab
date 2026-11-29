"""GPT-2 forward pass in pure JAX, inference only.

Mirrors gpt2.py operation by operation so the two graphs are
directly comparable. Weights come from load_gpt2_state_dict() and are
already in [out_features, in_features] layout, same as nn.Linear.

Entry points:
  load_params(model_name, config) -> params pytree
  forward(params, idx, config)    -> logits [B, T, vocab_size]

The forward function is a pure JAX function and can be wrapped with
jax.jit directly. Operations are tagged with jax.named_scope (h3/attn/softmax,
h3/mlp/gelu, ...); this only changes op_name metadata in the HLO, which makes
compiled kernels easy to map back to the model.
"""

import math

import jax
import jax.numpy as jnp

from fusion_lab.config import GPT2_SMALL, GPT2Config


def load_params(model_name: str = "gpt2", config: GPT2Config = GPT2_SMALL) -> dict:
    """Return a pytree of jnp arrays mirroring the HF GPT-2 weight layout."""
    from fusion_lab.weights import load_gpt2_state_dict

    return params_from_state_dict(load_gpt2_state_dict(model_name), config)


def params_from_state_dict(sd: dict, config: GPT2Config = GPT2_SMALL) -> dict:
    """The pytree from a state_dict in nn.Linear layout (weights.py, or the PyTorch model's)."""
    def j(key: str):
        return jnp.array(sd[key].detach().cpu().numpy())

    blocks = []
    for i in range(config.n_layer):
        h = f"transformer.h.{i}"
        blocks.append({
            "ln_1": {"scale": j(f"{h}.ln_1.weight"),      "bias": j(f"{h}.ln_1.bias")},
            "attn": {
                "c_attn_w": j(f"{h}.attn.c_attn.weight"),  # [3C, C]
                "c_attn_b": j(f"{h}.attn.c_attn.bias"),    # [3C]
                "c_proj_w": j(f"{h}.attn.c_proj.weight"),  # [C, C]
                "c_proj_b": j(f"{h}.attn.c_proj.bias"),    # [C]
            },
            "ln_2": {"scale": j(f"{h}.ln_2.weight"),      "bias": j(f"{h}.ln_2.bias")},
            "mlp": {
                "c_fc_w":   j(f"{h}.mlp.c_fc.weight"),     # [4C, C]
                "c_fc_b":   j(f"{h}.mlp.c_fc.bias"),       # [4C]
                "c_proj_w": j(f"{h}.mlp.c_proj.weight"),   # [C, 4C]
                "c_proj_b": j(f"{h}.mlp.c_proj.bias"),     # [C]
            },
        })

    from fusion_lab import precision
    return precision.cast_jax_tree({
        "wte":    j("transformer.wte.weight"),   # [V, C]
        "wpe":    j("transformer.wpe.weight"),   # [n_pos, C]
        "blocks": blocks,
        "ln_f":   {"scale": j("transformer.ln_f.weight"), "bias": j("transformer.ln_f.bias")},
    })


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _layer_norm(x, scale, bias, eps):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return scale * (x - mean) * jax.lax.rsqrt(var + eps) + bias


def _gelu(x):
    # tanh approximation matching PyTorch gelu(approximate="tanh")
    return 0.5 * x * (1.0 + jnp.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def _attention(x, p, config: GPT2Config):
    B, T, C = x.shape
    n_head, head_dim = config.n_head, config.head_dim

    with jax.named_scope("qkv"):
        qkv = x @ p["c_attn_w"].T + p["c_attn_b"]          # [B, T, 3C]
        q, k, v = jnp.split(qkv, 3, axis=-1)                # each [B, T, C]

        # [B, T, C] -> [B, n_head, T, head_dim]
        q = q.reshape(B, T, n_head, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, n_head, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, n_head, head_dim).transpose(0, 2, 1, 3)

    with jax.named_scope("scores"):
        att = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(head_dim))  # [B, nh, T, T]
    with jax.named_scope("softmax"):
        mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))
        att = jnp.where(mask[None, None], att, jnp.finfo(att.dtype).min)
        att = jax.nn.softmax(att, axis=-1)

    with jax.named_scope("att_v"):
        y = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
    with jax.named_scope("proj"):
        return y @ p["c_proj_w"].T + p["c_proj_b"]


def _mlp(x, p):
    with jax.named_scope("fc"):
        h = x @ p["c_fc_w"].T + p["c_fc_b"]
    with jax.named_scope("gelu"):
        h = _gelu(h)
    with jax.named_scope("proj"):
        return h @ p["c_proj_w"].T + p["c_proj_b"]


def _block(x, p, config: GPT2Config):
    eps = config.layer_norm_eps
    with jax.named_scope("ln_1"):
        h = _layer_norm(x, p["ln_1"]["scale"], p["ln_1"]["bias"], eps)
    with jax.named_scope("attn"):
        h = _attention(h, p["attn"], config)
    with jax.named_scope("residual_1"):
        x = x + h
    with jax.named_scope("ln_2"):
        h = _layer_norm(x, p["ln_2"]["scale"], p["ln_2"]["bias"], eps)
    with jax.named_scope("mlp"):
        h = _mlp(h, p["mlp"])
    with jax.named_scope("residual_2"):
        x = x + h
    return x


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------

def forward(params: dict, idx, config: GPT2Config = GPT2_SMALL):
    """idx: [B, T] int32 -> logits [B, T, vocab_size]."""
    B, T = idx.shape
    pos = jnp.arange(T)
    with jax.named_scope("embed"):
        x = params["wte"][idx] + params["wpe"][pos]
    for i, block_p in enumerate(params["blocks"]):
        with jax.named_scope(f"h{i}"):
            x = _block(x, block_p, config)
    with jax.named_scope("ln_f"):
        x = _layer_norm(x, params["ln_f"]["scale"], params["ln_f"]["bias"], config.layer_norm_eps)
    with jax.named_scope("lm_head"):
        return x @ params["wte"].T  # tied output projection
