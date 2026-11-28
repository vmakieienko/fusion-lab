"""SmolLM2-135M (Llama architecture) in PyTorch, inference only, nanoGPT style.

Differences from GPT-2 that matter to a fusing compiler:
  RMSNorm instead of LayerNorm (one reduction instead of two), SwiGLU MLP
  (down(silu(gate(x)) * up(x)): two matmuls feed one pointwise op), rotary position
  embeddings on q and k (rotate_half = a concatenation of the two negated/swapped halves),
  grouped-query attention (9 query heads share 3 key/value heads, repeated with
  expand + reshape), no biases, 30 narrow layers (width 576, MLP 1536).

Module names follow Hugging Face LlamaForCausalLM, so the pretrained state dict loads as is.
The rotary tables are precomputed once in fp32 (Hugging Face recomputes them per call).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

HF_ID = "HuggingFaceTB/SmolLM2-135M"


@dataclass(frozen=True)
class Config:
    vocab_size: int = 49152
    d_model: int = 576
    n_layer: int = 30
    n_head: int = 9
    n_kv_head: int = 3
    d_ff: int = 1536
    rope_theta: float = 100000.0
    eps: float = 1e-5
    max_len: int = 2048        # rotary table length here; the model supports 8192

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


CONFIG = Config()


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(var + self.eps))


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, c: Config, attn_impl: str = "manual"):
        super().__init__()
        self.c, self.attn_impl = c, attn_impl
        D = c.head_dim
        self.q_proj = nn.Linear(c.d_model, c.n_head * D, bias=False)
        self.k_proj = nn.Linear(c.d_model, c.n_kv_head * D, bias=False)
        self.v_proj = nn.Linear(c.d_model, c.n_kv_head * D, bias=False)
        self.o_proj = nn.Linear(c.n_head * D, c.d_model, bias=False)
        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, D, 2, dtype=torch.int64).float() / D))
        freqs = torch.outer(torch.arange(c.max_len, dtype=torch.float32), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)
        mask = torch.tril(torch.ones(c.max_len, c.max_len, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, c.max_len, c.max_len), persistent=False)

    def forward(self, x):
        c = self.c
        B, T, _ = x.shape
        D, G = c.head_dim, c.n_head // c.n_kv_head
        q = self.q_proj(x).view(B, T, c.n_head, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, c.n_kv_head, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, c.n_kv_head, D).transpose(1, 2)
        cos, sin = self.cos[:T], self.sin[:T]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        # Grouped-query attention: each key/value head serves G query heads.
        k = k[:, :, None].expand(B, c.n_kv_head, G, T, D).reshape(B, c.n_head, T, D)
        v = v[:, :, None].expand(B, c.n_kv_head, G, T, D).reshape(B, c.n_head, T, D)
        if self.attn_impl == "sdpa":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
            att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
            y = F.softmax(att, dim=-1) @ v
        return self.o_proj(y.transpose(1, 2).reshape(B, T, c.d_model))


class MLP(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.gate_proj = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.up_proj = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.down_proj = nn.Linear(c.d_ff, c.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c: Config, attn_impl: str = "manual"):
        super().__init__()
        self.input_layernorm = RMSNorm(c.d_model, c.eps)
        self.self_attn = Attention(c, attn_impl)
        self.post_attention_layernorm = RMSNorm(c.d_model, c.eps)
        self.mlp = MLP(c)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class SmolLM2(nn.Module):
    def __init__(self, c: Config = CONFIG, attn_impl: str = "manual"):
        super().__init__()
        self.config = c
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(c.vocab_size, c.d_model)
        self.model.layers = nn.ModuleList(Block(c, attn_impl) for _ in range(c.n_layer))
        self.model.norm = RMSNorm(c.d_model, c.eps)

    @property
    def blocks(self):
        return self.model.layers

    def forward(self, idx):
        x = self.model.embed_tokens(idx)
        for b in self.model.layers:
            x = b(x)
        x = self.model.norm(x)
        return F.linear(x, self.model.embed_tokens.weight)     # tied output projection

    @classmethod
    def from_pretrained(cls, attn_impl: str = "manual") -> "SmolLM2":
        from transformers import AutoModelForCausalLM
        hf = AutoModelForCausalLM.from_pretrained(HF_ID, dtype=torch.float32)
        sd = {k: v for k, v in hf.state_dict().items() if k != "lm_head.weight"}
        m = cls(CONFIG, attn_impl)
        m.load_state_dict(sd, strict=True)
        return m.eval()


def hf_reference(device="cuda"):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(HF_ID, dtype=torch.float32, attn_implementation="eager").to(device).eval()
