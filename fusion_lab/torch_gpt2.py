"""GPT-2 forward pass in PyTorch, inference only.

Written in nanoGPT style with every operation spelled out, so that the graph a
compiler sees is easy to map back to model code. Module names match Hugging Face
GPT-2, which makes loading pretrained weights a plain load_state_dict().

Attention has two implementations:
  "manual" - matmul, mask, softmax, matmul as separate ops. The compiler has to
             discover the fusion itself. This is the default for the comparison.
  "sdpa"   - torch.nn.functional.scaled_dot_product_attention, which dispatches
             to a hand-written fused attention kernel. Useful as a reference point.
"""

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from fusion_lab.config import GPT2_SMALL, GPT2Config

AttnImpl = Literal["manual", "sdpa"]


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPT2Config, attn_impl: AttnImpl = "manual"):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.attn_impl = attn_impl
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        mask = torch.tril(torch.ones(config.n_positions, config.n_positions, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, config.n_positions, config.n_positions),
                             persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        # [B, T, C] -> [B, n_head, T, head_dim]
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.attn_impl == "sdpa":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
            att = F.softmax(att, dim=-1)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    """One transformer block: pre-LayerNorm attention and MLP, each with a residual."""

    def __init__(self, config: GPT2Config, attn_impl: AttnImpl = "manual"):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps)
        self.attn = CausalSelfAttention(config, attn_impl)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT2(nn.Module):
    def __init__(self, config: GPT2Config = GPT2_SMALL, attn_impl: AttnImpl = "manual"):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.n_positions, config.n_embd),
            h=nn.ModuleList(Block(config, attn_impl) for _ in range(config.n_layer)),
            ln_f=nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps),
        ))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: [B, T] token ids -> logits [B, T, vocab_size]."""
        _, T = idx.shape
        if T > self.config.n_positions:
            raise ValueError(f"sequence length {T} exceeds n_positions {self.config.n_positions}")
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        # Output projection is tied to the token embedding.
        return F.linear(x, self.transformer.wte.weight)

    @classmethod
    def from_pretrained(cls, model_name: str = "gpt2", attn_impl: AttnImpl = "manual") -> "GPT2":
        from fusion_lab.weights import load_gpt2_state_dict

        if model_name != "gpt2":
            raise ValueError("only GPT-2 small ('gpt2') is supported for now")
        model = cls(GPT2_SMALL, attn_impl)
        model.load_state_dict(load_gpt2_state_dict(model_name), strict=True)
        return model.eval()
