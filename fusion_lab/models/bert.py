"""BERT-base (uncased) with its masked-language-model head, in PyTorch, inference only.

Differences from GPT-2 that matter to a fusing compiler:
  an encoder: attention over the whole sequence (no causal mask; every input here is full
  length, so there is no padding mask either), LayerNorm *after* each residual add
  (post-LN: LN(x + sublayer(x))), exact (erf) GELU, separate q/k/v projections, three
  embeddings summed and normalized, and an MLM head (dense, GELU, LayerNorm, then the tied
  vocabulary projection with a bias).

Module names follow Hugging Face BertForMaskedLM, so the pretrained state dict loads as is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

HF_ID = "google-bert/bert-base-uncased"


@dataclass(frozen=True)
class Config:
    vocab_size: int = 30522
    d_model: int = 768
    n_layer: int = 12
    n_head: int = 12
    d_ff: int = 3072
    max_len: int = 512
    type_vocab: int = 2
    eps: float = 1e-12

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


CONFIG = Config()


def _ns(**mods) -> nn.Module:
    m = nn.Module()
    for k, v in mods.items():
        setattr(m, k, v)
    return m


class SelfAttention(nn.Module):
    def __init__(self, c: Config, attn_impl: str = "manual"):
        super().__init__()
        self.c, self.attn_impl = c, attn_impl
        self.query = nn.Linear(c.d_model, c.d_model)
        self.key = nn.Linear(c.d_model, c.d_model)
        self.value = nn.Linear(c.d_model, c.d_model)

    def forward(self, x):
        c = self.c
        B, T, C = x.shape
        q, k, v = (p(x).view(B, T, c.n_head, c.head_dim).transpose(1, 2) for p in (self.query, self.key, self.value))
        if self.attn_impl == "sdpa":
            y = F.scaled_dot_product_attention(q, k, v)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(c.head_dim))
            y = F.softmax(att, dim=-1) @ v
        return y.transpose(1, 2).reshape(B, T, C)


class Layer(nn.Module):
    def __init__(self, c: Config, attn_impl: str = "manual"):
        super().__init__()
        self.attention = _ns(self=SelfAttention(c, attn_impl),
                             output=_ns(dense=nn.Linear(c.d_model, c.d_model), LayerNorm=nn.LayerNorm(c.d_model, eps=c.eps)))
        self.intermediate = _ns(dense=nn.Linear(c.d_model, c.d_ff))
        self.output = _ns(dense=nn.Linear(c.d_ff, c.d_model), LayerNorm=nn.LayerNorm(c.d_model, eps=c.eps))

    def forward(self, x):
        a = self.attention
        x = a.output.LayerNorm(x + a.output.dense(a.self(x)))
        h = F.gelu(self.intermediate.dense(x))
        return self.output.LayerNorm(x + self.output.dense(h))


class Bert(nn.Module):
    def __init__(self, c: Config = CONFIG, attn_impl: str = "manual"):
        super().__init__()
        self.config = c
        self.bert = _ns(
            embeddings=_ns(word_embeddings=nn.Embedding(c.vocab_size, c.d_model),
                           position_embeddings=nn.Embedding(c.max_len, c.d_model),
                           token_type_embeddings=nn.Embedding(c.type_vocab, c.d_model),
                           LayerNorm=nn.LayerNorm(c.d_model, eps=c.eps)),
            encoder=_ns(layer=nn.ModuleList(Layer(c, attn_impl) for _ in range(c.n_layer))))
        self.cls = _ns(predictions=_ns(transform=_ns(dense=nn.Linear(c.d_model, c.d_model),
                                                     LayerNorm=nn.LayerNorm(c.d_model, eps=c.eps))))
        self.cls.predictions.bias = nn.Parameter(torch.zeros(c.vocab_size))

    @property
    def blocks(self):
        return self.bert.encoder.layer

    def forward(self, idx):
        """idx: [B, T] token ids (segment 0, no padding) -> MLM logits [B, T, vocab]."""
        e = self.bert.embeddings
        T = idx.shape[1]
        pos = torch.arange(T, device=idx.device)
        x = e.word_embeddings(idx) + e.position_embeddings(pos) + e.token_type_embeddings.weight[0]
        x = e.LayerNorm(x)
        for layer in self.bert.encoder.layer:
            x = layer(x)
        t = self.cls.predictions.transform
        x = t.LayerNorm(F.gelu(t.dense(x)))
        return F.linear(x, e.word_embeddings.weight, self.cls.predictions.bias)   # tied decoder

    @classmethod
    def from_pretrained(cls, attn_impl: str = "manual") -> "Bert":
        from transformers import BertForMaskedLM
        hf = BertForMaskedLM.from_pretrained(HF_ID, dtype=torch.float32)
        sd = {k: v for k, v in hf.state_dict().items() if not k.startswith("cls.predictions.decoder")}
        m = cls(CONFIG, attn_impl)
        m.load_state_dict(sd, strict=True)
        return m.eval()


def hf_reference(device="cuda"):
    from transformers import BertForMaskedLM
    return BertForMaskedLM.from_pretrained(HF_ID, dtype=torch.float32, attn_implementation="eager").to(device).eval()
