"""Model registry: the experiment's model axis.

Every script and pipeline trial takes `--model <name>`; results live under
results/<machine>/<model>/. A ModelSpec says how to build the PyTorch model (pretrained,
on the GPU), where its transformer blocks are, what its inputs look like, how to load the
Hugging Face reference for the accuracy check, and the names of one block's matmuls in
launch order (for labelling profiles).

  gpt2      GPT-2 small (124M), decoder, LayerNorm, GELU-tanh, fused qkv; has a hand-written
            JAX port (contestant jax_jit) besides torchax
  smollm2   SmolLM2-135M, Llama architecture: RMSNorm, SwiGLU, rotary, grouped-query
            attention, 30 narrow layers
  bert      BERT-base uncased with its MLM head: encoder (non-causal attention), post-LN,
            erf-GELU
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    hf_id: str
    d_model: int
    vocab_size: int
    max_len: int
    n_layer: int
    block_matmuls: tuple[str, ...]
    has_jax_port: bool
    _build: Callable
    _blocks: Callable
    _reference: Callable
    _attn_modules: Callable

    def load(self, attn_impl: str = "manual"):
        """Pretrained PyTorch model on the GPU, eval mode, at the run's precision (fusion_lab.precision)."""
        from fusion_lab import precision
        return precision.cast_module(self._build(attn_impl).cuda().eval())

    def blocks(self, model):
        return self._blocks(model)

    def block(self, model):
        return self._blocks(model)[0]

    def set_attn_impl(self, model, impl: str) -> None:
        for m in self._attn_modules(model):
            m.attn_impl = impl

    def reference(self):
        """Hugging Face model (eager attention, fp32, GPU); call(ids).logits."""
        return self._reference()

    def inputs(self, scope: str, batch: int, seq: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if scope == "block":
            return rng.standard_normal((batch, seq, self.d_model), dtype=np.float32)
        return rng.integers(0, self.vocab_size, size=(batch, seq), dtype=np.int64)


def _gpt2_build(attn_impl):
    from fusion_lab.models.gpt2 import GPT2
    return GPT2.from_pretrained("gpt2", attn_impl=attn_impl)


def _gpt2_ref():
    from transformers import GPT2LMHeadModel
    return GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").cuda().eval()


def _smol_build(attn_impl):
    from fusion_lab.models.smollm2 import SmolLM2
    return SmolLM2.from_pretrained(attn_impl)


def _smol_ref():
    from fusion_lab.models.smollm2 import hf_reference
    return hf_reference()


def _bert_build(attn_impl):
    from fusion_lab.models.bert import Bert
    return Bert.from_pretrained(attn_impl)


def _bert_ref():
    from fusion_lab.models.bert import hf_reference
    return hf_reference()


MODELS: dict[str, ModelSpec] = {
    "gpt2": ModelSpec("gpt2", "GPT-2 small (124M)", "gpt2", 768, 50257, 1024, 12,
                      ("qkv", "q·kᵀ", "att·v", "attn proj", "mlp fc", "mlp proj"), True,
                      _gpt2_build, lambda m: m.transformer.h, _gpt2_ref,
                      lambda m: [b.attn for b in m.transformer.h]),
    "smollm2": ModelSpec("smollm2", "SmolLM2-135M (Llama)", "HuggingFaceTB/SmolLM2-135M", 576, 49152, 2048, 30,
                         ("q", "k", "v", "q·kᵀ", "att·v", "o proj", "gate", "up", "down"), False,
                         _smol_build, lambda m: m.model.layers, _smol_ref,
                         lambda m: [b.self_attn for b in m.model.layers]),
    "bert": ModelSpec("bert", "BERT-base (110M, MLM head)", "google-bert/bert-base-uncased", 768, 30522, 512, 12,
                      ("q", "k", "v", "q·kᵀ", "att·v", "attn out", "intermediate", "output"), False,
                      _bert_build, lambda m: m.bert.encoder.layer, _bert_ref,
                      lambda m: [b.attention.self for b in m.bert.encoder.layer]),
}
DEFAULT = "gpt2"


def get(name: str | None) -> ModelSpec:
    try:
        return MODELS[name or DEFAULT]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; models: {', '.join(MODELS)}") from None
