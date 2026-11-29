"""CPU-only tests: tiny randomly initialized versions of the three models, no downloads, no GPU.

They cover everything up to code generation: capture, every pass (checked against the
reference interpreter), the pattern rewrites, fusion and CUDA C generation (source only), plus
the JAX port of GPT-2 and the ablation analysis. Compiling and launching the generated kernels
needs a GPU: scripts/4_own_compiler/check_own_compiler.py and the pipeline do that.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("FUSION_LAB_DTYPE", "fp32")

import pytest
import torch

from fusion_lab.config import GPT2Config


def _tiny(name: str) -> torch.nn.Module:
    torch.manual_seed(0)
    if name == "gpt2":
        from fusion_lab.models.gpt2 import GPT2
        m = GPT2(GPT2Config(vocab_size=96, n_positions=128, n_embd=256, n_layer=2, n_head=4))
    elif name == "smollm2":
        from fusion_lab.models import smollm2
        m = smollm2.SmolLM2(smollm2.Config(vocab_size=96, d_model=256, n_layer=2, n_head=4, n_kv_head=2,
                                           d_ff=512, max_len=128))
    else:
        from fusion_lab.models import bert
        m = bert.Bert(bert.Config(vocab_size=96, d_model=256, n_layer=2, n_head=4, d_ff=512, max_len=128))
    return m.eval()


MODELS = ["gpt2", "smollm2", "bert"]


@pytest.fixture(scope="session")
def tiny():
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = _tiny(name)
        return cache[name]
    return get


def blocks(model) -> torch.nn.ModuleList:
    return model.transformer.h if hasattr(model, "transformer") else model.blocks
