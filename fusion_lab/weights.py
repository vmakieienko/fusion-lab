"""Loading pretrained GPT-2 weights from Hugging Face.

The returned state dict is framework-neutral in layout: every linear weight is
stored as [out_features, in_features], like torch.nn.Linear. Hugging Face GPT-2
uses Conv1D modules that store these weights transposed, so they are flipped here.
The same dict is meant to feed both the PyTorch model and the JAX port.
"""

import torch

# Hugging Face GPT-2 weights stored as Conv1D, i.e. [in_features, out_features].
_CONV1D_SUFFIXES = (
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)

# Buffers and tied weights that are not real parameters of the model.
_SKIPPED_SUFFIXES = (
    ".attn.bias",        # causal mask buffer
    "attn.masked_bias",  # present in older checkpoints
)
_SKIPPED_KEYS = ("lm_head.weight",)  # tied to transformer.wte.weight


def load_gpt2_state_dict(model_name: str = "gpt2") -> dict[str, torch.Tensor]:
    """Download GPT-2 weights and return them in nn.Linear layout, fp32, on CPU.

    Keys follow the Hugging Face naming, without the skipped buffers:
    transformer.wte.weight, transformer.h.0.attn.c_attn.weight, ...
    """
    from transformers import GPT2LMHeadModel  # imported lazily: heavy dependency

    hf_model = GPT2LMHeadModel.from_pretrained(model_name)
    hf_sd = hf_model.state_dict()

    state_dict: dict[str, torch.Tensor] = {}
    for key, tensor in hf_sd.items():
        if key in _SKIPPED_KEYS or key.endswith(_SKIPPED_SUFFIXES):
            continue
        tensor = tensor.detach().to(torch.float32).cpu()
        if key.endswith(_CONV1D_SUFFIXES):
            tensor = tensor.t()
        state_dict[key] = tensor.contiguous()

    del hf_model, hf_sd
    return state_dict
