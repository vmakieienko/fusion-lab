"""Sanity check for the PyTorch GPT-2: compare logits with Hugging Face, then generate text.

Usage:
    python scripts/check_torch_gpt2.py [--device cuda|cpu] [--tol 1e-3]

Exits with status 1 if any implementation differs from Hugging Face by more than --tol.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fusion_lab.torch_gpt2 import GPT2  # noqa: E402

PROMPT = "Hello, I'm a language model,"


@torch.no_grad()
def greedy_generate(model: GPT2, idx: torch.Tensor, n_tokens: int) -> torch.Tensor:
    for _ in range(n_tokens):
        logits = model(idx)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)
    return idx


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args()

    # Keep matmuls in true fp32 so the comparison is not blurred by TF32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    device = torch.device(args.device)
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    idx = tokenizer(PROMPT, return_tensors="pt").input_ids.to(device)

    hf_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    ref_logits = hf_model(idx).logits
    del hf_model

    ok = True
    for attn_impl in ("manual", "sdpa"):
        model = GPT2.from_pretrained("gpt2", attn_impl=attn_impl).to(device)
        logits = model(idx)
        max_diff = (logits - ref_logits).abs().max().item()
        passed = max_diff <= args.tol
        ok &= passed
        print(f"[{'OK' if passed else 'FAIL'}] attn_impl={attn_impl:<6} max |logits - hf| = {max_diff:.2e}")

    out = greedy_generate(model, idx, n_tokens=20)
    print(f"\ngreedy continuation:\n{tokenizer.decode(out[0])}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
