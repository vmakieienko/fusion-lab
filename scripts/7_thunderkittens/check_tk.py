"""Check the ThunderKittens kernels on the H100, then time them against cuBLAS / PyTorch's attention.

    uv run scripts/7_thunderkittens/check_tk.py [--out results/<machine>/tk_check.json]

1. GEMM: every shape of the three models' matmuls at batch 1 x 128 and 4 x 512 tokens, both B
   layouts, every epilogue, against an fp32 reference on the same bf16 operands.
2. Attention: the three layouts the models produce (GPT-2: packed qkv, causal; SmolLM2:
   head-major q and grouped key/value heads, causal; BERT: separate q, k, v, bidirectional),
   against PyTorch's fp32 attention.
3. Timing (CUDA events, median): each GEMM shape TK vs torch.mm / addmm (cuBLAS, the
   library the CUDA C backend uses), and attention TK vs torch's scaled_dot_product_attention
   (FlashAttention-2 on H100).

bf16 tolerance: max |out - ref| <= 2**-6 * max |ref| (bf16 keeps 8 mantissa bits; one rounding
of the output, plus fp32-accumulation order). Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fusion_lab.compiler import tk  # noqa: E402

REL_TOL = 2 ** -6
# (N, K) of every matmul in the three models: GPT-2 (qkv, attn proj, fc, proj), SmolLM2 (q/o,
# k/v, gate/up, down, lm head), BERT (q/k/v/out, intermediate, output).
GEMM_NK = [(2304, 768), (768, 768), (3072, 768), (768, 3072),
           (576, 576), (192, 576), (1536, 576), (576, 1536), (49152, 576)]
TOKENS = [128, 2048]


def timeit(fn, iters: int = 50) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def rel_err(out, ref) -> float:
    return float((out.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6))


def check_gemm(bench: bool) -> list[dict]:
    rows = []
    stream = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731
    for M in TOKENS:
        for N, K in GEMM_NK:
            a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)   # nn.Linear weight
            bias = torch.randn(N, device="cuda", dtype=torch.bfloat16)
            for trans_b in (True, False):
                b = w.t() if trans_b else w.t().contiguous()        # [K, N] view of [N, K], or [K, N]
                for epi in (None, "bias", "gelu", "gelu_erf"):
                    ops = [(0, (M, K), (K, 1), 0), (1, (K, N), tuple(b.stride()), 0)]
                    if epi:
                        ops.append((2, (N,), (1,), 0))
                    node = type("N", (), {"op": "mm", "dtype": torch.bfloat16,
                                          "attrs": {"act": epi} if epi in ("gelu", "gelu_erf") else {}})()
                    spec = tk.gemm_spec(node, ops)
                    row = {"M": M, "N": N, "K": K, "trans_b": trans_b, "epilogue": epi}
                    if spec is None:
                        rows.append({**row, "supported": False})
                        continue
                    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
                    plan = tk.gemm_plan(spec, a.data_ptr(), b.data_ptr(), bias.data_ptr() if epi else None, c.data_ptr())
                    plan.launch(stream())
                    ref = a.float() @ b.float()
                    if epi:
                        ref = ref + bias.float()
                    if epi == "gelu":
                        ref = F.gelu(ref, approximate="tanh")
                    elif epi == "gelu_erf":
                        ref = F.gelu(ref)
                    err = rel_err(c, ref)
                    row.update(supported=True, block_n=spec.block_n, rel_err=err, ok=err <= REL_TOL)
                    if bench and epi in (None, "bias"):
                        row["tk_ms"] = timeit(lambda: plan.launch(stream()))
                        if epi:
                            row["cublas_ms"] = timeit(lambda: torch.addmm(bias, a, b, out=c))
                        else:
                            row["cublas_ms"] = timeit(lambda: torch.mm(a, b, out=c))
                        row["tk_TFLOPs"] = 2 * M * N * K / row["tk_ms"] / 1e9
                    rows.append(row)
                    print(f"[{'OK' if row['ok'] else 'FAIL'}] gemm {M}x{N}x{K} {'Bt' if trans_b else 'B '} "
                          f"{epi or 'none':<8} bn={spec.block_n:<3} rel err {err:.1e}"
                          + (f"  TK {row['tk_ms'] * 1e3:7.1f} us ({row['tk_TFLOPs']:.0f} TFLOP/s)  cuBLAS {row['cublas_ms'] * 1e3:7.1f} us"
                             if "tk_ms" in row else ""), flush=True)
    return rows


def _attn_node(B, H, T, causal, scale, q, k, v, G, out_layout):
    """A stand-in for the IR's attention node: strides of [B, H, T, 64] views of q, k, v."""
    def fit(t):   # t: [B, heads, T, 64] view
        sb, sh, st, sd = t.stride()
        return (sb, sh, st, sd), t.storage_offset()
    attrs = {"B": B, "H": H, "T": T, "D": 64, "scale": scale, "causal": causal,
             "q_group": 1, "k_group": G, "v_group": G}
    for name, t in zip("qkv", (q, k, v)):
        attrs[f"{name}_strides"], attrs[f"{name}_offset"] = fit(t)
    attrs["out_strides"] = (T * H * 64, 64, H * 64) if out_layout == "bthd" else (H * T * 64, T * 64, 64)
    return type("N", (), {"op": "attention", "dtype": torch.bfloat16, "attrs": attrs})()


def check_attention(bench: bool) -> list[dict]:
    rows = []
    for B, T in ((1, 128), (4, 512)):
        cases = []
        # GPT-2: packed qkv [B, T, 3, H, 64], causal.
        H = 12
        qkv = torch.randn(B, T, 3, H, 64, device="cuda", dtype=torch.bfloat16)
        cases.append(("gpt2 packed qkv, causal", H, 1, True,
                      qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2), qkv))
        # SmolLM2: head-major q [B, 9, T, 64], k and v [B, 3, T, 64] (grouped-query), causal.
        H, HKV = 9, 3
        q = torch.randn(B, H, T, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, HKV, T, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, T, HKV * 64, device="cuda", dtype=torch.bfloat16).view(B, T, HKV, 64).transpose(1, 2)
        cases.append(("smollm2 head-major, gqa 9/3, causal", H, H // HKV, True, q, k, v, None))
        # BERT: separate q, k, v [B, T, 768], bidirectional.
        H = 12
        q, k, v = (torch.randn(B, T, H * 64, device="cuda", dtype=torch.bfloat16).view(B, T, H, 64).transpose(1, 2)
                   for _ in range(3))
        cases.append(("bert separate qkv, bidirectional", H, 1, False, q, k, v, None))
        for label, H, G, causal, q, k, v, _keep in cases:
            scale = 1 / 8
            node = _attn_node(B, H, T, causal, scale, q, k, v, G, "bthd")
            # strides above are relative to each view's own storage: pass storage pointers
            spec = tk.attention_spec(node)
            row = {"case": label, "B": B, "T": T}
            if spec is None:
                rows.append({**row, "supported": False, "ok": False})
                print(f"[FAIL] attention {label} {B}x{T}: not supported", flush=True)
                continue
            o = torch.empty(B, T, H * 64, device="cuda", dtype=torch.bfloat16)
            ptr = lambda t: t.untyped_storage().data_ptr()  # noqa: E731  (offsets are in the spec)
            plan = tk.attention_plan(spec, *(ptr(t) + off * 2 for t, off in zip((q, k, v), spec.offsets[:3])),
                                     o.data_ptr())
            stream = torch.cuda.current_stream().cuda_stream
            plan.launch(stream)
            kk, vv = (t.repeat_interleave(G, 1) for t in (k, v))
            ref = F.scaled_dot_product_attention(q.float(), kk.float(), vv.float(), is_causal=causal, scale=scale)
            ref = ref.transpose(1, 2).reshape(B, T, H * 64)
            err = rel_err(o, ref)
            row.update(supported=True, rel_err=err, ok=err <= REL_TOL)
            if bench:
                row["tk_ms"] = timeit(lambda: plan.launch(stream))
                row["sdpa_ms"] = timeit(lambda: F.scaled_dot_product_attention(q, kk, vv, is_causal=causal, scale=scale))
            rows.append(row)
            print(f"[{'OK' if row['ok'] else 'FAIL'}] attention {label:<38} {B}x{T} rel err {err:.1e}"
                  + (f"  TK {row['tk_ms'] * 1e3:7.1f} us  sdpa {row['sdpa_ms'] * 1e3:7.1f} us" if bench else ""), flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-bench", action="store_true", help="correctness only")
    ap.add_argument("--model", default=None, help="ignored (the pipeline passes it to every trial)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    ok, why = tk.available()
    if not ok:
        print(f"ThunderKittens backend not available: {why}")
        return 1
    torch.manual_seed(0)
    print(f"{torch.cuda.get_device_name()}; library {tk.build_info()}")
    gemm = check_gemm(not args.no_bench)
    attn = check_attention(not args.no_bench)
    passed = all(r["ok"] for r in gemm if r["supported"]) and all(r["ok"] for r in attn)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "build": tk.build_info(),
                                        "rel_tol": REL_TOL, "gemm": gemm, "attention": attn, "ok": passed}, indent=1))
        print(f"wrote {args.out}")
    print("\nall OK" if passed else "\nFAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
