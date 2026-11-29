# Fusion analysis, part 1: Which kernel computes what

One GPT-2 block (layer 0 weights, fp32, GTX 1660 Ti), compiled by XLA (`jax.jit`) and
TorchInductor (`torch.compile`, default mode). Kernel lists come from
`scripts/2_fusion_analysis/dump_kernels.py`, which the pipeline runs for blocks at 1×128 and
4×512. The full launch-ordered lists are in the report's
[kernel map](../report/gtx-1660-ti/gpt2.md#kernel-map). The optimized HLO and Inductor's generated
code are written to `results/<machine>/raw/<impl>/dumps/` (git-ignored; re-run the
`kernels_*` trials to inspect them). JAX operations are tagged with `jax.named_scope`, so every
XLA fusion can be traced back to the model; Inductor's code carries FX node names from
`models/gpt2.py`.

Kernel counts on this page are compiler-level launches from the generated code and depend only
on the compiler versions (JAX 0.12.1, PyTorch 2.14.1). The tables describe the structure; times
and bytes are in [part 2](kernel_profile.md).

## Block at 4×512

| Model operation | XLA (22 kernels) | Inductor (15 kernels) |
|---|---|---|
| **ln_1** | 5: mean (reduce), divide, variance (reduce), rsqrt, normalize + scale + shift | 1 Triton reduction: the whole LayerNorm |
| **qkv linear** | cuBLASLt matmul, **bias in epilogue** | `mm` (cuBLAS), no bias |
| **split heads** q, k, v → `[B, nh, T, hd]` | 1 transpose fusion with 3 outputs | 3 Triton copies, each **also adding the qkv bias** |
| **scores** q·kᵀ / √d | cuBLASLt batched matmul, **scale folded in as α = 0.125** | `bmm` |
| **mask + softmax** | 3: row max (reduce), exp-sum (reduce), exp / sum; the causal mask is recomputed from `iota` inside each | 1 Triton reduction: scale, mask and an online softmax in one pass |
| **att·v** | cuBLASLt batched matmul | `bmm` |
| **merge heads** | 1 transpose | 1 Triton copy |
| **attn proj + residual_1** | cuBLASLt matmul, **bias in epilogue, residual added via β = 1** (output aliases x) | `mm`, no bias |
| **ln_2** | 5, as ln_1 | 1 Triton reduction that **also adds the proj bias and the residual** |
| **mlp fc** | cuBLASLt matmul, bias in epilogue | `mm`, no bias |
| **gelu** | 1 elementwise fusion | 1 Triton elementwise, **also adds the fc bias** |
| **mlp proj + residual_2** | cuBLASLt matmul, bias in epilogue, residual via β = 1 | `mm` + 1 Triton elementwise: bias + both residual terms |

The profiler counts two more XLA kernels for this block than the HLO has
([baseline](../report/gtx-1660-ti/gpt2.md#baseline), kernels column): two of the epilogue matmuls
launch a separate `cublasLt::epilogue::impl::globalKernel`.

## What changes at 1×128

| | XLA (19) | Inductor (12) |
|---|---|---|
| LayerNorm | 3 kernels: mean, variance + normalize statistics, normalize | still 1 |
| qkv bias | separate broadcast kernel, then added through the matmul's C operand | `addmm`: bias handled by cuBLAS (β = 1) |
| split heads | q·kᵀ reads q and k as strided slices of the qkv output (`dynamic_slice_fusion` wraps the matmul); one transpose for the rest | no copies at all: `bmm` reads q, k, v as strided views of the qkv buffer |

With batch 1 the per-head layout `[nh, T, hd]` is a plain strided view of `[T, 3C]`, so
Inductor needs no copies. With batch > 1 the head dimension sits between batch and time, the
stride pattern no longer fits a single `bmm` call, and Inductor materializes q, k and v. That
accounts for its 12 → 15 kernels.

## The two design philosophies

**XLA leans on the matmul library.** Every bias, both residual adds and the attention scale go
into cuBLASLt matmuls, through epilogues and the α/β scalars. Elementwise work that can't go
there is fused into simple loop or reduction kernels. Reductions are split, though: LayerNorm
becomes 3–5 kernels and softmax 3, each rereading its input from global memory.

**Inductor leans on its own Triton kernels.** It calls plain cuBLAS `mm`/`bmm`, without
epilogues, and pulls each bias and residual add into the next Triton kernel it generates.
Every LayerNorm and softmax is a single kernel: one Welford-style pass for LayerNorm, an
online softmax for attention.

Counting kernels favours Inductor. The benchmark favours XLA: on the full model at 4×512 it is
much faster than Inductor ([key numbers](../report/gtx-1660-ti/gpt2.md#key-numbers)). The gap must
come from what the kernels do, not how many there are. The matmuls are the obvious suspect:
they dominate the FLOPs, and the two compilers call different libraries (cuBLASLt vs cuBLAS)
with different layouts; for example, XLA's qkv output is column-major at 1×128.
[Part 2](kernel_profile.md) measures per-kernel GPU time and memory traffic.
