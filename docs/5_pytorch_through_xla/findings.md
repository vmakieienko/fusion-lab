# Stage 5: the unchanged PyTorch model through XLA

**Question.** The XLA numbers in Stages 1–3 come from a separate JAX port of GPT-2
(`fusion_lab/models/gpt2_jax.py`). Does the port bias the comparison? To check, the *unchanged*
PyTorch model runs through XLA as a fifth implementation, `torchax`, and is compared with the
port.

**Answer.** Mostly no. XLA builds nearly the same program from both: the same LayerNorm and
softmax fusions, the same autotuned matmul kernels for the four projections, and the full model
within a few percent. Three differences come from how the PyTorch model is written, not from
the compilers, and one of them, the GELU, says something about matmul epilogues on this GPU.

All numbers are in the [comparison report](../report/gtx-1660-ti/gpt2.md) and the intermediate
reports [torchax.md](../../results/gtx-1660-ti/gpt2/torchax.md) and
[xla.md](../../results/gtx-1660-ti/gpt2/xla.md).

## How

[torchax](https://github.com/google/torchax) runs PyTorch code on top of JAX: every ATen op is
implemented with `jax.numpy`/`lax`. `torchax.extract_jax(module)` turns the module into a pure
JAX function plus its weights, which `jax.jit` compiles like the port
(`fusion_lab/models/gpt2_torchax.py`). There is no maintained PyTorch → XLA:GPU path otherwise:
PyTorch/XLA dropped CUDA in 2.8.

```bash
uv run scripts/3_pipeline/collect.py --impl torchax                                   # ~4 min
uv run scripts/2_fusion_analysis/dump_kernels.py --compiler torchax --scope block --shape 4x512
```

Practical notes:

- **Version.** torchax 0.0.13, the latest release, doesn't import on PyTorch 2.14: its
  mixed-precision table names ATen ops that no longer exist (`prod.dim_Dimname`, `cholesky`).
  The nightly `0.0.14.dev20261108` works and is pinned.
- **Profiler.** On import, torchax renames PyTorch's private backend to `jax`. After that,
  `torch.profiler` still records the CUDA kernels but labels them with that backend's device
  type instead of `CUDA`. The kernel counting in `bench.py` and `timeline.py` now treats every
  non-CPU event as a GPU event.
- **Memory.** A torchax process holds the PyTorch weights and torchax's JAX copy; the harness
  now loads the port's parameters only when they're used. One full-model timeline trial still
  ran out of memory once during XLA's matmul autotuning and passed on retry (6 GB card, about
  1 GB held by the WSL desktop).
- **Accuracy.** Within tolerance, but the closest to it of all implementations
  ([accuracy](../report/gtx-1660-ti/gpt2.md#accuracy)). torchax lowers softmax and GELU to
  `jax.nn` and has its own LayerNorm, so the fp32 rounding differs from both eager and the
  port. The difference is deterministic.

## What's the same

- **LayerNorm**: the same five fusions per LayerNorm, split reductions as in the port.
- **Softmax**: the same three fusions (max, sum, normalize).
- **The four projection matmuls**: the same autotuned `volta_sgemm_128x128_tn` kernels at the
  same times ([matmuls](../report/gtx-1660-ti/gpt2.md#matmuls)).
- **Bias + residual epilogues**: the attention and MLP output projections get the same cuBLASLt
  `BIAS` epilogue with the residual accumulated in place, and the same extra epilogue launch.

## What differs, and why

Compare the two kernel maps side by side in the [report](../report/gtx-1660-ti/gpt2.md#kernel-map).

1. **The causal mask is computed on every call.** The PyTorch model keeps the mask as a
   buffer and applies `~mask`. That's one extra kernel per layer, and so one per block. The port
   builds the mask with `iota` inside the softmax fusion, for free.
2. **The qkv split takes two kernels instead of one.** The PyTorch model splits q, k and v and
   transposes k as separate ops; XLA writes kᵀ and q/v in two transpose fusions. The port's
   formulation gives one fusion.
3. **The attention matmuls are slower.** With the PyTorch layout, `[B·heads, T, d]` after a
   reshape, autotuning picks `volta_sgemm_32x128_nn` for both q·kᵀ and att·v. The port's
   einsum, with two batch dimensions, gets a faster `_nt` kernel and a `magma` kernel
   ([matmuls](../report/gtx-1660-ti/gpt2.md#matmuls)).
4. **GELU moves into a cuBLASLt epilogue, at the same cost.** For the PyTorch model, XLA uses
   cuBLASLt's `BIAS_GELU` epilogue on the MLP's first matmul instead of a separate fusion. On
   this GPU (Turing, fp32), cuBLASLt doesn't fuse that epilogue into the GEMM: it runs as a
   separate `cublasLt::globalKernel` launch that takes as long as the port's GELU fusion
   (per-kernel tables in [torchax.md](../../results/gtx-1660-ti/gpt2/torchax.md) and
   [xla.md](../../results/gtx-1660-ti/gpt2/xla.md)). It saves nothing here.

Two side effects on the tables:

- **Kernel counts.** On the full model the PyTorch version launches 25 more kernels per call
  ([baseline](../report/gtx-1660-ti/gpt2.md#baseline)): per layer, the mask and the second split
  kernel, plus one more cuBLASLt epilogue launch; minus the GELU fusion. The optimized HLO alone
  differs by 13 (mask per layer, plus the embedding), and the rest is cuBLASLt's own launches.
- **"Generated" vs "matmul library" time.** The per-kernel profile counts cuBLASLt's epilogue
  launches as matmul library time. Moving the GELU into cuBLASLt therefore makes torchax's
  generated kernels look faster and its matmuls slower than the port's
  ([kernel profile](../report/gtx-1660-ti/gpt2.md#kernel-profile)). The fair comparison is the total
  kernel time per block, where the PyTorch version is slightly slower: the mask, the extra split
  kernel and the slower attention matmuls.

## Consequences for the earlier stages

- **The XLA vs Inductor comparison stands.** The port gives XLA a slightly *better* program
  than the PyTorch model would (no mask kernel, better attention matmuls). The Stage 2
  conclusions don't depend on it: XLA's lead out of the box is matmul autotuning, and with
  TunableOp Inductor beats XLA by more than the port's advantage.
- **Matmul epilogues on this GPU are not worth much through cuBLASLt.** Both XLA programs show
  that cuBLASLt's bias, residual and GELU epilogues run as separate kernels in fp32 on Turing.
  The Stage 6 epilogue estimate is updated accordingly: a real gain needs a GEMM that applies
  the epilogue in its own registers (an own GEMM template), not cuBLASLt.
