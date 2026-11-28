# Stage 4: own fusing compiler

> Stage 6 added optimization flags, matmul epilogues and a fused causal attention kernel on top of
> the design below; with them the full model runs in 118 ms (98 kernels) instead of 131 ms. See
> [guided optimization](../6_guided_optimization/findings.md). The tables here describe the Stage 4 plan
> (`--options none,+horizontal,+row_absorb,+transposed_copy,+view_index,+register_carry,+row_block`).

A small compiler, `fusion_lab.compiler`, about 1500 lines of Python. It takes the PyTorch
GPT-2 (one block or the full model), fuses everything except the matmuls into hand-designed
kernel templates, emits CUDA C, compiles it at runtime with NVRTC and launches it on PyTorch's
stream. It runs in the pipeline as a fourth implementation, `own`. Every number below
comes from the generated [comparison report](../report/gtx-1660-ti/gpt2.md).

```python
from fusion_lab import compiler
compiled = compiler.compile(model, (idx,))   # static shapes: compile per input shape
logits = compiled(idx)
```

Check it, print the pass statistics and the step plan, and optionally the CUDA C:

```bash
uv run scripts/4_own_compiler/check_own_compiler.py
uv run scripts/4_own_compiler/check_own_compiler.py --scope block --shape 4x512 --source
uv run scripts/2_fusion_analysis/dump_kernels.py --compiler own --scope block --shape 4x512   # kernels_own.md, own_source.cu
uv run scripts/3_pipeline/collect.py --impl own                                              # every measurement, ~5 min
```

## Pipeline

```mermaid
flowchart LR
  A[nn.Module] -->|torch.export<br>run_decompositions| B[core ATen graph]
  B -->|capture.py| C[IR]
  C -->|passes.py<br>fold, views, CSE, DCE| D[IR]
  D -->|fusion.py| E[steps:<br>library matmuls,<br>pointwise and row kernels]
  E -->|codegen.py| F[CUDA C]
  F -->|runtime.py<br>NVRTC, cuLaunchKernel| G[launch plan]
```

| file | what it does |
|---|---|
| `ir.py` | Nodes: `input`, `const`, `scalar`, `view` (any strided view: shape, strides, offset), `pointwise`, `gather` (embedding), `reduce` (sum/max over the last axis), `mm`, `bmm`. `interpret()` is the reference semantics, written with torch ops. |
| `capture.py` | `torch.export` plus decompositions, then lowering of the core ATen ops GPT-2 uses. LayerNorm, softmax and GELU are split into reductions and pointwise ops; `addmm` becomes `mm` + bias add, so the bias can fuse into the next kernel. Every node keeps its module path and ATen op, which the kernel map shows. |
| `passes.py` | Constant folding (the causal mask, `arange`), view simplification (a chain of reshape/permute/slice collapses into one strided view where PyTorch's stride rules allow it), CSE, DCE. With `check=True` each pass is checked against the interpreter. |
| `fusion.py` | Decides what goes to memory and groups the rest into kernels (below). |
| `codegen.py` | CUDA C for the two kernel templates. Index arithmetic for views is symbolic. |
| `runtime.py` | One NVRTC module of deduplicated kernels (the full model needs 6 distinct kernels for 73 launches), a static buffer plan with reuse, precomputed launch arguments, and matmuls through `torch.mm`/`torch.bmm(out=)`. |

## Fusion rules

1. **Matmuls are library calls**, through PyTorch, so `--torch-blas cublaslt` and TunableOp
   apply to them exactly as they do to eager and Inductor. That keeps the comparison on the
   generated kernels. An operand that is a single strided view cuBLAS can read is passed in
   place: the attention-output view at batch 1, kᵀ, the weights. Any other operand gets a copy
   that fuses into its producer. kᵀ is read transposed, so its copy is written in source order
   and handed to cuBLAS as a transposed view; both the copy's reads and its writes are
   coalesced.
2. **Graph outputs and matmul operands are materialized.**
3. **A value with several consumers** is recomputed in each consumer unless that would reload
   more than one full-size tensor. Broadcast loads such as biases and LayerNorm weights don't
   count.
4. **Row kernels.** Reductions over the same rows that depend on each other form one kernel:
   LayerNorm's mean and variance, softmax's max and sum. The kernel also takes every stored
   value that depends on those reductions and every same-shape stored value that only feeds
   them. In practice that means the residual add before `ln_2` is computed, stored and
   normalized in a single pass.
5. **Pointwise kernels** for everything else. Independent kernels with the same size and the
   same inputs merge into one launch: the q, k and v copies come out of one kernel.

The result for one block is 13 launches: 6 library matmuls and 7 generated kernels. Inductor
launches 15 and XLA 22 ([kernel map](../report/gtx-1660-ti/gpt2.md#kernel-map)).

| # | step | contents |
|--:|---|---|
| 0 | row | LayerNorm 1 |
| 1 | mm | qkv |
| 2 | pointwise ×3 | qkv bias add and copy to q, kᵀ, v in head layout (batch > 1) |
| 3 | bmm | q·kᵀ |
| 4 | row | scale, causal mask, softmax |
| 5 | bmm | att·v |
| 6 | pointwise | merge heads |
| 7 | mm | attn proj |
| 8 | row ×2 out | proj bias + residual (stored), LayerNorm 2 |
| 9 | mm | mlp fc |
| 10 | pointwise | fc bias + GELU |
| 11 | mm | mlp proj |
| 12 | pointwise | proj bias + residual |

## Kernel templates

**Pointwise.** One thread per output element, 256 per block. Each root expression is inlined
down to stored buffers. A view turns into index arithmetic, simplified in three steps: a
plain reshape keeps the linear index; a view whose dimensions each map to one input
dimension (permute, slice, split, broadcast) gets per-dimension indices with no division;
anything else unravels the linear address with `/` and `%`. Indices are 32-bit unless some
tensor has 2³¹ elements or more.

**Row.** One thread block per row, sized for about four elements per thread (32 to 256
threads). Each thread first loads every distinct input element it needs into registers. Then
each reduction runs in turn, as a block reduction (warp shuffles plus 32 floats of shared
memory) broadcast to all threads. Element values computed for one reduction stay in
registers for the next ones and for the epilogue. A row is read once and written once:
softmax at T = 512 costs one read and one write of the scores. This is the same one-pass
design as Inductor's persistent reductions, and it is where XLA's split reductions lose
([findings](../2_fusion_analysis/findings.md)). Rows longer than 2048 elements aren't
supported; GPT-2 small needs at most 3072 (the GELU) as a pointwise op, and 768 or T as rows.

## Results

From the [key numbers](../report/gtx-1660-ti/gpt2.md#key-numbers), the
[configuration tables](../report/gtx-1660-ti/gpt2.md#configs-model) and the
[per-kernel profile](../report/gtx-1660-ti/gpt2.md#kernel-profile):

- **Correct**: within the 1e-3 tolerance of Hugging Face, argmax agreement 1.0
  ([accuracy](../report/gtx-1660-ti/gpt2.md#accuracy)).
- **With TunableOp matmuls, the own compiler matches Inductor and beats XLA** on the full model
  at 4 × 512. With PyTorch's default cuBLAS heuristics it is as slow as Inductor's default,
  for the same reason: the matmul kernels are the same.
- **Generated kernels per block** (ncu): 7 kernels against Inductor's 9 and XLA's 16. Their
  time and DRAM traffic are close to Inductor's and well below XLA's. The softmax row kernel is
  the largest, as it is for every compiler.
- **Compile time**: the full model compiles in a few seconds, mostly `torch.export`. Inductor
  takes about 10 s with its caches off; XLA is fastest.
- **Launch overhead**: the runtime is a Python loop over a precomputed plan, with no CUDA
  graphs. The [timeline](../report/gtx-1660-ti/gpt2.md#timeline) shows it keeps the GPU busy: gaps
  between kernels per call are a fraction of a millisecond even for the full model.

What the remaining gap to a production compiler is about:

- **No matmul epilogue fusion.** The bias add after each matmul is a separate read of the
  matmul output, fused into the next kernel but never into the GEMM. XLA folds it into
  cuBLASLt's epilogue. Doing this needs either cuBLASLt epilogues through the C API or an own
  GEMM template, like Inductor's Triton templates.
- **No attention fusion.** q·kᵀ, softmax and att·v are three launches with the 48 × 512 × 512
  score matrix stored in between. A flash-attention-style kernel would remove that traffic.
  None of the three compilers does it in this setup.
- **Static shapes only**, fp32 only, CUDA only.

## Notes on the measurements

- Kernel counts in the [baseline](../report/gtx-1660-ti/gpt2.md#baseline) come from the last of three
  profiled calls, each preceded by a marker kernel. CUPTI starts recording asynchronously and
  used to miss the first few launches of a single profiled call; the own compiler's full model
  then showed 141 kernels instead of the 146 its plan launches. All benchmark trials were re-run
  after the fix.
- The difference between the own compiler and Inductor, both with TunableOp, is within
  run-to-run variation (about 1–2% on the full model between collections).
