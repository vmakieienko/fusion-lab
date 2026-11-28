# Fusion analysis, part 2: Where the time goes

[Part 1](kernel_map.md) showed that Inductor launches fewer kernels than XLA for one block,
yet XLA runs the full model much faster at 4×512. This page profiles every kernel to find out
why. Numbers are in the [comparison report](../report/gtx-1660-ti/gpt2.md); this page links to
them.

**Short answer: kernel fusion isn't what separates them, matmul selection is.** XLA autotunes
its cuBLASLt matmul algorithms at compile time; Inductor calls cuBLAS with heuristic algorithm
choice and can't autotune on this GPU. Turn XLA's autotuning off and it runs at Inductor's
speed. Give PyTorch autotuned cuBLASLt matmuls too (TunableOp) and Inductor is *faster* than
XLA, because its fusion is better.

## Method

`scripts/2_fusion_analysis/profile_kernels.py` runs one forward pass of one block (after
compilation and warm-up) under Nsight Compute and records each kernel's duration and DRAM bytes
read and written. The pipeline runs it for every configuration marked `ncu` in
`fusion_lab/pipeline.py`, and sorts each kernel into matmul library (cuBLAS/cuBLASLt, including
cuBLASLt's extra epilogue launches) or generated (everything else).

`ncu` replays each kernel on its own, with caches flushed and clocks locked to base. The
per-kernel numbers are therefore cold-cache and add up to slightly more than the steady-state
latency, but they are comparable across compilers. The report's
[kernel profile](../report/gtx-1660-ti/gpt2.md#kernel-profile) puts the kernel sums next to the
benchmark wall time.

## One block: matmuls vs everything else

See [kernel profile](../report/gtx-1660-ti/gpt2.md#kernel-profile). In the default configurations:

- **Matmuls are most of the block time** for every implementation. The kernels each compiler
  generates itself (LayerNorm, softmax, GELU, bias, residual, layout copies) are a small share.
- **Inductor's generated kernels are faster and move less memory than XLA's**: single-pass
  LayerNorm and an online softmax against XLA's split reductions.
- **In matmul time, XLA is about twice as fast as Inductor.** That decides the block.

## Matmul by matmul

See [matmuls one by one](../report/gtx-1660-ti/gpt2.md#matmuls) for time, DRAM read and the chosen
kernel of each of the six matmuls of a block:

| matmul | shape (M×K → N) |
|---|---|
| qkv | 2048×768 → 2304 |
| q·kᵀ | 48 × (512×64 → 512) |
| att·v | 48 × (512×512 → 64) |
| attn proj | 2048×768 → 768 |
| mlp fc | 2048×768 → 3072 |
| mlp proj | 2048×3072 → 768 |

The three large linear layers make the difference. For mlp proj the two inputs together are
35 MB. XLA's autotuned 128×128-tile kernel reads about twice that from DRAM. The 64×64-tile
kernel cuBLAS's heuristic gives Inductor rereads the inputs many times. On this memory-bound
GPU (fp32, no tensor cores) that rereading is the cost.

Inductor and eager get different kernels for the same layer because they call cuBLAS
differently. Eager's `F.linear` goes through `addmm`, which hands the bias to cuBLAS; Inductor
moves the bias into its own Triton kernel and calls plain `mm`. cuBLAS's heuristics then pick a
different algorithm, and for these shapes a worse one.

## Experiments: is it really the matmul algorithm?

Two switches, both configurations in the pipeline:

- `xla/no_autotune` (`--xla_gpu_autotune_level=0`) stops XLA from timing candidate cuBLASLt
  algorithms at compile time; it then takes the heuristic choice, as Inductor does.
- `eager/cublaslt`, `inductor/cublaslt` (`--torch-blas cublaslt`) route PyTorch's matmuls
  (eager, and Inductor's extern `mm`) through cuBLASLt, the library XLA uses, instead of
  classic cuBLAS.

Results: [all configurations, full model](../report/gtx-1660-ti/gpt2.md#configs-model) and
[one block](../report/gtx-1660-ti/gpt2.md#configs-block); per shape in
[configurations across shapes](../report/gtx-1660-ti/gpt2.md#configs-shapes).

Without autotuning, XLA is about as slow as Inductor on the full model, so its whole lead comes
from compile-time matmul autotuning. Moving Inductor to cuBLASLt closes part of the gap. The
rest is algorithm choice, which Inductor would need autotuning for, and here it can't: Inductor
enables matmul autotuning (`max_autotune_gemm`) only on GPUs with at least 68 SMs
(`torch/_inductor/utils.py`, `is_big_gpu`, the RTX 3080's count). The GTX 1660 Ti has 24,
hence the "Not enough SMs to use max_autotune_gemm mode" warning. Even with that mode on,
Inductor would choose between the cuBLAS call and its own Triton matmul templates; it does not
search cuBLAS's algorithm list the way XLA does.

## Experiment: force Inductor's matmul autotuning

Configurations `inductor/autotune` and `inductor/autotune_cublaslt` (contestant
`torch_compile_autotune` in `fusion_lab/bench.py`) compile with
`mode="max-autotune-no-cudagraphs"` and replace `is_big_gpu()` so the 24-SM check passes
(`force_inductor_gemm_autotune`). Inductor then times its Triton matmul templates against the
cuBLAS call for every matmul shape and keeps the fastest.

Autotuning gains little over the default, and with cuBLASLt it is no better than plain
cuBLASLt without autotuning, while compile time goes from seconds to minutes ([all configurations](../report/gtx-1660-ti/gpt2.md#configs-model),
compile column). The autotuning output in the trial log
(`results/gtx-1660-ti/gpt2/raw/inductor/bench_autotune_autotune.txt`, extracted from the trial log) shows why. For the
large linear layers the winning candidate (a Triton template for some shapes, the cuBLAS call
for others) takes about twice as long as XLA's autotuned cuBLASLt kernel
([matmuls one by one](../report/gtx-1660-ti/gpt2.md#matmuls), XLA column). Triton's fp32 templates
clearly win only on the attention batched matmuls. Inductor's candidate set simply doesn't contain the algorithm XLA
finds: it autotunes *which implementation*, while XLA autotunes *which cuBLASLt algorithm*.

## Experiment: the same autotuned matmuls on both sides

PyTorch has its own runtime GEMM autotuner, TunableOp (`torch.cuda.tunable`). On the first
call of each matmul shape it times up to N cuBLASLt heuristic candidates and keeps the fastest:
the same kind of search XLA runs at compile time. It applies to matmuls routed through
cuBLASLt, so it is combined with `--torch-blas cublaslt`. Inductor's library `mm` and `bmm`
calls go through it as well. Configurations: `eager/tunableop`, `inductor/tunableop` (8
candidates) and `inductor/tunableop64`. TunableOp's rotating buffer is turned off
(`fusion_lab/bench.py`, `configure_torch_blas`). With it on, tuning the batch-1 attention `bmm`
reads out of bounds: q and k are overlapping strided views into the qkv output, and the
rotating copies are sized too small for them.

With matmuls on equal footing, **Inductor is faster than XLA**, per block and for the full
model ([key numbers](../report/gtx-1660-ti/gpt2.md#key-numbers)); 64 candidates instead of 8 change
nothing ([all configurations](../report/gtx-1660-ti/gpt2.md#configs-model)).

In the per-kernel profile ([kernel profile](../report/gtx-1660-ti/gpt2.md#kernel-profile),
[matmuls one by one](../report/gtx-1660-ti/gpt2.md#matmuls)), the large linear layers now run the
same cuBLAS kernel (`volta_sgemm_128x128_tn`) on both sides. XLA keeps a small matmul edge: for
mlp proj Inductor gets a slower variant of that kernel, and its attention `bmm` calls still use
the classic cuBLAS kernels. What remains is fusion: **Inductor's generated kernels take less
time and move fewer bytes than XLA's**, through one-pass LayerNorm (1 kernel vs 5) and online
softmax (1 vs 3).

The kernel-time sums of the two are close, yet in the benchmark Inductor is clearly faster per
block. Something outside the kernels costs XLA time; [part 3](timeline.md) finds what.

## What this means for the comparison

- On this hardware the result is decided by **matmul algorithm selection**, an area that sits next
  to fusion but isn't fusion. Forcing Inductor's own autotuning doesn't close the gap; giving
  PyTorch autotuned cuBLASLt (TunableOp) does, and then Inductor is ahead.
- On the kernels they generate, **Inductor's fusion is better** for this block: fewer kernels and
  less DRAM traffic. The differences are where part 1 pointed: LayerNorm (1 kernel vs 5) and
  softmax (1 vs 3).
- XLA's design of pushing bias, residual and scale into the matmul epilogue costs it little: two
  short extra `cublasLt::globalKernel` epilogue launches per block.
- These conclusions are for one small, old GPU (Turing, 24 SMs, fp32 without tensor cores). On a
  big GPU Inductor would autotune its Triton matmuls, and the matmul picture could reverse.
