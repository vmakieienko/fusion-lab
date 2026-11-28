# Fusion analysis, part 2: Where the time goes

[Part 1](kernel_map.md) showed that Inductor launches fewer kernels than XLA
(15 vs 22 for one block at 4×512), yet XLA runs the full model 1.8× faster at that shape.
This page profiles every kernel to find out why.

**Short answer: kernel fusion isn't what separates them, matmul selection is.** XLA autotunes
its cuBLASLt matmul algorithms at compile time; Inductor calls cuBLAS with heuristic algorithm
choice and can't autotune on this GPU. Turn XLA's autotuning off and it runs at Inductor's
speed. Give PyTorch autotuned cuBLASLt matmuls too (TunableOp) and Inductor is *faster* than
XLA, because its fusion is better.

## Method

`uv run scripts/2_fusion_analysis/profile_kernels.py --scope block --shape 4x512` runs one forward pass of one
block (after compilation and warm-up) for each contestant under Nsight Compute, and records each
kernel's duration and DRAM bytes read and written. Raw data: `results/ncu_block_4x512.csv`.

`ncu` replays each kernel on its own, with caches flushed and clocks locked to base, so per-kernel
numbers are cold-cache and add up to slightly more than steady-state latency. They are comparable
across compilers. The sums (13.9 / 14.8 / 8.4 ms) agree with `bench.py`'s latencies
(13.4 / 15.4 / 9.2 ms).

## One block at 4×512: matmuls vs everything else

| | matmul kernels | matmul time | matmul DRAM read | other kernels | other time | other DRAM read + write | **total** |
|---|--:|--:|--:|--:|--:|--:|--:|
| PyTorch eager | 6 | 11.43 ms | 608 MB | 13 | 2.47 ms | 490 MB | **13.90 ms** |
| Inductor | 6 | **13.68 ms** | **1312 MB** | 9 | **1.17 ms** | **263 MB** | **14.85 ms** |
| XLA | 8 | **6.91 ms** | **298 MB** | 16 | 1.46 ms | 356 MB | **8.38 ms** |

The parts each compiler generates itself (LayerNorm, softmax, GELU, bias, residual, layout
copies) take 1.2 ms in Inductor and 1.5 ms in XLA. **Inductor's fusion wins here:** single-pass
LayerNorm and an online softmax move 26% fewer bytes than XLA's split reductions. But that work is
only 8% of Inductor's block time and 17% of XLA's. Matmuls take the rest, and there XLA is 2× faster.

## Matmul by matmul

| matmul (M×K → N) | eager | Inductor | XLA |
|---|---|---|---|
| qkv (2048×768 → 2304) | 2.47 ms, `sgemm_128x32_tn` | 2.52 ms, `magma_sgemmEx`, 243 MB | **1.43 ms**, `sgemm_128x128_tn`, 51 MB |
| q·kᵀ (48 × 512×64 → 512) | 0.63 ms | 0.65 ms | 0.53 ms |
| att·v (48 × 512×512 → 64) | 0.95 ms | 0.60 ms | 0.55 ms |
| attn proj (2048×768 → 768) | 0.83 ms | 0.65 ms | 0.49 + 0.09 ms epilogue |
| mlp fc (2048×768 → 3072) | 3.27 ms | 3.54 ms, `magma_sgemmEx`, 336 MB | **1.90 ms**, `sgemm_128x128_tn`, 67 MB |
| mlp proj (2048×3072 → 768) | 3.27 ms | **5.72 ms**, `sgemm_64x64_tn`, **593 MB** | **1.85 ms** + 0.09 ms epilogue, 73 MB |

The three large linear layers make the difference. For mlp proj the two inputs together are
35 MB. XLA's 128×128-tile kernel reads 73 MB from DRAM (each input about twice); the
64×64-tile kernel cuBLAS gives Inductor reads 593 MB, rereading the inputs 17 times. On this
memory-bound GPU (fp32, no tensor cores) that rereading is the cost.

Inductor and eager get different kernels for the same layer because they call cuBLAS
differently. Eager's `F.linear` goes through `addmm`, which hands the bias to cuBLAS; Inductor moves the bias into
its own Triton kernel and calls plain `mm`. cuBLAS's heuristics then pick a different
algorithm, and for these shapes a worse one.

## Experiments: is it really the matmul algorithm?

Two switches, each reproducible with `scripts/1_baseline/bench.py`:

- `--xla-autotune-level 0` stops XLA from timing candidate cuBLASLt algorithms at compile time;
  it then takes the heuristic choice, as Inductor does.
- `--torch-blas cublaslt` routes PyTorch's matmuls (eager, and Inductor's extern `mm`) through
  cuBLASLt, the library XLA uses, instead of classic cuBLAS.

Median latency, 4×512:

| | block | full model |
|---|--:|--:|
| XLA (default: autotuned) | **9.2 ms** | **136.1 ms** |
| XLA, autotuning off | 17.0 ms | 252.6 ms |
| Inductor (default: cuBLAS) | 15.4 ms | 245.3 ms |
| Inductor, cuBLASLt | 12.2 ms | 182.7 ms |
| eager (default: cuBLAS) | 13.4 ms | 220.7 ms |
| eager, cuBLASLt | 13.5 ms | 198.9 ms |

Without autotuning, XLA is as slow as Inductor on the full model (253 vs 245 ms). Its whole
lead comes from compile-time matmul autotuning. Moving Inductor to cuBLASLt closes about half
the gap. The rest is algorithm choice, which Inductor would need autotuning for, and here it
can't: Inductor enables matmul autotuning (`max_autotune_gemm`) only on GPUs with at least 68
SMs (`torch/_inductor/utils.py`, `is_big_gpu`, the RTX 3080's count). The GTX 1660 Ti has 24,
hence the "Not enough SMs to use max_autotune_gemm mode" warning. Even with that mode on,
Inductor would choose between the cuBLAS call and its own Triton matmul templates; it does not
search cuBLAS's algorithm list the way XLA does.

## Experiment: force Inductor's matmul autotuning

Contestant `torch_compile_autotune` (opt-in in `scripts/1_baseline/bench.py`) compiles with
`mode="max-autotune-no-cudagraphs"` and replaces `is_big_gpu()` so the 24-SM check passes
(`fusion_lab/bench.py`, `force_inductor_gemm_autotune`). Inductor then times its Triton matmul
templates against the cuBLAS call for every matmul shape and keeps the fastest.
Raw data: `results/exp_inductor_autotune_*_4x512.json`.

| Inductor, 4×512 | block | full model | model compile |
|---|--:|--:|--:|
| default | 15.4 ms | 245.3 ms | 12 s |
| cuBLASLt | 12.2 ms | 182.7 ms | 12 s |
| autotune, cuBLAS | 13.6 ms | 229.3 ms | 235 s |
| autotune, cuBLASLt | 12.1 ms | 188.3 ms | 218 s |
| *XLA, for reference* | *9.2 ms* | *136.1 ms* | *2 s* |

Autotuning gains 6% with classic cuBLAS and nothing on top of cuBLASLt, at 20× the compile
time. The autotune logs show why: for the two largest linear layers (2048×768 → 3072 and
2048×3072 → 768) the best candidate takes about 3–4 ms, whether a Triton template or the
cuBLAS call. XLA's autotuned cuBLASLt kernel does the same work in 1.9 ms. Triton's fp32 templates win only
on the attention batched matmuls (0.36–0.39 ms vs 0.60–0.65 ms for cuBLAS). Inductor's candidate
set simply doesn't contain the algorithm XLA finds: it autotunes *which implementation*, while
XLA autotunes *which cuBLASLt algorithm*.

## Experiment: the same autotuned matmuls on both sides

PyTorch has its own runtime GEMM autotuner, TunableOp (`torch.cuda.tunable`). On the first
call of each matmul shape it times up to N cuBLASLt heuristic candidates and keeps the fastest:
the same kind of search XLA runs at compile time. It applies to matmuls routed through
cuBLASLt, so it is combined with `--torch-blas cublaslt`. Inductor's library `mm` and `bmm`
calls go through it as well.

```bash
uv run scripts/1_baseline/bench.py --scope both --shapes 4x512 --contestants torch_eager torch_compile \
    --torch-blas cublaslt --torch-tunableop 8
uv run scripts/2_fusion_analysis/profile_kernels.py --contestants torch_eager torch_compile \
    --torch-blas cublaslt --torch-tunableop 8 --tag tunableop
```

Raw data: `results/exp_torch_tunableop{8,64}_4x512.json`, `results/ncu_block_4x512_tunableop.csv`.

Median latency, 4×512:

| | block | full model |
|---|--:|--:|
| **Inductor, cuBLASLt + TunableOp** | **8.4 ms** | **131.7 ms** |
| XLA (autotuned cuBLASLt) | 9.2 ms | 136.1 ms |
| eager, cuBLASLt + TunableOp | 9.5 ms | 146.0 ms |

64 candidates instead of 8 change nothing (8.4 / 131.2 ms). **With matmuls on equal footing,
Inductor is faster than XLA**: by 9% per block and 3% for the full model.

Per-kernel profile of one block, Inductor + TunableOp vs XLA:

| | matmul time | matmul DRAM read | other kernels | other time | other DRAM read + write | sum |
|---|--:|--:|--:|--:|--:|--:|
| Inductor + TunableOp | 7.22 ms | 334 MB | 9 | **1.09 ms** | **263 MB** | 8.31 ms |
| XLA | 6.91 ms | 298 MB | 16 | 1.46 ms | 356 MB | 8.38 ms |

The large linear layers now run the same cuBLAS kernel (`volta_sgemm_128x128_tn`, same grid)
on both sides. XLA keeps a 0.3 ms matmul edge: for mlp proj Inductor gets a split-K variant
(grid z = 4, 2.08 vs 1.85 ms), and its two attention `bmm` calls still use the classic cuBLAS
kernels. What remains is fusion. **Inductor's generated kernels take 25% less time and move 26%
fewer bytes than XLA's**: one-pass LayerNorm (1 kernel vs 5) and online softmax (1 vs 3).

The kernel-time sums are almost equal (8.31 vs 8.38 ms), yet in the benchmark Inductor is 0.8 ms
faster per block. Something outside the kernels costs XLA time: gaps between launches, which
there are more of with 24 kernels than with 15. Nsight Systems shows the timeline; that is the
next step.

## What this means for the comparison

- On this hardware the result is decided by **matmul algorithm selection**, an area that sits next
  to fusion but isn't fusion. Forcing Inductor's own autotuning doesn't close the gap; giving
  PyTorch autotuned cuBLASLt (TunableOp) does, and then Inductor is ahead.
- On those generated kernels, **Inductor's fusion is better** for this block: 9 kernels and
  263 MB of traffic against XLA's 16 kernels and 356 MB. The differences are where part 1
  pointed: LayerNorm (1 kernel vs 5) and softmax (1 vs 3).
- XLA's design of pushing bias, residual and scale into the matmul epilogue costs it little: two
  extra 0.09 ms `cublasLt::globalKernel` epilogue launches.
- These conclusions are for one small, old GPU (Turing, 24 SMs, fp32 without tensor cores). On a
  big GPU Inductor would autotune its Triton matmuls, and the matmul picture could reverse.

## Next

- Nsight Systems timeline: where do XLA's extra 0.8 ms per block outside the kernels go?
- Profile the generated kernels in detail: achieved DRAM bandwidth vs peak for LayerNorm and softmax.
