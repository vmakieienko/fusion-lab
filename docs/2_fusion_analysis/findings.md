# Fusion analysis findings: XLA vs TorchInductor on GPT-2 small

GPT-2 small (124M), fp32, inference, fixed shapes, on a GeForce GTX 1660 Ti (Turing, sm_75,
24 SMs, 6 GB, no tensor cores) under WSL2. JAX 0.12.1 (XLA), PyTorch 2.14.1 (Inductor),
CUDA 12.6. Unless noted, numbers are for batch 4 × sequence 512, the shape with the largest gap.

Details and raw data:
[kernel map](kernel_map.md) · [per-kernel profile and experiments](kernel_profile.md) ·
[timeline](timeline.md) · `results/`.

## Summary

1. **Out of the box, XLA is 1.8× faster than Inductor** on the full model (136 vs 245 ms),
   while launching more kernels (294 vs 170).
2. **The gap isn't fusion, it's matmul selection.** Matmuls are 82–92% of the time. XLA autotunes
   its cuBLASLt algorithms at compile time; Inductor calls cuBLAS with heuristic choice and,
   on a GPU below 68 SMs, doesn't autotune at all. With autotuning off, XLA drops to 253 ms.
3. **Forcing Inductor's own autotuning doesn't help** (229 ms): its candidates, Triton fp32
   templates and the cuBLAS call, don't include the algorithm XLA finds.
4. **With equal matmuls, Inductor wins.** Giving PyTorch autotuned cuBLASLt (TunableOp) brings
   Inductor to **131.7 ms vs XLA's 136.1 ms**. The difference is now fusion: Inductor's generated
   kernels are 25% faster per block and move 26% less memory.
5. **Both keep the GPU saturated.** XLA's command buffers make launches nearly free, but each
   JAX call pays a fixed ~1.2–1.6 ms in this setup. That's 13% of a single-block call and 1% of
   the full model.

## Full model, 4×512

```mermaid
xychart-beta
    title "Full model, batch 4 x seq 512: median latency (ms, lower is better)"
    x-axis ["XLA no-autotune", "Inductor", "Inductor autotune", "eager", "Inductor cuBLASLt", "XLA", "Inductor TunableOp"]
    y-axis "ms" 0 --> 260
    bar [252.6, 245.3, 229.3, 220.7, 182.7, 136.1, 131.7]
```

| Configuration | median | what changes |
|---|--:|---|
| XLA, autotuning off (`--xla-autotune-level 0`) | 252.6 ms | cuBLASLt, heuristic algorithm choice |
| Inductor, default | 245.3 ms | cuBLAS, heuristic algorithm choice |
| Inductor, max-autotune forced (`torch_compile_autotune`) | 229.3 ms | Triton templates vs the cuBLAS call |
| eager PyTorch | 220.7 ms | no compiler |
| Inductor, cuBLASLt (`--torch-blas cublaslt`) | 182.7 ms | cuBLASLt, heuristic choice |
| **XLA, default** | **136.1 ms** | cuBLASLt, autotuned |
| **Inductor, cuBLASLt + TunableOp** | **131.7 ms** | cuBLASLt, autotuned |

Cold compile time for the full model: XLA under 2 s, Inductor 7–12 s, Inductor with
forced max-autotune about 220–235 s. TunableOp adds its tuning to the first call (a few
seconds).

## One block, kernel by kernel

What each compiler launches for one transformer block. Orange is matmul-library calls; blue is
kernels the compiler generates. Dashed are extra launches by cuBLASLt itself (seen in profiles,
not in the HLO).

```mermaid
flowchart LR
    subgraph XLA["XLA: 22 kernels (+2 cuBLASLt epilogue launches)"]
        direction LR
        x1["LayerNorm<br/>5 kernels"]:::gen --> x2["qkv matmul<br/>+ bias"]:::mm --> x3["split heads<br/>1 transpose"]:::gen --> x4["q·kᵀ matmul<br/>× 0.125"]:::mm --> x5["softmax<br/>3 kernels"]:::gen --> x6["att·v matmul"]:::mm --> x7["merge heads<br/>1 transpose"]:::gen --> x8["proj matmul<br/>+ bias + residual"]:::mm -.-> x8e["epilogue"]:::lt
        x8 --> x9["LayerNorm<br/>5 kernels"]:::gen --> x10["fc matmul<br/>+ bias"]:::mm --> x11["GELU"]:::gen --> x12["proj matmul<br/>+ bias + residual"]:::mm -.-> x12e["epilogue"]:::lt
    end
    subgraph IND["Inductor: 15 kernels"]
        direction LR
        i1["LayerNorm<br/>1 kernel"]:::gen --> i2["qkv mm"]:::mm --> i3["split heads + bias<br/>3 copies"]:::gen --> i4["q·kᵀ bmm"]:::mm --> i5["scale + mask + softmax<br/>1 kernel"]:::gen --> i6["att·v bmm"]:::mm --> i7["merge heads<br/>1 copy"]:::gen --> i8["proj mm"]:::mm
        i8 --> i9["bias + residual + LayerNorm<br/>1 kernel"]:::gen --> i10["fc mm"]:::mm --> i11["bias + GELU"]:::gen --> i12["proj mm"]:::mm --> i13["bias + residual"]:::gen
    end
    classDef mm fill:#f6c58f,stroke:#b8742a,color:#222
    classDef gen fill:#a9c8ec,stroke:#3d6fa8,color:#222
    classDef lt fill:#fff,stroke:#b8742a,stroke-dasharray:4 3,color:#222
```

Two strategies:

- **XLA pushes work into the matmul library.** All four biases go into cuBLASLt epilogues,
  both residual adds go in as β = 1 (the output overwrites the residual), and the attention scale
  1/√64 becomes α = 0.125. What's left is fused into simple kernels, but reductions are split:
  LayerNorm becomes 5 kernels (mean, divide, variance, rsqrt, normalize) and softmax 3 (max,
  exp-sum, divide). Each pass rereads its input from DRAM.
- **Inductor pulls work into its own Triton kernels.** Plain `mm`/`bmm` without epilogues;
  each bias and residual add is fused into the next generated kernel. LayerNorm is one pass and
  softmax is an online softmax that also applies the scale and causal mask. With batch > 1 it
  copies q, k and v into a contiguous per-head layout (3 kernels), which XLA avoids. At batch 1
  these copies disappear.

### Per-block numbers, 4×512

Per-kernel Nsight Compute profile, cold caches, summed per category. "Generated" means every
kernel that isn't a matmul.

| | matmul time | generated kernels | generated time | generated DRAM traffic | kernel sum | wall (bench) |
|---|--:|--:|--:|--:|--:|--:|
| eager | 11.43 ms | 13 | 2.47 ms | 490 MB | 13.90 ms | 13.4 ms |
| Inductor | **13.68 ms** | 9 | 1.17 ms | 263 MB | 14.85 ms | 15.4 ms |
| Inductor + TunableOp | 7.22 ms | 9 | **1.09 ms** | **263 MB** | 8.31 ms | **8.4 ms** |
| XLA | 6.91 ms | 16 | 1.46 ms | 356 MB | 8.38 ms | 9.2 ms |

The matmul that matters most is the MLP output projection (2048×3072 → 768). Its inputs total
35 MB. cuBLAS's heuristic gives Inductor a 64×64-tile kernel that reads **593 MB** in 5.7 ms;
XLA's autotuned 128×128-tile kernel reads 73 MB in 1.85 ms. On a GPU without tensor cores,
fp32 matmuls this size are limited by memory traffic, so tile size decides.

## What this says about the compilers

- **Fusion quality and matmul selection are separate axes, and on this hardware the second one
  dominates.** A benchmark that reports only end-to-end latency would credit XLA's fusion
  for a win that comes from its GEMM autotuner.
- **Inductor's fusion is better for this model.** One-pass LayerNorm and online softmax beat
  XLA's split reductions, and fusing biases and residuals into the next kernel costs nothing
  extra. XLA's epilogue approach is cheap, two 0.09 ms extra launches per block, but its split
  reductions cost 26% more traffic.
- **Inductor's defaults are tuned for big GPUs.** Matmul autotuning is disabled below 68 SMs, and
  even when forced it searches implementations (Triton vs cuBLAS), not cuBLASLt's algorithm list.
  PyTorch has that search (TunableOp), but it is opt-in and separate from `torch.compile`.
- **XLA's launch path is tighter** (command buffers, 0.4 µs between kernels), but in this setup
  each JAX call pays a fixed overhead after the kernels finish. It only matters for small
  workloads.

## Caveats

- One small, old GPU: Turing, 24 SMs, fp32 only. On an A100/H100 with TF32/bf16 tensor cores
  Inductor autotunes its Triton matmuls by default, and the matmul picture may reverse. The
  fusion comparison is more likely to carry over.
- WSL2: Nsight Systems has no GPU trace here, and the JAX per-call overhead may be specific to it.
- Inference only, fixed shapes, no CUDA graphs on the PyTorch side (`max-autotune-no-cudagraphs`
  was used for the autotune variant so launch behaviour stays comparable).
- The JAX model is a separate port of the PyTorch model. Outputs agree within 2.2e-4 and the
  operation sequence is mirrored, but the graphs aren't bit-identical. The README's "PyTorch
  through XLA" item (running the PyTorch model itself through XLA) would remove that variable.

## Reproduce

```bash
uv run scripts/1_baseline/check_compilers.py                                   # numerical agreement
uv run scripts/1_baseline/bench.py --scope model --shapes 4x512                # default configurations
uv run scripts/1_baseline/bench.py --scope model --shapes 4x512 --contestants jax_jit --xla-autotune-level 0
uv run scripts/1_baseline/bench.py --scope model --shapes 4x512 --contestants torch_eager torch_compile \
    --torch-blas cublaslt --torch-tunableop 8
uv run scripts/1_baseline/bench.py --scope model --shapes 4x512 --contestants torch_compile_autotune
uv run scripts/2_fusion_analysis/dump_kernels.py --scope block --shape 4x512           # HLO, Inductor code, kernel map
uv run scripts/2_fusion_analysis/profile_kernels.py --scope block --shape 4x512        # per-kernel ncu profile
uv run scripts/2_fusion_analysis/timeline.py --scope model --shape 4x512               # busy / gaps / overhead
```
