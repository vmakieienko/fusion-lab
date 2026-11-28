# Fusion analysis findings: XLA vs TorchInductor on GPT-2 small

GPT-2 small (124M), fp32, inference, fixed shapes, on a GeForce GTX 1660 Ti (Turing, sm_75,
24 SMs, 6 GB, no tensor cores) under WSL2. Unless noted, results are for batch 4 × sequence
512, the shape with the largest gap.

**Numbers live in the generated [comparison report](../report/gtx-1660-ti/gpt2.md)**, built by the
[pipeline](../3_pipeline/pipeline.md). This page and the three below explain those numbers and
link to the report's tables instead of repeating them, so re-running the pipeline can't leave
them out of date:
[kernel map](kernel_map.md) · [kernel profile and experiments](kernel_profile.md) ·
[timeline](timeline.md).

## Summary

1. **Out of the box, XLA is much faster than Inductor** on the full model, while launching more
   kernels ([key numbers](../report/gtx-1660-ti/gpt2.md#key-numbers),
   [baseline](../report/gtx-1660-ti/gpt2.md#baseline)).
2. **The gap isn't fusion, it's matmul selection.** Matmuls take most of the time
   ([kernel profile](../report/gtx-1660-ti/gpt2.md#kernel-profile)). XLA autotunes its cuBLASLt
   algorithms at compile time; Inductor calls cuBLAS with heuristic algorithm choice and, on a
   GPU below 68 SMs, doesn't autotune at all. With autotuning off, XLA is as slow as Inductor
   ([all configurations](../report/gtx-1660-ti/gpt2.md#configs-model)).
3. **Forcing Inductor's own autotuning helps little**, at a much longer compile: its
   candidates, Triton fp32 templates and the cuBLAS call, don't include the algorithm XLA finds.
4. **With equal matmuls, Inductor wins.** Giving PyTorch autotuned cuBLASLt (TunableOp) puts
   Inductor ahead of XLA. The difference is then fusion: Inductor's generated kernels are faster
   and move less memory ([key numbers](../report/gtx-1660-ti/gpt2.md#key-numbers)).
5. **Both keep the GPU saturated.** XLA's command buffers make launches nearly free, but each JAX
   call pays a fixed overhead after its kernels in this setup
   ([timeline](../report/gtx-1660-ti/gpt2.md#timeline),
   [JAX overhead](../report/gtx-1660-ti/gpt2.md#jax-overhead)). It matters for a single block, hardly
   for the full model.

## One block, kernel by kernel

What each compiler launches for one transformer block at 4×512. Orange is matmul-library calls; blue is
kernels the compiler generates. Dashed are extra launches by cuBLASLt itself (seen in profiles,
not in the HLO). The full lists are in the report's
[kernel map](../report/gtx-1660-ti/gpt2.md#kernel-map).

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

The diagram shows the compilers' structure, which stays the same between runs on these
versions (JAX 0.12.1, PyTorch 2.14.1). The kernel counts come from the generated code and match
the report's kernel map.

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

The per-block cost of each strategy is in the report's
[kernel profile](../report/gtx-1660-ti/gpt2.md#kernel-profile): matmul-library time versus generated
kernels, with their DRAM traffic. The single matmul that matters most is the MLP output
projection, 2048×3072 → 768, whose two inputs total 35 MB. Under cuBLAS's heuristic, Inductor
gets a 64×64-tile kernel that rereads its inputs many times over. XLA's autotuned 128×128-tile
kernel reads them about twice
([matmuls one by one](../report/gtx-1660-ti/gpt2.md#matmuls)). On a GPU without tensor cores, fp32
matmuls of this size are limited by memory traffic, so tile size decides.

## What this says about the compilers

- **Fusion quality and matmul selection are separate axes, and on this hardware the second one
  dominates.** A benchmark that reports only end-to-end latency would credit XLA's fusion
  for a win that comes from its GEMM autotuner.
- **Inductor's fusion is better for this model.** One-pass LayerNorm and online softmax beat
  XLA's split reductions, and fusing biases and residuals into the next kernel costs nothing
  extra. XLA's epilogue approach is cheap, two short extra launches per block, but its split
  reductions cost extra DRAM traffic.
- **Inductor's defaults are tuned for big GPUs.** Matmul autotuning is disabled below 68 SMs, and
  even when forced it searches implementations (Triton vs cuBLAS), not cuBLASLt's algorithm list.
  PyTorch has that search (TunableOp), but it is opt-in and separate from `torch.compile`.
- **XLA's launch path is tighter** (command buffers, sub-microsecond gaps between kernels), but
  in this setup each JAX call pays a fixed cost after the kernels finish. It only matters for
  small workloads.

## Caveats

- One small, old GPU: Turing, 24 SMs, fp32 only. On an A100/H100 with TF32/bf16 tensor cores
  Inductor autotunes its Triton matmuls by default, and the matmul picture may reverse. The
  fusion comparison is more likely to carry over. The pipeline writes each machine's results
  to its own folder, so a run on another GPU adds a report for that GPU.
- WSL2: Nsight Systems has no GPU trace here, and the JAX per-call overhead may be specific to it.
- Inference only, fixed shapes, no CUDA graphs on the PyTorch side (`max-autotune-no-cudagraphs`
  was used for the autotune variant so launch behaviour stays comparable).
- The JAX model is a separate port of the PyTorch model. Outputs agree with Hugging Face within
  tolerance ([accuracy](../report/gtx-1660-ti/gpt2.md#accuracy)) and the operation sequence is
  mirrored, but the graphs aren't bit-identical. The README's "PyTorch through XLA" item (running
  the PyTorch model itself through XLA) would remove that variable.

## Reproduce

See the [pipeline](../3_pipeline/pipeline.md): `collect.py` for each implementation, then
`report.py`.
