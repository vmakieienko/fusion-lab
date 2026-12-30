# Conclusions: three models, four compilers, one small GPU

What the measurements across GPT-2 small, SmolLM2-135M and BERT-base say about kernel fusion and
the compilers that do it. Every number below comes from the generated reports:
[summary of all models](report/gtx-1660-ti/summary.md) and the per-model reports
([gpt2](report/gtx-1660-ti/gpt2.md), [smollm2](report/gtx-1660-ti/smollm2.md),
[bert](report/gtx-1660-ti/bert.md)). Setup: GTX 1660 Ti (Turing, no tensor cores), fp32, TF32
off, full model at batch 4 × sequence 512 unless stated.

## Toolchain: CUDA 13 on Turing

The analysis below was measured with PyTorch 2.14 / CUDA 12.6 (cuBLAS 12.6) and JAX 0.12.1 (the
generated reports at commit c8d1a51 hold those numbers). Since 2026-12-30 the project uses the newest
stable stack: PyTorch 2.16 / CUDA 13.5, cuBLAS 13.10, JAX 0.12.2 with CUDA 13. The
[current reports](report/gtx-1660-ti/summary.md) come from it, and on this GPU one thing changed:

- **cuBLAS 13 lost the fast fp32 GEMM on Turing.** For GPT-2's QKV matmul (2048 × 768 → 2304),
  TunableOp picked a 1.45 ms cuBLASLt algorithm with cuBLAS 12.6; cuBLAS 13.10 offers only slower
  ones, best 2.54 ms, even with 1000 candidates requested. The default heuristic is the same 2.75 ms
  in both. XLA's GEMM autotuner loses the same way.
- **Effect:** every autotuned variant slowed down ~1.5×, while eager and plain Inductor did not
  (plain Inductor got faster, 242 → 203 ms on GPT-2). Full model, median ms, CUDA 13.5:

| | eager + TunableOp | Inductor | XLA | Inductor + TunableOp | own + TunableOp | own vs best other |
|---|--:|--:|--:|--:|--:|--:|
| GPT-2 | 217.1 | 203.0 | 206.0 | 200.9 | **188.8** | −6.0% |
| SmolLM2 | 283.4 | 239.5 | 249.8 | 236.3 | **214.8** | −9.1% |
| BERT | 188.0 | 180.9 | 190.9 | 179.5 | **173.7** | −3.2% |

- **What still holds:** the own compiler is the fastest on all three models, and Inductor with
  TunableOp beats XLA. **What no longer holds on this stack:** "out of the box, XLA wins" (plain
  Inductor is now slightly faster) and "TunableOp is the largest single optimization" (it gains
  0–1%). Both conclusions below describe CUDA 12. The H100 (bf16, Hopper) should not be affected; H100
  session 2 re-measures it on CUDA 13.5.

## The models

They are close in size (110–135M parameters) but differ in exactly the places a fusing compiler
has to handle:

| | GPT-2 small | SmolLM2-135M | BERT-base |
|---|---|---|---|
| shape | 12 layers × 768 | 30 layers × 576 | 12 layers × 768 |
| attention | causal | causal, rotary, 9 query / 3 key-value heads | bidirectional |
| norm | LayerNorm, pre | RMSNorm, pre | LayerNorm, post |
| MLP | GELU-tanh, biases | SwiGLU, no biases | GELU-erf, biases |

GPT-2 has a hand-written JAX port. For the other two, XLA runs the unchanged PyTorch model through
torchax; Stage 5 found the two XLA paths within 2.5% of each other on GPT-2.

## Headline

Full model, median ms (lower is better):

| | eager + TunableOp | Inductor | XLA | Inductor + TunableOp | own + TunableOp | own vs best other |
|---|--:|--:|--:|--:|--:|--:|
| GPT-2 | 146.1 | 242.4 | 135.1 | 130.4 | **117.5** | −9.9% |
| SmolLM2 | 229.3 | 235.4 | 192.2 | 183.2 | **161.2** | −12.0% |
| BERT | 125.6 | 198.9 | 127.3 | 117.5 | **111.8** | −4.9% |

The ranking is the same on all three models:

- **Out of the box, XLA wins:** it is 1.2–1.8× faster than Inductor.
- **With equal matmuls, Inductor wins:** with TunableOp it is 4–8% faster than XLA.
- **The own compiler wins with TunableOp:** it is 5–12% faster than both.

All implementations stay within 9e-4 of Hugging Face's logits, and agree with it on every argmax.

## 1. On this GPU, matmul selection decides more than fusion

- **Matmuls take most of the time.** After fusion, matmul libraries take 77–88% of a block's
  kernel time in every compiler and model ([per-kernel profile](report/gtx-1660-ti/summary.md)).
  Whoever picks the faster GEMM algorithm wins the headline.
- **The out-of-the-box gap is library choice, not fusion.**
  - XLA times cuBLASLt algorithms at compile time.
  - Inductor uses cuBLAS heuristics, which sometimes pick a slow `magma_sgemmEx` or a
    `64x64` tile for the MLP matmuls.
  - With XLA's autotuning off, it falls to 248, 248 and 229 ms, about where Inductor starts.
- **Inductor's own GEMM autotuning doesn't close the gap** (forced, since it is skipped on GPUs
  with fewer than 68 SMs). Its fp32 Triton templates lose to cuBLAS on this GPU:
  217 / 276 / 200 ms, after 3–4 minutes of compiling. On SmolLM2 it is slower than not tuning
  at all.
- **TunableOp is the largest single optimization.** It times 8 cuBLASLt candidates per shape. In
  the own compiler's ablation it earns 55–70% of the total gain on every model (Shapley value; see
  section 5).

The practical consequence: compare fusion only after equalizing the matmuls. The TunableOp
columns do that.

## 2. With equal matmuls, the better fusion is visible and consistent

Per block, generated (non-matmul) kernels:

| | generated kernels | DRAM traffic | DRAM saved vs XLA (Inductor / own) |
|---|--:|--:|--:|
| GPT-2: Inductor / XLA / own | 9 / 16 / 4 | 263 / 361 / 79 MB | 27% / 78% |
| SmolLM2: Inductor / XLA / own | 9 / 18 / 7 | 189 / 281 / 120 MB | 33% / 57% |
| BERT: Inductor / XLA / own | 8 / 18 / 4 | 235 / 371 / 132 MB | 37% / 64% |

- **Inductor beats XLA on every model.** It fuses each LayerNorm or RMSNorm, and the softmax,
  into one pass. XLA splits these reductions into several kernels, and its kernels write more
  intermediates to memory.
- **XLA has the smallest gaps between kernels** (0.4 µs, versus about 2 µs for the others),
  thanks to its command buffers (CUDA graphs). At 4 × 512 the GPU is busy, so this saves under
  1 ms per call.
- **The own compiler moves the least data.** It folds the residual add into the next norm's row
  kernel. Its fused attention never writes the scores to memory.

## 3. What each model rewards

Each optimization's measured share of the total gain, from the own compiler's 134-configuration
ablation per model ([chart](report/gtx-1660-ti/img/summary_shapley.png)):

| | attention fusion | matmul epilogue | everything else (codegen, row_absorb, …) |
|---|--:|--:|--:|
| GPT-2 | 12% | 14% | 4% |
| SmolLM2 | 32% | 0% | 13% |
| BERT | 8% | 21% | 5% |

- **SmolLM2 gains the most from attention fusion, and the least from epilogues.**
  - It is narrow (576 wide) and deep (30 layers). Its matmuls are small and run below the GPU's
    peak: 3.8 TFLOP/s median, against 5.0 for GPT-2 and BERT. That leaves more of the time in
    attention.
  - Grouped-query attention adds an expand-and-copy of k and v before each unfused bmm. The fused
    kernel instead reads the shared key/value head in place.
  - It has no biases, and SwiGLU's gate is not a cuBLASLt epilogue. So the epilogue flag finds
    nothing to fuse.
  - It is also the model where the own compiler's lead is largest (−12%).
- **BERT gains the least from attention fusion.**
  - Its attention is bidirectional, so the fused kernel can't skip future tiles: it does twice
    the work of the causal GPT-2 kernel at the same size (1.24 ms vs 0.75 ms per layer).
  - It still beats the unfused Inductor path, bmm + softmax + bmm: 1.24 vs 1.64 ms per layer.
  - Its epilogue share is the largest, as on GPT-2, but for the same reason: as the GPT-2 analysis
    found, `addmm` routes default-library matmuls to cuBLASLt. That is a library switch, not a
    fusion (section 5).
- **Fusion pays where matmuls are inefficient.** The narrower and more fragmented a model's
  matmuls, the larger the non-matmul share, and the more any fusion wins. The same logic predicts
  that tensor-core GPUs, with 10× faster matmuls, will make fusion decisive again (Stage 7).

## 4. Where XLA still wins: small shapes

At batch 1 × 128, SmolLM2 is the exception: XLA takes 16.5 ms, the own compiler 20.8 ms and
Inductor 21.8 ms.

- It launches the most steps per call: 392 own, 512 Inductor, 725 XLA.
- At this size the GPU work per step is tiny. A Python-driven launch loop costs more than XLA's
  replay of one command buffer.
- This is inferred, not measured: the timeline trial runs at 4 × 512 only. At 1 × 128, the own
  compiler's 20.8 ms over 392 steps is about 53 µs per step.

The fix is known: capture the own executable in a CUDA graph.

## 5. Can a cost model guide the optimization order? Mostly yes

Stage 6's cost model is calibrated on one profile and fixed before measuring. It extends to the
new models without change.

- **It ranks the large optimizations correctly on all three models.** Its greedy order starts
  TunableOp → attention every time. Its mean time along the cumulative curve is within 0.4–0.8 ms
  of the hindsight-optimal order, against 26–40 ms for a random order.
- **Its absolute numbers for library choice are unreliable, in both directions.** The TunableOp
  Shapley value was predicted at 62 / 71 / 36 ms and measured at 92 / 52 / 72 ms. Algorithm
  selection needs measurement, as XLA's autotuner and TunableOp both do.
- **It confuses a library switch with a fusion.** On GPT-2 and BERT the epilogue's gain from all
  off is mostly cuBLASLt replacing a slow default-cuBLAS kernel, a gain TunableOp also delivers.
  The model can't tell the two apart; only the ablation's TunableOp × epilogue interaction exposes
  it.
- **Kernel-internal changes are invisible to it.** These are block size, index arithmetic and
  register use: `codegen` measured 3.8–6.6 ms, predicted −0.5 to 2.8.

For planning, a crude bytes / FLOPs / launches model is enough when gains differ by orders of
magnitude. Deciding among small gains, or among library choices, requires measuring.

## 6. Compile time

Cold compile of the full model:

| | Inductor | XLA | own |
|---|--:|--:|--:|
| GPT-2 | 10.8 s | 1.8 s | 3.6 s |
| SmolLM2 | 24.2 s | 3.1 s | 10.4 s |
| BERT | 11.0 s | 2.1 s | 3.4 s |

- XLA compiles fastest everywhere.
- Inductor and the own compiler scale with layer count: SmolLM2 has 30 layers.
- The own compiler's compile time is mostly `torch.export` capture (about 9 s of SmolLM2's 10.4 s).
  NVRTC takes 0.5 s, because the 30 layers share 6 unique kernels.

## Summary

1. On a GPU without tensor cores, **picking the matmul algorithm by measuring** is worth more than
   any fusion: 55–70% of the achievable gain. It is also why XLA wins out of the box.
2. **Once matmuls are equal, fusion quality ranks the compilers consistently**, across three
   architectures: own > Inductor > XLA. The ranking follows fewer kernels, single-pass
   reductions, and fewer intermediates written to memory.
3. **Fused attention is the most valuable fusion.** Its value depends on the architecture: largest
   for narrow, grouped-query models (SmolLM2), smallest for bidirectional ones (BERT).
4. **A simple cost model orders the big optimizations correctly.** It can't price library
   algorithm choice or kernel-internal code. These two blind spots are why XLA and TunableOp
   autotune, and why the ablation measures.
5. **Next: tensor cores (Stage 7).** With matmuls 10× faster, the non-matmul share, and with it
   every fusion decision, should grow on all three models.
