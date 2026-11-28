# Stage 6 findings: guided optimization

Can a simple cost model, calibrated on one profile, predict what each optimization of the own
compiler will gain before it runs? And how much credit does each one deserve when their gains
interact? The plan is in [plan.md](plan.md). All numbers here come from the generated
[report section](../report/gtx-1660-ti/gpt2.md#guided). Setup: GTX 1660 Ti, full GPT-2 small at 4 × 512, fp32.

## What was built

- **Flags.** Eight compiler flags (`fusion_lab/compiler/options.py`), all on by default. Two of them are new:
  - `epilogue`: the matmul bias, and a following tanh-GELU, go through `torch.addmm` and
    `aten._addmm_activation`. The GELU is recognized numerically: a cone of pointwise ops over the
    matmul output that equals `F.gelu(·, "tanh")` on a ramp.
  - `attention`: one fused causal attention kernel (`codegen.py`).
    - Flash-style: online softmax, 64 × 64 tiles in shared memory, 4 × 4 register tiles per thread,
      future key tiles skipped.
    - It reads q, k and v in place through strides fitted from the view chains. It writes
      `[B, T, H, D]` directly, so the head-merge copy is gone too.
  - All 2⁸ flag combinations match eager on the block at 1 × 128 and 4 × 512.
- **Toggles.** The ablation varies seven toggles:
  - TunableOp (a PyTorch setting, not a compiler flag);
  - five compiler flags: `horizontal`, `row_absorb`, `transposed_copy`, `epilogue`, `attention`;
  - `codegen`, which groups the three flags that only change code inside kernels (`view_index`,
    `register_carry`, `row_block`).
- **Cost model** (`fusion_lab/estimate.py`). Fixed and committed before the ablation ran
  (commit 88e6665).
  - It compiles any configuration's plan statically, then prices each step.
  - A step identical to one in the calibration profile keeps its measured time.
  - A new or changed kernel costs bytes / BW, with a 32 B-sector penalty for uncoalesced loads.
  - The attention kernel costs FLOPs / the measured attention throughput.
  - A new matmul costs the same-shape measured time, else FLOPs / the median rate.
  - Turning TunableOp on caps matmuls at the best rate seen.
  - Every launch costs the timeline's mean gap.
  - Two calibrations: all toggles off (to predict additions) and all on (to predict removals).
- **Ablation.** All 128 combinations, plus the `codegen` flags one at a time: 134 configurations.
  Three rounds in alternating processes and shuffled order; median spread between rounds 0.5 ms.

## Results

| | ms | kernels per call |
|---|--:|--:|
| all off (default cuBLAS) | 249.9 | 195 |
| Stage 4 compiler with TunableOp (`codegen`, `horizontal`, `row_absorb`, `transposed_copy`) | 132.0 | 146 |
| + attention | 120.2 | 110 |
| all on | **118.4** | 98 |
| XLA (jax.jit), for reference | 135.1 | 294 |

The regular pipeline trials of the new default (all flags) give 117.5 ms with TunableOp and
189.7 ms with default cuBLAS; logits within 8.9e-4 of Hugging Face (tolerance 1e-3). The
estimator's launch cost (1.94 µs) comes from the Stage 4 timeline, the one available when the
predictions were fixed.

- Fused attention gives 11.9 ms (9%).
  - The kernel takes 0.75 ms per layer. It runs at 2.4 TFLOP/s on the causal half: the
    q·kᵀ/att·v bmms run at 2.6 TFLOP/s, but the fused kernel skips the future tiles and never
    stores the 50 MB of scores.
- Epilogues add 1.8 ms on top.
- The own compiler is now 12% faster than XLA on this GPU. XLA stores the attention scores, as
  the unfused path does.

### Shapley credit (ms saved, averaged over every order)

| toggle | measured | predicted |
|---|--:|--:|
| tunableop | 92.4 | 62.2 |
| epilogue | 18.8 | 22.1 |
| attention | 15.3 | 17.8 |
| codegen | 3.9 | −0.3 |
| row_absorb | 0.9 | 1.1 |
| transposed_copy | 0.1 | 1.1 |
| horizontal | 0.1 | −0.7 |

- **The model ranks the top three correctly.** Its predicted greedy order reaches the end almost
  as fast as hindsight:
  - Both start tunableop → attention: 140.0 → 122.9 ms.
  - After three toggles: 121.0 ms predicted order vs 120.9 ms hindsight.
  - Mean over the curve: 138.9 vs 138.5 ms.
  - Random orders: median 178 ms. Alphabetical: 201 ms, because TunableOp comes last.
- **Practical conclusion:** for planning, a crude model is good enough when gains differ by
  orders of magnitude. Here, 92, 19 and 15 ms against four toggles near or below 1 ms.
- **Order matters only through interactions.** All orders end at 118.4 ms. The largest
  interaction dominates everything: TunableOp + epilogue overlap by 35.7 ms (see below).

## Where the model was wrong, and why

1. **Epilogue: right number, wrong reason.**
   - From all off, `epilogue` gains 35.8 ms; the model predicted 34.1 ms.
   - The real cause: `torch.addmm` sends the matmul to cuBLASLt. The default cuBLAS path picks a
     slow `magma_sgemmEx` kernel for the MLP projection: 6.6 ms per call, 1.5 TFLOP/s.
   - The model's same-shape lookup missed, because the operand layout changed with the epilogue.
     It fell back to the median matmul rate, which happened to erase that slow kernel.
   - The same 35.7 ms reappears as the TunableOp × epilogue interaction: once TunableOp picks
     cuBLASLt for every matmul, the epilogue's true value is only what it removes. Removing it
     from the full set costs 1.8 ms measured, 1.0 ms predicted.
   - As Stage 5 found, cuBLASLt applies the GELU epilogue in a separate kernel on this GPU, so the
     fused GELU saves less than the model's "epilogue is free" assumption.
   - Lesson: a model with library-algorithm choice baked into a measured table cannot tell a
     fusion from a library switch. The ablation's interaction term is what exposes it.
2. **TunableOp: underestimated (110 vs 80 ms added), invisible when removed.**
   - Adding it, the model caps each matmul at the best rate seen in the calibration (3.8 TFLOP/s).
     TunableOp reaches 5.0 TFLOP/s, a rate the default library never showed.
   - Removing it, the model has no information and predicts no change.
   - Algorithm selection needs measurement (as XLA and TunableOp both do), not a formula.
3. **Attention removal: underestimated (13.7 vs 5.0 ms).**
   - From the all-on calibration, the unfused path (bmms, softmax, copies) is unseen. It is priced
     at the best matmul rate (5.0 TFLOP/s; the bmms reach about 2.6) and at the all-on profile's
     bandwidth: 289 GB/s, the peak, calibrated on coalesced row kernels.
   - The model is optimistic about code it hasn't seen. From the all-off side it was close (15.1
     vs 16.9 ms), because there the bmms were measured.
4. **Kernel-internal flags are invisible.** `codegen` measured +5.6 ms from all off, almost all of
   it `row_block`: one thread per element made the softmax and LayerNorm row kernels slow.
   - The model predicted −3.0 ms. Changed kernels are priced at the average bandwidth, so a
     better kernel can look worse than its measured predecessor.
   - Bytes, FLOPs and launches say nothing about block size, index arithmetic or registers.
   - `view_index` measured −1.6 ms (slower) from all off, ±0.1 ms from all on.
   - `register_carry`: ±0.2 ms, no measurable effect on these kernels.
5. **Coalescing penalty overstated.** `transposed_copy` was predicted +0.5 ms from all off and
   measured −0.8 ms.
   - The 8× sector penalty for the strided k copy (XLA's coalescing analysis makes the same
     assumption) ignores L1/L2: neighbouring threads' sectors get reused.
   - With attention on, the flag has nothing to act on: no k copy is left.
6. **Small flags are below the noise.** `horizontal`, `row_absorb` and `transposed_copy` each save
   under 1 ms from 250 or 118 ms, about the round-to-round spread (0.5 ms). Their Shapley values
   carry no information beyond "small". Launch cost is about 2 µs × a few dozen launches.

## What to build next, by expected gain per unit of effort

- **Matmuls are now 88% of the time.**
  - All on: 102.5 ms of 116.8 ms busy are `volta_sgemm_128x128_tn` at about 5 TFLOP/s, against
    a peak of ~5.4.
  - Fusion has little left to win on this GPU; fp32 without tensor cores is matmul-bound.
- **Attention kernel tuning.** Possible gain: ≤ 4 ms. It runs at 2.4 TFLOP/s against 5 for the
  big GEMMs; 8 × 8 register tiles and double-buffered loads could gain about half of that.
- **Own GEMM with in-register epilogue.** Possible gain: ≤ 2 ms (the cuBLASLt epilogue kernels
  take 2.5 ms in total), but it would have to match cuBLAS's 5 TFLOP/s first.
- **On tensor-core GPUs the balance flips:** matmuls get ~10× faster and the memory-bound fusions
  decide again. That is Stage 7 (H100).

## Reproduce

```bash
uv run scripts/4_own_compiler/check_own_compiler.py --all-options --shape 1x128 4x512   # correctness, 2^8 combinations
uv run scripts/3_pipeline/collect.py --impl own --only steps_none steps_all estimate ablation
uv run scripts/3_pipeline/report.py --collect none
```
