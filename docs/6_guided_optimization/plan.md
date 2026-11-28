# Stage 6 plan: guided optimization

Status: done; results in [findings.md](findings.md). The design below is what was planned;
deviations: the three kernel-internal flags are grouped as one toggle (`codegen`), so the
ablation has 7 toggles (128 combinations), and the estimator prices the full model.

## Question

Can a simple cost model, fed by the profile of the current compiler, predict how much each
optimization will gain, before it is built? And how much credit does each optimization
deserve, given that the gains interact?

This is a small version of what XLA's GPU performance model and Inductor's heuristics do when
they decide what to fuse. The headline result is the prediction error and its causes. The
curves for different implementation orders are a supporting view.

## Why order matters at all

If every optimization ends up enabled, every order arrives at the same final time; only the
path differs. Order matters only because gains interact:

- **Overlap.** Fusing the bias into the matmul epilogue gains little in the own compiler,
  because the bias already rides along in the next kernel; in eager it would gain more.
- **Removal.** Attention fusion removes the softmax kernel, so earlier softmax tuning is lost.
- **Shrinking baseline.** Faster matmuls (TunableOp) leave a larger share of the time to the
  generated kernels, so each fusion is worth a larger fraction.

## Optimizations (toggles)

Each becomes a flag of `fusion_lab.compiler.compile()`. All are on by default.

| flag | what it does | status |
|---|---|---|
| `tunableop` | matmuls through cuBLASLt with TunableOp (a PyTorch setting) | exists |
| `horizontal` | q, k and v copies in one kernel | exists |
| `row_absorb` | residual add stored and normalized in the LayerNorm kernel | exists |
| `transposed_copy` | kᵀ copied in source order, handed to cuBLAS transposed | exists |
| `view_index` | per-dimension view indexing instead of unravelling with `/` and `%` | exists |
| `register_carry` | row-kernel values kept in registers across phases | exists |
| `row_block` | row-kernel block sized for about 4 elements per thread | exists |
| `epilogue` | bias (+GELU, +residual) applied in the matmul: through cuBLASLt (a separate kernel on this GPU, see Stage 5) or an own GEMM template | new |
| `attention` | q·kᵀ, causal softmax and att·v in one kernel, scores never stored | new |

Measuring all 2ⁿ combinations is affordable for about 5 or 6 flags: 32–64 runs of about a
minute each (full model, one shape). With more flags, group the small ones, or sample orders.

## Steps

1. **Flags.** Add the toggles to the compiler; check that every combination stays correct
   against eager.
2. **Estimator.** A mechanical cost model, `fusion_lab/estimate.py`, computes each flag's
   predicted gain from the ncu profile of the configuration *without* that flag:
   - memory-bound kernels: bytes removed / measured bandwidth (from the copy kernels);
   - compute-bound kernels: FLOPs / measured throughput of the matmuls of the same shape class;
   - plus a per-launch cost from the timeline.
   The rule is fixed in code before any measurement of a new flag. For flags that already
   exist we know the results, so estimates made by hand would be biased.
3. **Measure.** A new pipeline trial measures every combination of flags (benchmark plus ncu
   for the block): `results/<machine>/raw/own/ablation.json`.
4. **Report** (new section in the comparison report, all generated):
   - **Predicted vs measured gain** per flag, both as single additions and as removals from the
     full set, with the error.
   - **Cumulative-speedup curves** for several orders: greedy by predicted gain, greedy by
     measured gain (the best possible in hindsight), alphabetical and random orders as a band.
     The area under each curve shows how quickly a strategy reaches most of the gain.
   - **Shapley values:** each flag's contribution averaged over all orders; order-independent
     credit, which also shows the interactions.
   - **Pairwise interactions:** gain(A+B) − gain(A) − gain(B) for the largest pairs.
5. **Write-up:** where the estimator was wrong and why (cuBLASLt algorithm sets with epilogues,
   occupancy, cache effects), and what to build next by gain per unit of effort.

## Rough estimates already made (one block, 4×512, TunableOp, from ncu)

- `epilogue`: up to about 0.28 ms per block, about 2.5% of the full model, if the epilogue
  runs inside the GEMM. Stage 5 showed that cuBLASLt's bias, residual and GELU epilogues run as
  separate kernels in fp32 on this GPU, taking as long as the fusions they replace
  ([PyTorch through XLA](../5_pytorch_through_xla/findings.md)). Through cuBLASLt the expected
  gain is about zero; a real gain needs an own GEMM template that applies the epilogue in
  registers.
- `attention`: about 1.1–1.3 ms per block, about 10–12% of the full model (with the causal
  half skipped and 2.6–4 TFLOPS achieved in fp32).

These were made by hand; step 2 replaces them with the mechanical estimator.
