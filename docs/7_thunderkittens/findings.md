# Stage 7 findings: the first H100 run

**Run.** H100 80GB HBM3 (Google Cloud Spot, `a3-highgpu-1g`), bf16. Short profile: each
implementation in its best configuration, at 1 × 128 and 4 × 512. Every number below is in the
generated [report](../report/h100-80gb-hbm3-bf16/summary.md). Design: [design.md](design.md).

**Correctness.** Every implementation passes the bf16 accuracy bound on all three models. The
first ThunderKittens (TK) check found one bug: the causal mask was off by one, so the last
16-row block of each 128-key tile attended to future tokens. Fixed in b8761eb, then re-run and
passed.

## Headline

**On the H100, XLA wins the full model on every case but one** (BERT 4×512, Inductor).
Per transformer block the own compiler is competitive: it wins at 1 × 128 with TK on GPT-2 and
BERT, and ties XLA on SmolLM2. On the full model it is far behind: +28% to +115% against the best
other implementation. The ranking from the GTX 1660 Ti, where own + TunableOp was fastest
everywhere, doesn't carry over.

| model, full model, ms | Inductor | XLA | own | own + TK |
|---|--:|--:|--:|--:|
| GPT-2 1 × 128 | 1.90 | **0.73** | 1.42 | 1.47 |
| GPT-2 4 × 512 | 2.31 | **2.15** | 3.89 | 4.36 |
| SmolLM2 1 × 128 | 5.72 | **1.69** (torchax) | 4.73 | 3.56 |
| SmolLM2 4 × 512 | 6.37 | **3.51** (torchax) | 5.96 | 6.44 |
| BERT 1 × 128 | 2.10 | **0.81** (torchax) | 1.77 | 1.75 |
| BERT 4 × 512 | **2.41** | 2.51 (torchax) | 3.09 | 3.92 |

## Why: three different bottlenecks

**1. Launch overhead decides small shapes, and only XLA removes it.**

From the full-model timelines at 4 × 512:

| implementation | GPT-2 GPU idle between kernels | SmolLM2 GPU idle between kernels | mean gap per kernel |
|---|--:|--:|--:|
| Inductor | 1.58 ms | 5.87 ms | 9–12 µs |
| own | 0.18 ms | 0.55 ms | about 2 µs |
| XLA | 0.08 ms | 0.29 ms | below 1 µs |

- **Inductor's kernels are fast but the GPU waits between them.** On GPT-2 they keep it busy
  for 1.79 ms against XLA's 1.95, but Inductor launches each kernel from Python, so half its
  wall time is idle gaps. XLA replays its launches as command buffers (CUDA Graphs).
- **The default configurations don't use CUDA Graphs for Inductor.** Inductor's
  `mode="reduce-overhead"` would apply them; it's the obvious next configuration to add.
- **The H100 runs the model about 30× faster than the GTX 1660 Ti, so this cost grew.** Eager
  GPT-2 at 4 × 512 takes 6.2 ms on the H100 against 196 ms on the 1660 Ti, while the
  per-launch cost stays about the same. It's no longer noise.

**2. The own compiler's generated CUDA C is the bottleneck, not the matmuls.**

From the ncu profile of one block at 4 × 512 (GPT-2):

| | own (CUDA C) | XLA | Inductor |
|---|--:|--:|--:|
| matmul time | 0.078 ms (60% tensor-core) | 0.109 ms | 0.113 ms |
| everything else | 0.149 ms | 0.061 ms | 0.076 ms |
| DRAM traffic | 62 MB | 142 MB | 148 MB |

- **Its matmuls are the fastest of the three**, through cuBLAS with TunableOp.
- **It moves the least data**, less than half the DRAM traffic of the others.
- **Yet its other kernels take twice as long as XLA's.** The CUDA C attention kernel does scalar
  fp32 math without tensor cores, and the row kernels were written for a 288 GB/s consumer
  GPU, not for HBM3. Fewer bytes don't help when the kernels can't saturate 3 TB/s.
- **Over the full model, its kernels are busy 3.71 ms against XLA's 1.95 (GPT-2).** Its gaps
  are small (0.18 ms).

**3. TK makes attention fast and matmuls slow: a net loss at 4 × 512.**

| one block, 4 × 512 | own | own + TK |
|---|--:|--:|
| everything else (TK attention) | 0.149 ms | **0.050 ms** |
| matmul (TK GEMMs) | **0.078 ms** | 0.235 ms |
| tensor-core utilization | 60% | 22% |

- **The TK attention kernel is the best attention measured.** It's 3× faster than the CUDA C
  kernel and faster than PyTorch's `scaled_dot_product_attention` (FlashAttention-2) in the
  microbenchmark: 22 against 31 µs for GPT-2 4 × 512.
- **The TK GEMMs are slower than cuBLAS:** 0.65× its speed at the median, 0.3× at K = 3072 and
  for the large vocabulary projection.
  - The template is adapted from a TK example tuned for other shapes. The tiles are narrow
    (N = 64 to fill 132 SMs at M = 2048).
  - The grid isn't persistent and there's no split-K, so long-K matmuls (MLP down projection,
    K = 3072) leave the tensor cores idle.
- **Net:** TK wins every block at 1 × 128 (−24% to −33%), where attention and the epilogues
  dominate. At 4 × 512 it loses on GPT-2 and BERT (+15% and +11%) and wins on SmolLM2 (−11%).
  SmolLM2's attention is a larger share of its time.

## What this says about fusion on tensor-core GPUs

- **Fusion alone doesn't win.** The own compiler fuses the most (8 kernels per GPT-2 block
  against 13 for XLA and 15 for Inductor) and moves the least data. It still loses to XLA,
  because each fused kernel has to be as good as a tuned library kernel. On the GTX 1660 Ti,
  generic CUDA C was good enough; on the H100 it isn't.
- **Matmul selection still matters, but in reverse.** On the GTX 1660 Ti, the lesson was
  "autotuned cuBLAS beats heuristics". Here, cuBLAS beats a hand-adapted TK GEMM by 1.5–3×.
  Writing a competitive Hopper GEMM is real work: tile shapes, persistence, split-K.
- **The best combination is cuBLAS matmuls plus TK attention.** That isn't measured yet; from
  the ncu numbers, it would take about 0.13 ms per GPT-2 block at 4 × 512, faster than XLA's
  0.17 ms. It's a one-flag change in `runtime.py`: use TK only for attention.
- **Launch overhead becomes first-order.** XLA's command buffers, worth little on the GTX
  1660 Ti, are a large part of its win here.

## Follow-up run: the two cheapest next steps, measured

A second H100 run (same VM type and zone, about 20 min) added two configurations to the short
profile. All numbers are in the [report](../report/h100-80gb-hbm3-bf16/summary.md); both pass the
bf16 accuracy bound on all three models.

**Inductor with CUDA Graphs (`mode="reduce-overhead"`) wins half the cases.** One graph replay
per call removes Inductor's launch gaps: GPT-2 at 4 × 512 drops from 1.58 to 0.23 ms of idle GPU
time, SmolLM2 from 5.87 to 0.48 ms. Inductor + CUDA Graphs is now the fastest full model at
4 × 512 on GPT-2 (2.03 ms against XLA's 2.15) and BERT (1.83 against 2.51), and at 1 × 128 on
BERT. XLA keeps GPT-2 and SmolLM2 at 1 × 128 and SmolLM2 at 4 × 512.

| full model, ms | Inductor | Inductor + CUDA Graphs | XLA | own + TK attention |
|---|--:|--:|--:|--:|
| GPT-2 1 × 128 | 1.90 | 0.82 | **0.73** | 1.39 |
| GPT-2 4 × 512 | 2.31 | **2.03** | 2.15 | 2.92 |
| SmolLM2 1 × 128 | 5.72 | 1.89 | **1.69** | 4.85 |
| SmolLM2 4 × 512 | 6.37 | 3.76 | **3.51** | 5.13 |
| BERT 1 × 128 | 2.10 | **0.78** | 0.81 | 1.81 |
| BERT 4 × 512 | 2.41 | **1.83** | 2.51 | 2.13 |

On the GTX 1660 Ti the same configuration changes almost nothing (within 1%, except SmolLM2 at
1 × 128: 21.8 to 14.3 ms): kernels are slow enough there to hide the launches.

**own with TK attention and cuBLAS matmuls has the fastest kernels of any implementation,** as
predicted above. Per GPT-2 block at 4 × 512 (ncu), its kernels take 0.132 ms against XLA's 0.170:
cuBLAS matmuls (0.081 ms, 58% tensor-core) plus TK attention (0.051 ms everything else). It's
the fastest kernel time on all three models (SmolLM2 0.131 against XLA's 0.136, BERT 0.158
against Inductor's 0.162), and the fastest single block at 4 × 512 for GPT-2 (−17% against the
best other) and BERT (−8%). On the full model it beats the own compiler's other variants by 14
to 31% at 4 × 512.

**But the own compiler is now launch-bound.** Its kernels got fast enough that the host can't
keep up: each step still goes through Python and a PyTorch matmul call, so the GPU waits.

| full model, 4 × 512 | busy ms (own → own + TK attention) | gaps ms (own → own + TK attention) |
|---|--:|--:|
| GPT-2 | 3.71 → 2.57 | 0.18 → 0.50 |
| SmolLM2 | 5.42 → 2.62 | 0.55 → 3.22 |
| BERT | 2.84 → 1.79 | 0.27 → 0.78 |

SmolLM2's 392 steps leave the GPU idle more than half the time. Its busy time alone (2.62 ms)
is below every other implementation's full-model time (best: XLA, 3.51 ms), and so is BERT's
(1.79 against 1.83); GPT-2's (2.57) is not, against Inductor + CUDA Graphs' 2.03. Removing the
gaps is what a CUDA Graph for the step list would do, the same fix that put Inductor ahead.

## Next steps, by expected gain

1. **own: launch the step list through a CUDA Graph.** Now the largest gap: 0.5–3.2 ms of idle
   GPU per call with TK attention. Expected to make own + TK attention the fastest full model at
   4 × 512 on SmolLM2 and BERT; GPT-2 also needs faster row kernels (next).
2. **Tensor-core row kernels**, or vectorized and tuned ones, for the norm and pointwise
   kernels on HBM3.
3. **TK GEMM tuning:** wider tiles, a persistent grid, split-K for K = 3072. Or drop the TK GEMM
   in favor of cuBLAS with epilogues (TK attention with cuBLAS matmuls already does this).

Done: TK attention with cuBLAS matmuls (backend `tk_attn`) and Inductor with CUDA Graphs, both
measured above.

## Cost of the runs

Follow-up run: about 20 min of Spot time in europe-west1-c (about $2), 24 new trials.

First run:

- **Time:** about 35 min of H100 Spot time in europe-west1-c (about $4 at $6.17/h list).
  - Creation and setup: about 10 min.
  - The trials: 65 in about 20 min, 12:50–13:11 UTC from `trials.json`. That covers the short
    profile for three models and six implementations, plus the TK re-run after the fix.
  - Debugging in between: a few minutes.
- **Before that:** Flex-start found no capacity in europe-west1 in two 30-min attempts, and
  europe-west1-b had no Spot capacity either.
