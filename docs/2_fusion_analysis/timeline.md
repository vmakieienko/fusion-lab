# Fusion analysis, part 3: The timeline: is the GPU ever idle?

[Part 2](kernel_profile.md) measured each kernel in isolation. This page looks at whole
forward passes as they run: how much of the wall time the GPU is busy, how long it waits between
kernels, and how much time is spent outside the kernels altogether.

## Method, and why not Nsight Systems

Under WSL2, Nsight Systems 2026.1.3 records the CUDA API calls but no GPU activity
(`nsys stats -r cuda_gpu_trace`: "does not contain GPU trace data"; `nsys status -e`:
"Timestamp counter supported: No"). `scripts/2_fusion_analysis/timeline.py` takes the same CUPTI activity
records through `torch.profiler` instead. CUPTI sees every kernel in the process, XLA's
included. A tiny marker kernel before each call splits the stream into calls. For 10 calls
after warm-up, each synchronized as in `bench.py`, it reports medians of:

- **busy:** sum of kernel durations
- **gaps:** idle GPU time between the first and last kernel of a call
- **outside:** wall time not covered by the kernel span: host dispatch before the first
  kernel, and synchronization after the last

Raw data: `results/timeline_*.json`. `--trace DIR` also writes Perfetto traces (open at
https://ui.perfetto.dev).

## Results, 4×512

| | kernels | wall | busy | gaps (mean per gap) | outside |
|---|--:|--:|--:|--:|--:|
| **block** | | | | | |
| eager | 19 | 13.39 ms | 12.73 | 0.53 (29.7 µs) | 0.17 |
| Inductor | 15 | 15.54 ms | 15.07 | 0.09 (6.2 µs) | 0.39 |
| Inductor, TunableOp | 15 | 8.37 ms | 7.91 | 0.11 (8.1 µs) | 0.36 |
| XLA | 24 | 9.41 ms | 8.14 | 0.01 (0.4 µs) | **1.26** |
| **full model** | | | | | |
| eager | 234 | 219.4 ms | 213.1 | **5.90** (25.3 µs) | 0.31 |
| Inductor | 170 | 243.8 ms | 242.7 | 0.33 (2.0 µs) | 0.93 |
| Inductor, TunableOp | 170 | **129.9 ms** | **128.7** | 0.37 (2.2 µs) | 0.94 |
| XLA | 294 | 136.1 ms | 134.6 | 0.11 (0.4 µs) | **1.59** |

("TunableOp" = `--torch-blas cublaslt --torch-tunableop 8`, the setup from part 2 that gives
PyTorch autotuned cuBLASLt matmuls.)

## What it shows

**Both compilers keep the GPU saturated.** Inside a call, gaps add up to at most 0.4 ms out of
130–245 ms. At these sizes kernels run long enough that the host stays ahead of the GPU, so
launch overhead is hidden. Eager PyTorch is the exception: 5.9 ms of gaps on the full model,
from Python dispatching 234 kernels one by one.

**XLA's launches are almost free.** 0.4 µs between kernels, compared to Inductor's 2–8 µs. XLA
records runs of kernels into CUDA graphs ("command buffers") and launches them in one go. With
`--xla-flags=--xla_gpu_enable_command_buffer=` the gaps on a block rise to 0.27 ms
(11.8 µs each), the time outside falls, and wall time is unchanged (9.32 ms,
`results/timeline_block_4x512_xla_no_cmdbuf.json`). At these sizes command buffers move the
overhead without removing it.

**XLA pays a fixed ~1.2–1.6 ms per call outside its kernels.** This is not dispatch: `jax.jit`
returns after 0.2–0.4 ms. The time is spent waiting in `block_until_ready` after the last kernel
has finished. A minimal experiment isolates it: `jax.jit(lambda x: x + 1)` runs a 50 µs
kernel, yet a call takes 0.2–0.3 ms for outputs up to 2 MB and 1.4–1.7 ms from about 4 MB up.
The step is the same with all three JAX allocators (`bfc`, `platform`, `cuda_async`), with
and without preallocation, and whether or not outputs are freed between calls. The cause is not
identified yet. It may be specific to WSL2 and couldn't be checked on native Linux here. It costs
13% of a block call but only about 1% of the full model.

**On the full model with equal matmuls, Inductor's lead is GPU time, not overhead.** Busy time is
128.7 ms against 134.6 ms (−6.0 ms); per-call overhead (gaps + outside) is 1.3 vs 1.7 ms. That
matches part 2: same matmul kernels, but Inductor's own fused kernels are faster and move
fewer bytes.

## Open question

- The ~1.1 ms step in JAX's per-call cost for outputs ≥ 4 MB: what is `block_until_ready`
  waiting for, and does it happen on native Linux?
