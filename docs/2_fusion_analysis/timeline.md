# Fusion analysis, part 3: The timeline: is the GPU ever idle?

[Part 2](kernel_profile.md) measured each kernel in isolation. This page looks at whole
forward passes as they run: how much of the wall time the GPU is busy, how long it waits between
kernels, and how much time is spent outside the kernels altogether. Numbers are in the
report's [timeline](../report/gtx-1660-ti/gpt2.md#timeline) and
[JAX overhead](../report/gtx-1660-ti/gpt2.md#jax-overhead) sections.

## Method, and why not Nsight Systems

Under WSL2, Nsight Systems 2026.1.3 records the CUDA API calls but no GPU activity
(`nsys stats -r cuda_gpu_trace`: "does not contain GPU trace data"; `nsys status -e`:
"Timestamp counter supported: No"). `scripts/2_fusion_analysis/timeline.py` takes the same
CUPTI activity records through `torch.profiler` instead. CUPTI sees every kernel in the process,
XLA's included. A tiny marker kernel before each call splits the stream into calls. For 10 calls
after warm-up, each synchronized as in `bench.py`, it reports medians of:

- **busy:** sum of kernel durations
- **gaps:** idle GPU time between the first and last kernel of a call
- **outside:** wall time not covered by the kernel span: host dispatch before the first
  kernel, and synchronization after the last

`--trace DIR` also writes Perfetto traces (open at https://ui.perfetto.dev).

## What it shows

**Both compilers keep the GPU saturated.** Inside a call, gaps are a tiny fraction of the wall
time. At these sizes kernels run long enough that the host stays ahead of the GPU, so launch
overhead is hidden. Eager PyTorch is the exception on the full model: Python dispatches its
kernels one by one, and the gaps add up to milliseconds.

**XLA's launches are almost free.** The mean gap between XLA's kernels is under a microsecond,
against a few microseconds for Inductor. XLA records runs of kernels into CUDA graphs
("command buffers") and launches them in one go. Configuration `xla/no_cmdbuf`
(`--xla_gpu_enable_command_buffer=`) turns that off: the gaps between kernels grow several
times and the wall time rises a little. At these sizes, where kernels run long enough that the
host stays ahead of the GPU anyway, command buffers save only a small fraction of a call.

**XLA pays a fixed cost per call outside its kernels,** larger than Inductor's. It isn't
dispatch: `jax.jit` returns quickly, and the time is spent waiting in `block_until_ready` after
the last kernel has finished. `scripts/2_fusion_analysis/jax_overhead.py` isolates it:
`jax.jit(lambda x: x + 1)` runs one tiny kernel, yet a synchronized call costs several times
more once the output passes a few MB than for small outputs. With the default `bfc` allocator
(with or without preallocation) and with `cuda_async`, the step falls somewhere between about 2
and 6 MB. Its exact position varies between runs and settings, and above it all three cost the
same. The `platform` allocator (plain `cudaMalloc`/`cudaFree` per buffer) is slower at every
size. Freeing the previous output before the next call changes little. Calls issued
back to back with a single synchronization at the end show no step for `bfc`, so the extra
time goes into synchronizing on a large output, not into the work.
The cause is not identified yet. It may be specific to WSL2 and couldn't be checked on native
Linux here. It costs a noticeable share of a single-block call and very little of the full
model.

**On the full model with equal matmuls, Inductor's lead is GPU time, not overhead.** Compare
`Inductor TunableOp` with `XLA` in the [timeline](../report/gtx-1660-ti/gpt2.md#timeline): the
difference in busy time is far larger than the difference in gaps plus outside time. That
matches part 2: same matmul kernels, but Inductor's own fused kernels are faster and move
fewer bytes.

## Open question

- The step in JAX's per-call cost for outputs of a few MB and more: what is `block_until_ready` waiting for,
  and does it happen on native Linux? The pipeline's `jax_overhead` trial measures it on every
  machine it runs on.
