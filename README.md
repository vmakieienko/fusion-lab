# fusion-lab

How do ML compilers decide what to fuse — and what does it cost when they get it wrong?

`fusion-lab` takes one well-known model, **GPT-2 small (124M)**, compiles the same forward pass with
**XLA** (via JAX) and **TorchInductor** (via `torch.compile`), and compares the kernels they produce:
which operations end up fused together, how many kernels are launched, how much intermediate data
goes through global memory, and how fast the result runs. In the last stage, a small hand-written
fusing compiler joins the comparison as a third contestant.

## Why

Kernel fusion is one of the main levers an ML compiler has on GPU: most transformer operations are
memory-bound, so keeping intermediates in registers or shared memory instead of writing them back to
global memory often matters more than raw FLOPs. Comparing two production compilers on identical
inputs makes their design decisions visible, and building a minimal compiler makes the trade-offs
concrete.

## Roadmap

### Stage 1 — Baseline: same model, two compilers

- [x] GPT-2 small forward pass in PyTorch (nanoGPT-style, inference only), weights loaded from Hugging Face
- [x] Port of the same model to pure JAX (no Flax), weights converted from the PyTorch `state_dict`
- [x] Numerical check: PyTorch eager, `torch.compile` and `jax.jit` outputs agree within tolerance
- [x] Benchmark harness measuring, for each compiler:
  - compile time (first call) and steady-state latency
  - number of GPU kernels launched per forward pass
  - end-to-end throughput for a fixed set of input shapes
- [x] Start with a single transformer block, then the full 12-layer model

### Stage 2 — Analysis: what got fused and why

- [x] Dump XLA's optimized HLO (`XLA_FLAGS=--xla_dump_to=...`) and Inductor's generated Triton code (`TORCH_LOGS=output_code`)
- [x] Map each compiler's kernels back to model operations (attention, MLP, LayerNorm, residuals, GELU): [docs/stage2_kernel_map.md](docs/stage2_kernel_map.md)
- [x] Estimate global-memory traffic per kernel and per block; identify fusion opportunities each compiler takes or misses: [docs/stage2_profile.md](docs/stage2_profile.md)
- [x] Force Inductor's matmul autotuning on this small GPU and add it as a contestant (`torch_compile_autotune`)
- [x] Give both compilers the same autotuned cuBLAS/cuBLASLt matmuls, so the remaining difference is fusion (PyTorch TunableOp)
- [x] Profile with Nsight Systems / Nsight Compute: per-kernel in [docs/stage2_profile.md](docs/stage2_profile.md), timeline in [docs/stage2_timeline.md](docs/stage2_timeline.md) (via CUPTI; Nsight Systems records no GPU activity under WSL2)
- [x] Write up findings, with per-block tables and diagrams: [docs/stage2_findings.md](docs/stage2_findings.md)

### Stage 3 — Own compiler: a tiny fusing compiler

- [ ] Capture the PyTorch graph with `torch.fx` / `torch.export`
- [ ] Lower it into a small custom IR
- [ ] Passes: elementwise fusion, constant folding, reshape/transpose simplification
- [ ] CUDA C code generation, compiled at runtime and called from PyTorch
- [ ] Add it to the benchmark harness as a third contestant and compare against XLA and Inductor

### To consider — a fourth contestant: the PyTorch model itself through XLA

The JAX port is a separate implementation of the model, so a difference between XLA and Inductor
could in principle come from the port rather than from the compilers. Running the *unchanged*
PyTorch model through XLA on GPU would rule that out. There is no maintained PyTorch-to-XLA:GPU
path anymore: PyTorch/XLA (`torch_xla`) dropped CUDA starting with release 2.8 and has been replaced
by TorchTPU, which targets TPUs only. Two remaining options:

- **`torch.export` → StableHLO → XLA**: export the graph, convert it to StableHLO (XLA's input
  format) and compile it through JAX/PJRT on the GPU. Manual, but every step is inspectable.
- **torchax**: runs PyTorch code on top of JAX, and therefore through XLA. Least effort; experimental.

If the resulting HLO matches the JAX port, it confirms the comparison is fair; if it differs, the
difference is a finding for Stage 2.

## First results (Stage 1)

> Stage 2 explains these numbers: see [docs/stage2_findings.md](docs/stage2_findings.md).

GTX 1660 Ti, fp32, `attn_impl="manual"`, cold compiles (Inductor caches disabled), median of
100 calls after 25 warm-up calls. Raw data in `results/bench.json`; regenerate with
`uv run scripts/bench.py`.

| scope | B×T | contestant | compile s | median ms | tokens/s | kernels |
|---|---|---|--:|--:|--:|--:|
| block | 1×128 | torch_eager | 0.14 | 1.27 | 101185 | 16 |
| block | 1×128 | torch_compile | 5.64 | 1.10 | 116109 | 12 |
| block | 1×128 | jax_jit | 0.37 | 1.55 | 82604 | 21 |
| block | 8×128 | torch_eager | 0.01 | 5.92 | 173093 | 19 |
| block | 8×128 | torch_compile | 2.94 | 6.01 | 170501 | 15 |
| block | 8×128 | jax_jit | 0.42 | 4.86 | 210739 | 24 |
| block | 1×512 | torch_eager | 0.00 | 3.24 | 158150 | 16 |
| block | 1×512 | torch_compile | 1.53 | 3.00 | 170498 | 12 |
| block | 1×512 | jax_jit | 0.34 | 2.66 | 192267 | 21 |
| block | 4×512 | torch_eager | 0.01 | 13.72 | 149234 | 19 |
| block | 4×512 | torch_compile | 2.41 | 15.87 | 129026 | 14 |
| block | 4×512 | jax_jit | 0.52 | 9.70 | 211045 | 24 |
| model | 1×128 | torch_eager | 0.02 | 15.54 | 8234 | 197 |
| model | 1×128 | torch_compile | 7.55 | 11.73 | 10909 | 133 |
| model | 1×128 | jax_jit | 0.71 | 10.26 | 12475 | 255 |
| model | 8×128 | torch_eager | 0.09 | 87.08 | 11760 | 232 |
| model | 8×128 | torch_compile | 9.74 | 86.51 | 11836 | 166 |
| model | 8×128 | jax_jit | 1.14 | 62.12 | 16483 | 291 |
| model | 1×512 | torch_eager | 0.05 | 51.46 | 9950 | 193 |
| model | 1×512 | torch_compile | 7.44 | 48.09 | 10647 | 128 |
| model | 1×512 | jax_jit | 0.97 | 35.54 | 14405 | 250 |
| model | 4×512 | torch_eager | 0.22 | 222.99 | 9184 | 226 |
| model | 4×512 | torch_compile | 10.22 | 244.33 | 8382 | 158 |
| model | 4×512 | jax_jit | 1.72 | 137.40 | 14906 | 281 |

What stands out so far, to be explained in Stage 2:

- **Explained in [docs/stage2_profile.md](docs/stage2_profile.md):** XLA's lead comes from compile-time
  matmul autotuning, not fusion. With autotuning off it is as slow as Inductor. Give PyTorch
  autotuned cuBLASLt matmuls too (TunableOp) and Inductor wins: 131.7 vs 136.1 ms for the full
  model at 4×512, since its fused kernels are 25% faster and move 26% fewer bytes.
- **XLA is fastest at every shape but the smallest**, by up to ~1.6× on the full model, even though it
  launches the **most** kernels (e.g. 281 vs 158 for Inductor at 4×512). Fewer kernels is not the
  whole story; what each kernel reads and writes matters more.
- **Inductor is slower than eager at 4×512** (244 vs 223 ms, reproducible). Its fused kernels or its
  choice of matmul kernels lose at this shape.
- XLA splits LayerNorm and softmax into several `input_reduce_fusion` kernels and adds cuBLASLt
  epilogue kernels, which explains much of its higher kernel count.
- Inductor's cold compile is 5–10 s for the full model, XLA's about 1–2 s.
- Kernel counts are stable within a process but can differ by a few kernels between processes,
  most likely because cuBLAS picks a different matmul algorithm.

## Methodology

To keep the comparison fair:

- **Same model, same weights, same inputs** across all compilers.
- **fp32** throughout: the target GPU has no tensor cores, and fp32 keeps numerical comparison simple.
- **Fixed input shapes**, so no compiler pays for dynamic-shape handling or recompilation.
- **Warm-up before timing**; compile time is reported separately from run time.
- **Explicit synchronization** around timed regions (`torch.cuda.synchronize()`, `jax.block_until_ready()`).

## Requirements

- Linux or **WSL2** on Windows. JAX GPU wheels and Triton (used by Inductor) are Linux-only.
- NVIDIA GPU with a recent driver. Development hardware: GeForce GTX 1660 (Turing, sm_75, 6 GB).
- A C compiler and Python development headers (`build-essential`, `python3-dev`): Triton compiles a small C launcher on first use.
- [uv](https://docs.astral.sh/uv/); it installs Python 3.12+, PyTorch with CUDA and, later, JAX with CUDA.
- Nsight Systems / Nsight Compute for profiling.

## Quick start

Dependencies are managed with [uv](https://docs.astral.sh/uv/). On Linux/WSL2, PyTorch is
pulled from the CUDA 12.6 wheel index (configured in `pyproject.toml`).

```bash
uv sync   # creates .venv and installs everything from uv.lock

# PyTorch GPT-2 vs Hugging Face reference: logits must match, then a short greedy generation
uv run scripts/check_torch_gpt2.py

# JAX port vs Hugging Face, eager and jax.jit
uv run scripts/check_jax_gpt2.py

# Same batch through PyTorch eager, torch.compile and jax.jit: logits must agree
uv run scripts/check_compilers.py

# Compile time, latency, kernel count, throughput; writes results/bench.json
uv run scripts/bench.py

# Per-kernel time and DRAM traffic under Nsight Compute (results/ncu_<scope>_<shape>.csv)
uv run scripts/profile_kernels.py --scope block --shape 4x512

# Per-call GPU timeline: busy, gaps between kernels, overhead outside (results/timeline_*.json)
uv run scripts/timeline.py --scope model --shape 4x512

# Dump XLA HLO + Inductor code and a launch-ordered kernel list (results/dumps/)
uv run scripts/dump_kernels.py --scope block --shape 4x512
```

## Layout

```
pyproject.toml     dependencies (uv)
fusion_lab/
  config.py        GPT-2 hyperparameters
  weights.py       pretrained weights from Hugging Face, in nn.Linear layout (shared with the JAX port)
  torch_gpt2.py    PyTorch model, inference only; attention: "manual" (default) or "sdpa"
  jax_gpt2.py      the same model in pure JAX
  bench.py         benchmark harness (shared measurement for all contestants)
scripts/
  check_torch_gpt2.py
  check_jax_gpt2.py
  check_compilers.py
  bench.py
  dump_kernels.py
  profile_kernels.py
  timeline.py
results/
  bench.json       latest benchmark run
  ncu_*.csv        per-kernel Nsight Compute metrics
  timeline_*.json  per-call busy / gap / overhead breakdown
  exp_*.json       Stage 2 experiment runs (autotuning, TunableOp)
  dumps/           per-shape HLO, Inductor code and kernels.md (generated, git-ignored)
docs/
  stage2_findings.md     Stage 2 summary: tables, diagrams, conclusions
  stage2_kernel_map.md   which kernel computes which model operation, XLA vs Inductor
  stage2_profile.md      where the time goes: matmul selection, not fusion, decides it here
  stage2_timeline.md     GPU busy vs idle per call; XLA's fixed per-call overhead
```

## Status

Stages 1 and 2 done; findings in [docs/stage2_findings.md](docs/stage2_findings.md). Next: Stage 3.
