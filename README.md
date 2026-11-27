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
- [ ] Benchmark harness measuring, for each compiler:
  - compile time (first call) and steady-state latency
  - number of GPU kernels launched per forward pass
  - end-to-end throughput for a fixed set of input shapes
- [ ] Start with a single transformer block, then the full 12-layer model

### Stage 2 — Analysis: what got fused and why

- [ ] Dump XLA's optimized HLO (`XLA_FLAGS=--xla_dump_to=...`) and Inductor's generated Triton code (`TORCH_LOGS=output_code`)
- [ ] Map each compiler's kernels back to model operations (attention, MLP, LayerNorm, residuals, GELU)
- [ ] Estimate global-memory traffic per kernel and per block; identify fusion opportunities each compiler takes or misses
- [ ] Profile with Nsight Systems / Nsight Compute
- [ ] Write up findings, with per-block tables and diagrams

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
```

## Layout

```
pyproject.toml     dependencies (uv)
fusion_lab/
  config.py        GPT-2 hyperparameters
  weights.py       pretrained weights from Hugging Face, in nn.Linear layout (shared with the JAX port)
  torch_gpt2.py    PyTorch model, inference only; attention: "manual" (default) or "sdpa"
  jax_gpt2.py      the same model in pure JAX
scripts/
  check_torch_gpt2.py
  check_jax_gpt2.py
  check_compilers.py
```

## Status

Stage 1 in progress.
