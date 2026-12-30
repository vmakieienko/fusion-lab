# fusion-lab

[![tests](https://github.com/vmakieienko/fusion-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/vmakieienko/fusion-lab/actions/workflows/tests.yml)

How do ML compilers decide what to fuse — and what does it cost when they get it wrong?

`fusion-lab` compiles the same transformer forward pass with **XLA** (via JAX, and the unchanged
PyTorch model via torchax), **TorchInductor** (`torch.compile`) and a **small fusing compiler
written for this project**, then compares the GPU kernels they produce: which operations end up
fused, how many kernels launch, how much intermediate data goes through global memory, and how
fast the result runs. Three models of about the same size, **GPT-2 small**, **SmolLM2-135M**
(Llama architecture) and **BERT-base**, run on two GPUs: a **GTX 1660 Ti** (Turing, fp32) and a
rented **H100** (Hopper, bf16), where the own compiler gets a **ThunderKittens** backend for
tensor-core GEMMs and flash attention.

![Full-model speed against XLA on both GPUs](docs/img/headline.png)

- **GTX 1660 Ti:** with the same autotuned matmuls (PyTorch TunableOp), the own compiler is the
  fastest on all three models, at 1.14–1.19× XLA's speed: it fuses more (7 kernels per GPT-2 block
  against 9 for Inductor and 16 for XLA) and moves less memory.
  These numbers were measured with CUDA 12 (PyTorch 2.14, cuBLAS 12.6). With the current stack
  (PyTorch 2.16, CUDA 13.5) cuBLAS 13 no longer offers Turing the fast fp32 GEMM that autotuning
  used to find, so every autotuned variant is ~1.5× slower and the own compiler leads XLA by
  1.09–1.16×; see [the toolchain note](docs/conclusions.md#toolchain-cuda-13-on-turing).
- **H100:** launch overhead becomes first-order. XLA (command buffers) and Inductor with CUDA
  Graphs share the wins; without CUDA Graphs Inductor spends half its time idle. The own
  compiler with ThunderKittens attention and cuBLAS matmuls has the fastest kernels of all
  (0.132 ms per GPT-2 block against XLA's 0.170) and the least DRAM traffic, but it still
  launches step by step from Python, so on the full model it trails. ThunderKittens attention
  beats FlashAttention-2; its GEMMs are slower than cuBLAS. Details:
  [H100 findings](docs/7_thunderkittens/findings.md).

## Why

Kernel fusion is one of the main levers an ML compiler has on GPU: most transformer operations are
memory-bound, so keeping intermediates in registers or shared memory instead of writing them back to
global memory often matters more than raw FLOPs. Comparing two production compilers on identical
inputs makes their design decisions visible, and building a minimal compiler makes the trade-offs
concrete.

## Roadmap

### Stage 1 — Baseline: same model, two compilers, checked and benchmarked

Scripts in `scripts/1_baseline/`.

- [x] GPT-2 small forward pass in PyTorch (nanoGPT-style, inference only), weights loaded from Hugging Face
- [x] Port of the same model to pure JAX (no Flax), weights converted from the PyTorch `state_dict`
- [x] Numerical check: PyTorch eager, `torch.compile` and `jax.jit` outputs agree within tolerance
- [x] Benchmark harness measuring, for each compiler:
  - compile time (first call) and steady-state latency
  - number of GPU kernels launched per forward pass
  - end-to-end throughput for a fixed set of input shapes
- [x] Start with a single transformer block, then the full 12-layer model

### Stage 2 — Fusion analysis: what each compiler fused, and what it costs

Scripts in `scripts/2_fusion_analysis/`, write-up in `docs/2_fusion_analysis/`.

- [x] Dump XLA's optimized HLO (`XLA_FLAGS=--xla_dump_to=...`) and Inductor's generated Triton code (`TORCH_LOGS=output_code`)
- [x] Map each compiler's kernels back to model operations (attention, MLP, LayerNorm, residuals, GELU): [kernel map](docs/2_fusion_analysis/kernel_map.md)
- [x] Estimate global-memory traffic per kernel and per block; identify fusion opportunities each compiler takes or misses: [kernel profile](docs/2_fusion_analysis/kernel_profile.md)
- [x] Force Inductor's matmul autotuning on this small GPU and add it as a contestant (`torch_compile_autotune`)
- [x] Give both compilers the same autotuned cuBLAS/cuBLASLt matmuls, so the remaining difference is fusion (PyTorch TunableOp)
- [x] Profile with Nsight Systems / Nsight Compute: per-kernel in the [kernel profile](docs/2_fusion_analysis/kernel_profile.md), per call in the [timeline](docs/2_fusion_analysis/timeline.md) (via CUPTI; Nsight Systems records no GPU activity under WSL2)
- [x] Write up findings, with per-block tables and diagrams: [findings](docs/2_fusion_analysis/findings.md)

### Stage 3 — Reproducible pipeline: every measurement and the report from two commands

Scripts in `scripts/3_pipeline/`. Stages 1 and 2 were partly driven by hand; this stage makes
every number in the docs reproducible without an agent or manual steps.

- [x] `collect.py --impl {eager,inductor,xla,own}`: runs every check and measurement for one
  implementation, in all of its configurations (matmul library, TunableOp, autotuning, XLA flags):
  accuracy, benchmark at all shapes, per-kernel Nsight Compute profile, timeline, kernel map, and
  for XLA the per-call overhead sweep. Writes raw outputs plus an intermediate report per
  implementation: `results/<machine>/<impl>.json` (machine-readable) and `<impl>.md` (readable).
  Resumable: finished trials are skipped unless `--force`.
- [x] `report.py`: builds the comparison reports `docs/report/<machine>/<model>.md` from the intermediate
  reports, collecting any that are missing first, or all of them with `--collect all`:
  [report for the GTX 1660 Ti](docs/report/gtx-1660-ti/gpt2.md), [how to use it](docs/3_pipeline/pipeline.md)
- [x] Move the measurements done by hand in Stage 2 into scripts: per-category ncu summary,
  per-matmul comparison, the JAX per-call overhead sweep
- [x] Results kept per machine (`results/<machine>/`), so runs on other GPUs don't overwrite each other
- [x] Run the pipeline, commit the results and report, and make the Stage 2 docs reference the
  report's tables instead of numbers typed in by hand

### Stage 4 — Own fusing compiler: a tiny compiler as a fourth contestant

Package `fusion_lab/compiler/`, design and results in [own compiler](docs/4_own_compiler/own_compiler.md).

- [x] Capture the PyTorch graph with `torch.export`
- [x] Lower it into a small custom IR (views, pointwise, reductions, gather, library matmuls), with a reference interpreter
- [x] Passes: constant folding, reshape/transpose simplification, CSE, DCE, each checked against the interpreter
- [x] Fusion: pointwise fusion with horizontal merging, one-pass row kernels for LayerNorm and softmax
  (with the residual add folded in), matmul operand layouts chosen for cuBLAS
- [x] CUDA C code generation, compiled at runtime with NVRTC and launched on PyTorch's stream
- [x] Add it to the pipeline as a new implementation (`own`) and compare against XLA and Inductor:
  [report](docs/report/gtx-1660-ti/gpt2.md#key-numbers-full-model-and-one-block-4--512)

### Stage 5 — PyTorch through XLA: the unchanged PyTorch model as another XLA contestant

The JAX port is a separate implementation of the model, so a difference between XLA and Inductor
could in principle come from the port rather than from the compilers. Running the *unchanged*
PyTorch model through XLA rules that out. There is no maintained PyTorch-to-XLA:GPU path:
PyTorch/XLA (`torch_xla`) dropped CUDA in release 2.8. This stage uses
[torchax](https://github.com/google/torchax), which runs PyTorch code on top of JAX.
Findings: [PyTorch through XLA](docs/5_pytorch_through_xla/findings.md).

- [x] Trace the PyTorch model with torchax and `jax.jit` (`fusion_lab/models/gpt2_torchax.py`)
- [x] Add it to the pipeline as implementation `torchax`: accuracy, benchmark, per-kernel profile,
  timeline, kernel map
- [x] Compare its HLO and kernels with the JAX port: XLA builds nearly the same program; the
  differences come from how the PyTorch model is written (mask computed per call, qkv split,
  attention matmul layout), so the XLA vs Inductor comparison stands

### Stage 6 — Guided optimization: predict each optimization's gain, then check it

Plan: [guided optimization](docs/6_guided_optimization/plan.md); results:
[findings](docs/6_guided_optimization/findings.md). Scripts in `scripts/6_guided_optimization/`.

- [x] Make the own compiler's optimizations toggles; add matmul epilogues and attention fusion
- [x] A mechanical cost model that predicts each toggle's gain from the profile without it
- [x] Measure every combination of toggles in the pipeline
- [x] Report: predicted vs measured gain, cumulative-speedup curves per implementation order
  (predicted, measured, alphabetical, random), Shapley credit per optimization, interactions
- [x] Write up where the estimates were wrong and why: the model ranks the big three
  (TunableOp, epilogue, attention) correctly and its greedy order matches hindsight, but the
  epilogue's gain was really a library switch, and kernel-internal flags are invisible to it

### Model axis — SmolLM2-135M and BERT-base beside GPT-2

Models in `fusion_lab/models/`; results: [all models side by side](docs/report/gtx-1660-ti/summary.md),
[conclusions](docs/conclusions.md).

- [x] SmolLM2-135M (RMSNorm, SwiGLU, rotary, grouped-query attention) and BERT-base (bidirectional,
  post-LN, MLM head) in PyTorch, matching Hugging Face within 1e-4
- [x] `--model` for every script; results in `results/<machine>/<model>/`, reports in
  `docs/report/<machine>/<model>.md`
- [x] Own compiler: new lowerings (pow, mean, rsqrt, neg, sigmoid, cat), fused attention with
  grouped-query heads and without a causal mask
- [x] Run the full pipeline, including the Stage 6 ablation, on both models
- [x] Cross-model summary with charts (`scripts/3_pipeline/summary.py`) and a written conclusion

### Stage 7 — ThunderKittens backend: the own compiler on Hopper tensor cores

[ThunderKittens](https://github.com/HazyResearch/ThunderKittens) (TK) is a header-only C++ library
for writing tile-based GPU kernels, sitting between raw CUDA and Triton. It is not a compiler: it
replaces only the lowest layer, turning tile operations into tensor-core and async-copy
instructions. The own compiler keeps deciding what to fuse; for the fused kernels it would emit TK
C++ instead of plain CUDA C, compiled with `nvcc`. This mirrors how Inductor and XLA emit Triton,
so the comparison stays like for like.

TK targets Hopper and Blackwell (Ampere is legacy) and needs CUDA 12.8+ and C++20. It is built
around tensor cores, which the GTX 1660 Ti lacks, so this stage runs on a rented H100 (see
[TODO](#todo)).

Design, build and status: [docs/7_thunderkittens/design.md](docs/7_thunderkittens/design.md).

- [x] TK backend (`compile(..., backend="tk")`): GEMMs with bias / GELU (tanh and erf)
  epilogues and flash attention as TK kernels from a prebuilt sm_90a library, the CUDA C path for
  the rest; residuals stay folded into the norm row kernels. Cross-compiled locally, shipped to
  the VM (`scripts/7_thunderkittens/build_tk.py`), checked there first (`check_tk.py`)
- [x] bf16 for every implementation (`FUSION_LAB_DTYPE=bf16`), bound stated relative to eager
  bf16's own error; short pipeline profile (best configurations only) for the rented GPU
- [x] Run every implementation (eager, Inductor, XLA, own with CUDA C, own with TK) on the H100
  into `results/<machine>/` (e.g. `h100-80gb-hbm3`), and generate its report next to the GTX 1660 Ti one
- [x] Write up what TK changes: kernel time, achieved tensor-core utilization, and how much of the
  gain is the library versus the fusion decisions
- [x] Follow-ups: own with TK attention and cuBLAS matmuls (`backend="tk_attn"`), Inductor with
  CUDA Graphs (`mode="reduce-overhead"`), both measured on the H100 and the latter also on the
  GTX 1660 Ti

### Stage 8 — Verified kernel optimization (planned)

An LLM agent rewrites a generated kernel for speed; a rewrite is accepted only if an equivalence
checker ([Volta](https://github.com/willtunnels/volta)) proves its PTX equivalent to a reference
kernel, then the pipeline checks accuracy and timing. First target: the fused attention kernel
(4 × 4 register tiles today). Context, tools, steps and pitfalls:
[docs/8_verified_optimization/plan.md](docs/8_verified_optimization/plan.md).

- [ ] Build Volta; dump the own compiler's attention kernel as PTX (NVRTC)
- [ ] Naive single-kernel reference; first `volta compare` at T = 64, plus a negative test
- [ ] 8 × 8 register tiles: measure, then check with Volta
- [ ] Agent loop: candidate source → PTX → Volta → accuracy → timing → feedback

## Results

GTX 1660 Ti, fp32: **[conclusions across all three models](docs/conclusions.md)**, from the generated
[summary](docs/report/gtx-1660-ti/summary.md). The GPT-2 measurements are in the
**[comparison report](docs/report/gtx-1660-ti/gpt2.md)** (GTX 1660 Ti, fp32). It covers accuracy, the baseline benchmark at four shapes, every
configuration, per-kernel profiles, the kernel map, the timeline and JAX's per-call overhead.
The [fusion-analysis findings](docs/2_fusion_analysis/findings.md) explain the numbers.

In short:

- **Out of the box, XLA beats Inductor** at every shape except the smallest block, while launching
  more kernels.
- **The reason is matmul selection, not fusion.** XLA autotunes its cuBLASLt algorithms at
  compile time. Inductor uses cuBLAS heuristics and skips GEMM autotuning on GPUs with fewer
  than 68 SMs. With XLA's autotuning off, the two are about even.
- **With equal autotuned matmuls (PyTorch TunableOp), Inductor beats XLA.** Its fused kernels
  are faster and move less memory: one-pass LayerNorm and an online softmax, against XLA's
  split reductions.
- **The own compiler (Stage 4) lands with Inductor.** With the same TunableOp matmuls it ties
  Inductor and beats XLA on the full model, launching 7 generated kernels per block against
  Inductor's 9 and XLA's 16.
- **Fused attention puts it ahead (Stage 6).** A flash-style causal attention kernel and matmul
  epilogues bring the full model to 117.5 ms with TunableOp, 13% faster than XLA and 10% faster
  than Inductor. A cost model calibrated on one profile ranked the big optimizations correctly,
  but mistook a matmul-library switch for an epilogue gain and can't see kernel-internal changes.
- **The ranking holds on SmolLM2 and BERT.** XLA wins out of the box, Inductor wins with equal
  matmuls, and the own compiler wins overall: 12% faster than the best other on SmolLM2, 5% on
  BERT. Attention fusion matters most for the narrow, grouped-query SmolLM2 and least for
  bidirectional BERT.

H100, bf16: [report](docs/report/h100-80gb-hbm3-bf16/summary.md) and
[findings](docs/7_thunderkittens/findings.md). Every implementation in its best configuration at
1 × 128 and 4 × 512. The full model goes to XLA (GPT-2 and SmolLM2 at 1 × 128, SmolLM2 at
4 × 512) or Inductor with CUDA Graphs (GPT-2 and BERT at 4 × 512, BERT at 1 × 128). The own
compiler with TK attention has the fastest kernels per block on every model and the fastest
single block at 4 × 512 on GPT-2 and BERT; on the full model it is launch-bound.

To reproduce everything, see [docs/3_pipeline/pipeline.md](docs/3_pipeline/pipeline.md). The
headline chart comes from `scripts/3_pipeline/readme_chart.py`.

## Methodology

To keep the comparison fair:

- **Same model, same weights, same inputs** across all compilers.
- **fp32 on the GTX 1660 Ti** (TF32 off): it has no tensor cores, and fp32 keeps numerical
  comparison simple. **bf16 on the H100**, the same for every implementation; the accuracy bound
  there is relative to PyTorch eager's own bf16 error (`fusion_lab/precision.py`).
- **Same matmul library where possible:** cuBLAS/cuBLASLt with PyTorch TunableOp for eager,
  Inductor and the own compiler, so that what remains is fusion and kernel quality.
- **Fixed input shapes**, so no compiler pays for dynamic-shape handling or recompilation.
- **Warm-up before timing**; compile time is reported separately from run time.
- **Explicit synchronization** around timed regions (`torch.cuda.synchronize()`, `jax.block_until_ready()`).

## Requirements

- Linux or **WSL2** on Windows. JAX GPU wheels and Triton (used by Inductor) are Linux-only.
- NVIDIA GPU with a recent driver. Development hardware: GeForce GTX 1660 Ti (Turing, sm_75, 6 GB).
  The ThunderKittens backend needs Hopper (sm_90a); `scripts/remote/gcp_h100.sh` runs the
  pipeline on a Google Cloud H100.
- No GPU is needed for the tests (`uv run pytest`): tiny random models on CPU.
- A C compiler and Python development headers (`build-essential`, `python3-dev`): Triton compiles a small C launcher on first use.
- [uv](https://docs.astral.sh/uv/); it installs Python 3.12+, PyTorch with CUDA and, later, JAX with CUDA.
- Nsight Systems / Nsight Compute for profiling.

## Quick start

Dependencies are managed with [uv](https://docs.astral.sh/uv/). On Linux/WSL2, PyTorch is
pulled from the CUDA 13.5 wheel index (configured in `pyproject.toml`).

```bash
uv sync   # creates .venv and installs everything from uv.lock

# Everything, reproducibly: all checks and measurements per implementation, then the report
uv run scripts/3_pipeline/report.py              # collects every model × implementation, then
                                                 # docs/report/<machine>/<model>.md, summary.md
uv run scripts/3_pipeline/collect.py --model smollm2 --impl own   # or one model and implementation
```

Tests (CPU only, about 30 s; they also run in GitHub Actions on every push):

```bash
uv run pytest      # capture, every compiler pass vs the reference interpreter, pattern rewrites,
                   # fusion, CUDA C generation, the JAX port, the ablation analysis
```

The individual scripts also run on their own and write to `results/adhoc/` (git-ignored):

```bash
# Stage 1, baseline
uv run scripts/1_baseline/check_torch_gpt2.py     # PyTorch GPT-2 vs Hugging Face, plus greedy generation
uv run scripts/1_baseline/check_jax_gpt2.py       # JAX port vs Hugging Face, eager and jax.jit
uv run scripts/1_baseline/check_compilers.py      # every implementation vs Hugging Face
uv run scripts/1_baseline/bench.py                # compile time, latency, kernel count, throughput

# Stage 2, fusion analysis
uv run scripts/2_fusion_analysis/dump_kernels.py --scope block --shape 4x512     # HLO, Inductor code, kernel map
uv run scripts/2_fusion_analysis/profile_kernels.py --scope block --shape 4x512  # per-kernel time and DRAM traffic (ncu)
uv run scripts/2_fusion_analysis/timeline.py --scope model --shape 4x512         # busy / gaps / overhead per call
uv run scripts/2_fusion_analysis/jax_overhead.py                                 # JAX per-call cost vs output size

# Stage 4, own compiler
uv run scripts/4_own_compiler/check_own_compiler.py   # compile block and model, check vs eager, print the plan
uv run scripts/4_own_compiler/check_own_compiler.py --all-options --shape 1x128   # every flag combination

# Stage 6, guided optimization (calibration profiles, predictions, ablation of every combination)
uv run scripts/3_pipeline/collect.py --impl own --only steps_none steps_all estimate ablation
```

## Layout

```
pyproject.toml     dependencies (uv)
fusion_lab/
  config.py        GPT-2 hyperparameters
  weights.py       pretrained weights from Hugging Face, in nn.Linear layout (shared with the JAX port)
  bench.py         benchmark harness (shared measurement for all contestants)
  pipeline.py      Stage 3: configurations, trials, intermediate reports
  compiler/        Stage 4: capture, ir, passes, fusion, codegen, runtime;
                   Stage 6: options (flags), patterns (epilogues, fused attention);
                   Stage 7: tk/ (ThunderKittens kernels.cu and its ctypes binding)
  models/          model registry (__init__.py) and the models:
    gpt2.py          GPT-2, PyTorch, inference only; attention: "manual" (default) or "sdpa"
    gpt2_jax.py      the same model in pure JAX
    gpt2_torchax.py  Stage 5: the PyTorch model through XLA via torchax
    smollm2.py, bert.py
  precision.py     fp32 / bf16 run precision (FUSION_LAB_DTYPE) and the bf16 accuracy bound
  estimate.py      Stage 6: cost model predicting a configuration's time from one profile
  ablation.py      Stage 6: toggles, combinations, Shapley values, order curves
scripts/
  1_baseline/          check_torch_gpt2.py, check_jax_gpt2.py, check_compilers.py, bench.py
  2_fusion_analysis/   dump_kernels.py, profile_kernels.py, timeline.py, jax_overhead.py
  3_pipeline/          collect.py, report.py, summary.py, report_short.py, readme_chart.py
  4_own_compiler/      check_own_compiler.py
  6_guided_optimization/ profile_steps.py, estimate.py, ablation.py, guided_report.py
  7_thunderkittens/    build_tk.py (cross-compile for sm_90a), check_tk.py (kernel checks, H100)
  remote/              gcp_h100.sh: the pipeline on a Google Cloud Spot H100
results/
  <machine>/           one folder per GPU, e.g. gtx-1660-ti/
    machine.json       GPU, driver, OS, package versions
    <model>/           gpt2, smollm2, bert
      <impl>.json/.md  intermediate report per implementation (eager, inductor, xla, own, torchax)
      raw/<impl>/      raw output of every trial; dumps/ and logs/ are git-ignored
  adhoc/               output of scripts run by hand (git-ignored)
docs/
  2_fusion_analysis/   findings.md, kernel_map.md, kernel_profile.md, timeline.md
  3_pipeline/          pipeline.md: how to reproduce everything
  4_own_compiler/      own_compiler.md: design and results of the own compiler
  5_pytorch_through_xla/ findings.md: the unchanged PyTorch model through XLA
  6_guided_optimization/ plan.md, findings.md: predicted vs measured optimization gains
  7_thunderkittens/    design.md, findings.md: the TK backend, bf16, the short profile for the H100
  prerequisites.md     what to learn to understand the project end to end (syllabus)
  report/<machine>/    generated comparison reports: <model>.md, summary.md
  img/headline.png     the chart above (scripts/3_pipeline/readme_chart.py)
tests/               CPU-only pytest suite (tiny random models), run by .github/workflows/tests.yml
```

## Status

Stages 1–7 done. Stages 1–6 ran on GPT-2, SmolLM2 and BERT on the GTX 1660 Ti (fp32); Stage 7
ran all implementations on an H100 in bf16, own + ThunderKittens included.
Results: [conclusions](docs/conclusions.md), [all models](docs/report/gtx-1660-ti/summary.md),
[GPT-2 report](docs/report/gtx-1660-ti/gpt2.md), [H100](docs/report/h100-80gb-hbm3-bf16/summary.md);
explanations: [findings](docs/2_fusion_analysis/findings.md),
[own compiler](docs/4_own_compiler/own_compiler.md),
[PyTorch through XLA](docs/5_pytorch_through_xla/findings.md),
[guided optimization](docs/6_guided_optimization/findings.md),
[H100 and ThunderKittens](docs/7_thunderkittens/findings.md).
On the H100, XLA and Inductor with CUDA Graphs share the full-model wins; the own compiler has
the fastest kernels but is launch-bound. Next steps are in the Stage 7 findings.

### TODO

- **Stage 7 follow-ups** ([findings](docs/7_thunderkittens/findings.md#next-steps-by-expected-gain)):
  the own compiler's step list launched as a CUDA Graph (it is launch-bound with TK attention);
  faster row kernels for HBM3; TK GEMM tuning.
- **Stage 8:** verified kernel optimization, see [plan](docs/8_verified_optimization/plan.md).
- **Remote runs:** optionally, register the VM as a GitHub self-hosted runner and start runs
  from Actions.

## License

MIT, see [LICENSE](LICENSE). The ThunderKittens backend builds against
[ThunderKittens](https://github.com/HazyResearch/ThunderKittens) (MIT, HazyResearch), which is
fetched into `third_party/` at build time and not vendored here.
