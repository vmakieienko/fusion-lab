# Stage 7: the own compiler on Hopper tensor cores, through ThunderKittens

The own compiler keeps every fusion decision. ThunderKittens (TK) replaces only the lowest layer
of the two step kinds where Hopper's tensor cores matter: matmuls with their epilogues, and the
fused attention. This mirrors how Inductor and XLA emit Triton for their fusions while calling
cuBLAS or their own GEMM emitters for matmuls.

```python
compiled = fusion_lab.compiler.compile(model, (ids,), backend="tk")   # Hopper only
```

## What TK runs

| step | TK kernel | based on | fallback |
|---|---|---|---|
| `mm`, bf16, M % 128, K % 64, N % 64 | GEMM, 128 × {64, 128, 192} tile, 4-stage TMA ring, wgmma, epilogue in registers: none, bias, bias + tanh-GELU, bias + erf-GELU | `kernels/flux/flux_gelu.cu` | cuBLAS via PyTorch, as the CUDA C backend |
| `attention`, bf16, head dim 64, T % 128 | flash-attention forward: 3 × 64 query rows per CTA, 128-row K/V tiles, online softmax, causal or bidirectional, grouped-query | `kernels/attention/mha_h100/mha_h100.cu` (forward, no logsumexp output) | the CUDA C attention kernel |

Everything else (LayerNorm, RMSNorm, rotary, SwiGLU, residual adds, embeddings) stays generated
CUDA C, compiled by NVRTC. Both backends share the graph, the passes and the fusion plan. One
pass differs: with `backend="tk"` the epilogue pass also takes the erf-GELU (BERT), because the
TK GEMM applies it in registers. cuBLASLt's GELU epilogue only has the tanh form.

The source is [`fusion_lab/compiler/tk/kernels.cu`](../../fusion_lab/compiler/tk/kernels.cu), and
the Python side is [`fusion_lab/compiler/tk/__init__.py`](../../fusion_lab/compiler/tk/__init__.py).

### Reading q, k and v in place

The attention node carries the strides `(sb, sh, st)` of q, k and v as fitted from their view
chains (Stage 6). TK's global layouts are dense 4-D tensors `(batch, depth, rows, cols)`, and
TMA addresses them in tile units. Each tensor maps onto `(1, depth, T, ld)` in one of two forms:

- **Token-major**: GPT-2's packed qkv `[B, T, 3·768]`, BERT's separate `[B, T, 768]`, SmolLM2's v.
  `ld` is the row stride, `depth` the batch, and head `h` is column tile `h · sh / 64`. The
  offset of k and v inside the packed buffer moves the base pointer.
- **Head-major**: SmolLM2's q and k after rotary, `[B, H, T, 64]`. `ld` is 64 and the depth index
  is `b · H + h`.

Grouped-query attention maps query head `h` to key/value head `h / (H / H_kv)`. The output is
written as `[B, T, H · 64]`, the layout the output projection reads, so the head-merge copy is
gone, as with the CUDA C kernel.

Coverage, from the compiler's plan (checked locally, no GPU launch needed):

| model, 4 × 512 | steps on TK | left on cuBLAS |
|---|--:|---|
| GPT-2 | 60 (48 GEMMs, 12 attention) | vocabulary projection (N = 50257 doesn't tile) |
| SmolLM2 | 241 (211 GEMMs incl. the tied lm head, 30 attention) | none |
| BERT | 85 (73 GEMMs, 12 attention) | MLM decoder (N = 30522) |

## Building without an H100

nvcc cross-compiles for `sm_90a` on any machine, so the library is built locally and shipped:

```bash
uv run scripts/7_thunderkittens/build_tk.py            # build/tk/libfl_tk_sm90a.so + build.json
uv run scripts/7_thunderkittens/build_tk.py --check    # compile only
```

- **A plain C API, no PyTorch extension.** The kernels take raw pointers and PyTorch's stream,
  so the library doesn't depend on the PyTorch build. The CUDA and C++ runtimes are linked
  statically; at run time it needs only the driver (`libcuda`).
- **What it needs on the target is recorded in `build.json`.**
  - The glibc of the build host: 2.38 from this machine's Ubuntu 25.10, so the VM image is
    Ubuntu 24.04.
  - A driver for the toolkit's CUDA major version.
  - The hash of `kernels.cu`. A stale build is refused.
- **On the VM, `build_tk.py --ensure` keeps the shipped build if it loads, and otherwise
  rebuilds** with the VM's nvcc (12.8+, about a minute). ThunderKittens is header-only and
  pinned to a commit, cloned into `third_party/`.
- **Toolkit used here: CUDA 13.3 from the pip wheels** (`nvidia-cuda-nvcc` and friends, all at
  13.3; 13.0's headers clash with glibc 2.42+). The 12.x wheels ship no `nvcc` driver.

Only the TK library is prebuilt. The rest can't be, and shouldn't be:

- **Inductor, XLA and TunableOp tune on the GPU they run on.** Inductor and XLA autotune and
  compile at first call; TunableOp times its candidates on the device.
- **The pipeline measures cold compiles.** Compile time is a reported number, so caches are
  disabled on purpose.
- **The own compiler's NVRTC step takes 0.5 s per model at run time.**

## Precision

Hopper tensor cores need bf16 (or fp8), so the H100 comparison runs every implementation in
bf16: `FUSION_LAB_DTYPE=bf16` ([`fusion_lab/precision.py`](../../fusion_lab/precision.py)).

- **What bf16 means here.** Weights, activations and logits are bf16; matmuls accumulate in
  fp32.
- **The own compiler's CUDA C stores bf16 and computes fp32** (loads widen, stores round to
  nearest even), as Inductor does. That backend runs bf16 on the GTX 1660 Ti too, which is how
  the bf16 path is tested locally.
- **The accuracy bound is relative to eager.** One bf16 ulp of a GPT-2 logit near 128 is 0.5,
  and eager bf16 drifts from fp32 by 1.7% (GPT-2, BERT) to 17% (SmolLM2, 30 layers) of the
  largest logit, so an absolute bound means nothing. An implementation passes if its error
  against the Hugging Face fp32 logits is at most twice eager bf16's own error, measured in the
  same run.
- **Pass checks run in fp32.** The compiler's per-pass checks (`check=True`) evaluate the graph
  in fp32, so they test the rewrites rather than bf16 rounding.

## The H100 run

```bash
uv run scripts/7_thunderkittens/build_tk.py     # once, locally
scripts/remote/gcp_h100.sh                      # PROFILE=short DTYPE=bf16 by default
```

**The short profile** (`collect.py --profile short`):

- Every implementation in its best configuration only: eager, Inductor and the own compiler with
  TunableOp, XLA with defaults, own + TK with TunableOp for what stays on cuBLAS.
- Full model and one block at 1 × 128 and 4 × 512.
- Accuracy, one ncu block profile (with tensor-core utilization on Hopper) and the model timeline.
- `check_tk.py` first: every GEMM shape of the three models with every epilogue and both B
  layouts, and the three attention layouts, against fp32 references. Then each TK kernel is
  timed against cuBLAS and `scaled_dot_product_attention`.

Results go to `results/h100-80gb-hbm3-bf16/`, and the report to
`docs/report/h100-80gb-hbm3-bf16/summary.md` (`report_short.py`).

## Status

| | |
|---|---|
| Verified here | the TK source compiles for sm_90a (every instance, no register spills); the library links and loads; TK step coverage of the three models; the bf16 CUDA C path on all three models (block and model, 1 × 128 and 4 × 512, within the bound); the short-profile pipeline end to end in bf16 on the GTX 1660 Ti ([GPT-2 test report](../report/gtx-1660-ti-bf16/summary.md); Inductor is skipped there: Triton generates bf16 only from sm_80) |
| Not yet | that the TK kernels are correct and fast: they have never run. `check_tk.py` is the first step of the H100 run, and own + TK results count only if it passes |
| Left out | a SwiGLU epilogue (SmolLM2's gate · up, now a separate CUDA C kernel); residual epilogues, because `row_absorb` already folds the residual add into the next norm's row kernel at the same traffic |
