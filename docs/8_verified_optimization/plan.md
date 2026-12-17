# Stage 8 plan: kernel optimization with machine-checked equivalence

Status: **planned, nothing implemented yet.** This file is the hand-off for whoever (person or
coding agent) starts the stage: context, the agreed approach, the first concrete steps, and the
known pitfalls.

## Why

Stages 1–7 were mostly about *which* operations get fused. What remains on the GTX 1660 Ti is
inside the kernels: register tiling, shared-memory reuse, barriers, load order. That is the
low-level part of compiler work, and it is also where an LLM can propose rewrites quickly but
cannot be trusted to keep them correct.

The idea comes from Tacit Research,
[*Proved faster machine code*](https://tacitresearch.com/blog/proved-faster-machine-code/)
(Arm64, Lean):

- an agent rewrites hot functions however it likes;
- a fixed, pre-written statement says "the rewrite behaves like the original" (same results,
  same memory, same system calls);
- the rewrite is accepted only if a machine-checked proof of that statement, for the exact
  rewritten bytes, goes through. A wrong proof or a mismatched rewrite is simply rejected, so the
  agent's output never has to be trusted.

Stage 8 transfers this to GPU kernels of the own compiler, with an existing checker instead of a
hand-made proof system.

## Tools surveyed (December 2026)

| Tool | What it does | Use here |
|---|---|---|
| [Volta](https://github.com/willtunnels/volta) (OOPSLA 2026, Rust) | Equivalence of a reference and an optimized PTX kernel, plus data-race and deadlock checks. Floats are modeled as reals. Automatic, seconds to minutes | **Main checker.** Open source; its frontend knows `sm_75`; its benchmarks include FlashAttention-style causal attention |
| [TensorLean](https://github.com/TensorLean/TensorLean) (Lean 4) | PTX kernel against a tensor-level spec, race freedom, termination, floating-point error bounds | Later, for error bounds. Its PTX frontend accepts only `sm_8x` and newer |
| [LARK](https://arxiv.org/abs/2611.02028) | Agents prove PTX/CUDA kernels equal to a PyTorch reference in Lean | Design reference; no code release found |
| [PTX in Lean](https://arxiv.org/abs/2611.04447) | Lean model of PTX incl. tensor cores and async copies; proofs for GEMM, FlashAttention, MoE | Background |
| ProofWright / KernelArmor (VerCors) | Safety of CUDA source; equivalence only for element-wise kernels | Not used |

Machine code (SASS) is undocumented and has no formal model, so **PTX is the lowest level that
can be checked**. `ptxas` (PTX → SASS) and the hardware stay trusted.

## Agreed approach

Edit CUDA source, check PTX:

1. An LLM agent edits the CUDA C of one kernel (the generated attention kernel first).
2. NVRTC compiles it to PTX.
3. `volta compare` checks the new PTX against the reference PTX: equivalence over the reals,
   no races, no deadlocks.
4. The existing pipeline checks accuracy on real inputs (floating point) and measures time.
5. The agent gets the verdict (rejection reason or timing) and tries again.

The agent never writes or edits a specification: the statement ("same outputs as the reference
for all inputs of these shapes") is fixed, as in the Tacit work.

## First steps

1. **Build Volta** in WSL: `cargo build --release` (Rust toolchain; `libz3-dev` only for the
   optional Z3 backend). Run its own tests and one of its causal-attention benchmarks.
2. **Get PTX out of the own compiler.** `fusion_lab/compiler/runtime.py::nvrtc_compile` builds a
   CUBIN for `sm_<major><minor>`. Add a PTX path: `--gpu-architecture=compute_75` and
   `nvrtcGetPTXSize` / `nvrtcGetPTX`. A small script should dump the attention kernel's PTX for
   given B, H, T (strides are baked in as constants).
3. **Write a reference kernel.** Volta compares one kernel against one kernel, and the unfused
   path is several kernels (bmm, softmax, bmm). Write a naive single-kernel causal attention in
   CUDA C: one thread per (query row, head-dim column), plain loops, no shared memory. Volta's
   `kernels/04_causal_attention/Causal-Attention-naive.cu` is a model for it.
4. **First check, smallest case:** T = 64 (one query tile and one key tile), one batch, one head.
   `volta compare ref.ptx own.ptx` with the arrays for q, k, v and the output declared, and the
   output named in `--check-array`. Expected: equivalent, no races. If Volta rejects the PTX
   (unsupported instruction, `sm_75` lowering), fix that first: this is the go/no-go point for
   the whole stage.
5. **Negative test:** introduce a known bug (drop one `__syncthreads()`, mask one key too many)
   and confirm Volta rejects it. A checker that never says no proves nothing.
6. **Then T = 128 and 512** (several key tiles); see the pitfall on `blockIdx` below.
7. **First optimization, by hand or by agent:** 8 × 8 register tiles per thread instead of 4 × 4.
   Measure the speed-up with the pipeline *before* investing in automation. Stage 6 measured the
   kernel at 2.4 TFLOP/s against about 5 for the big GEMMs, so the kernel could gain up to ~2×
   (≤ 4 ms of 118 ms for full GPT-2).
8. **Agent loop:** a script that runs steps 2–4 plus accuracy and timing for a candidate source
   and prints one verdict; the agent iterates against it.

## Current attention kernel (for orientation)

`ATTENTION_TEMPLATE` in `fusion_lab/compiler/codegen.py`:

- one block per (64 query rows, batch × head); 256 threads as 16 × 16;
- shared memory: Q tile and K tile transposed, V tile; K's buffer is reused for the probabilities;
- **register tile 4 × 4 per thread** (scores and output), online softmax;
- causal: key tiles after the query tile are skipped; `qt = NQT - 1 - blockIdx.x` (heaviest
  tiles first).

## Pitfalls

- **Floats are reals in Volta.** Reordering additions passes the check but changes the bits.
  Accuracy still has to be tested, as the pipeline already does (logits within 1e-3 of
  Hugging Face). For bit-exact results, keep the order: e.g. with 8 × 8 tiles keep two partial
  softmax sums of 4 elements per row, not one sum of 8.
- **Volta checks CTA 0 only** and assumes every block runs the same code. Here block 0 is the
  *last* query tile, and the number of key tiles depends on `blockIdx.x`. Either check one
  build per query-tile index (make the tile index a parameter), or keep T = 64 for the proof and
  rely on tests for longer sequences.
- **Fixed shapes.** A result for T = 512 says nothing about T = 1024; the shapes are baked into
  the generated source anyway.
- **Structured kernels only:** static control flow and addresses, barriers and `shfl.sync`; no
  `cp.async`/`wgmma`/mbarriers. The GTX 1660 Ti kernels fit; the ThunderKittens (H100) kernels
  do not.
- **Trust base:** Volta itself (it emits no proof that an independent kernel re-checks), NVRTC
  only up to the PTX it produced, then `ptxas` and the GPU.

## Later

- Floating-point error bounds with TensorLean once it supports older targets, or by switching
  the experiment to an Ampere+ GPU.
- Other kernels: the row kernels (LayerNorm, softmax), then epilogues.
- A Lean proof in the Tacit style, where Volta's verdict is replaced by a kernel-checked proof.
