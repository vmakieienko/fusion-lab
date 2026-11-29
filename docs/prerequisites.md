# Knowledge prerequisites for fusion-lab

What to learn to understand this project end to end. It's written as a syllabus: modules in a
suggested order, and per module the concepts, why they matter here, where they appear in the
repo, and self-check questions.

**How to use it with Claude.** Open a new session in this repo and ask, for example: "Explain
module 4 of docs/prerequisites.md, concept by concept. Use the project's code and docs as
examples. End with the self-check questions." Each module stands on its own, and the order only
says what builds on what.

Assumed known: Python, basic PyTorch (tensors, `nn.Module`, training versus inference), what a
compiler is, what CUDA is, and the basic CUDA model (kernels, threads, blocks).

---

## Map

| # | Module | Needed for |
|---|---|---|
| 1 | Transformer inference: what the models compute | everything |
| 2 | GPU hardware and the performance model | everything after it |
| 3 | CUDA techniques used in the kernels | the own compiler, Stage 7 |
| 4 | Matrix multiplication on GPUs: cuBLAS, cuBLASLt, autotuning | Stages 1 and 2 (the key finding) |
| 5 | Kernel fusion | the whole project's subject |
| 6 | Attention kernels: online softmax, FlashAttention | Stages 6 and 7 |
| 7 | PyTorch's compiler stack: Dynamo, AOTAutograd, Inductor, Triton | the Inductor contestant |
| 8 | JAX and XLA | the XLA contestant, Stage 5 |
| 9 | How the own compiler works | Stages 4 and 6 |
| 10 | Benchmarking and profiling methodology, and the metrics | reading every report |
| 11 | Numerical precision: fp32, TF32, bf16, tolerances | accuracy checks, Stage 7 |
| 12 | Cost models and attribution: roofline, Shapley values | Stage 6 |
| 13 | Hopper and ThunderKittens | Stage 7 |
| 14 | Engineering around it: reproducible pipeline, cloud GPUs | Stage 3, remote runs |

---

## 1. Transformer inference: what the models compute

**Concepts**
- **Tokens and shapes.** Token ids, embeddings and position embeddings, and the shape
  `[batch, seq, hidden]`. The "1×128" and "4×512" shapes in the reports are batch × sequence
  length.
- **One transformer block**, op by op:
  - LayerNorm or RMSNorm, then the q, k and v projections;
  - attention (scores, scale, mask, softmax, the weighted sum of v);
  - the output projection and the residual add;
  - the MLP: up projection, activation (GELU, or SwiGLU), down projection, residual add.
- **Pre-norm and post-norm.** GPT-2 and SmolLM2 normalize before each sub-layer, BERT after.
- **Causal and bidirectional attention.** Decoders (GPT-2, SmolLM2) mask future tokens; the
  encoder (BERT) doesn't.
- **Multi-head and grouped-query attention (GQA).** SmolLM2 has 9 query heads and 3 key/value
  heads. Also: head dimension 64, and the split and merge of heads (reshape and transpose).
- **The model-specific ops:**
  - GELU, with its tanh approximation versus the exact erf form;
  - SiLU and SwiGLU;
  - rotary position embeddings (RoPE, SmolLM2);
  - tied embeddings, where the lm head reuses the embedding matrix;
  - the MLM head (BERT).
- **Forward pass only.** No training, no KV cache. Every call processes the whole sequence,
  which is a prefill-like workload.
- **FLOPs and bytes per op**:
  - a matmul `[M, K] × [K, N]` costs 2·M·N·K FLOPs;
  - an elementwise op costs about one read and one write per element;
  - in practice the matmuls dominate the FLOPs, and the "small ops" dominate the memory
    traffic.

**Where:** `fusion_lab/models/gpt2.py`, `fusion_lab/models/gpt2_jax.py`, `fusion_lab/models/smollm2.py`,
`fusion_lab/models/bert.py`, `fusion_lab/config.py`, `fusion_lab/weights.py`, and the
"The models" table in `docs/conclusions.md`.

**Self-check**
- List every op of one GPT-2 block with its input and output shapes at batch 4 × 512.
- Which of them are matmuls? About what share of the block's FLOPs are they?
- Why does GQA reduce the k/v projection cost and the k/v memory?

---

## 2. GPU hardware and the performance model

**Concepts**
- **The SM.** The streaming multiprocessor (SM), warps (32 threads), warp schedulers, and
  occupancy. The register file and its limits, and register spills.
- **The memory hierarchy:** registers, shared memory and L1, L2, and DRAM (GDDR or HBM). Their
  bandwidths and latencies differ by orders of magnitude.
- **Compute-bound and memory-bound kernels.** Arithmetic intensity is FLOPs per byte moved.
- **The roofline model.** A kernel's time is at least max(FLOPs / peak FLOP/s, bytes / peak
  bandwidth).
- **Tensor cores**: what they are, which precisions they accelerate, and that the GTX 1660 Ti
  (Turing TU116, sm_75) has none, while the H100 (sm_90) has fourth-generation ones.
- **Compute capability** (sm_75, sm_80, sm_90, sm_90a) and what it decides: available
  instructions, whether Triton supports bf16, and the architecture-specific features of `sm_90a`.
- **Kernel launch overhead.** The CPU-side cost of a launch, the GPU idle gaps between kernels,
  and why many small kernels hurt at small shapes.
- **CUDA streams and graphs.** Asynchronous execution; CUDA Graphs and XLA's "command buffers"
  replay a recorded sequence of launches cheaply.
- **Memory allocation**: caching allocators (PyTorch), and XLA's BFC allocator and
  preallocation.

**Where:** `docs/2_fusion_analysis/timeline.md` (launch gaps), `docs/2_fusion_analysis/kernel_profile.md`
(DRAM traffic per kernel), and the hardware notes in `README.md`.

**Self-check**
- A LayerNorm over `[2048, 768]` fp32: how many bytes does it read and write? At 288 GB/s,
  what is its minimum time?
- Why can fusing two elementwise kernels almost halve their time, while fusing into a matmul
  often changes little?

---

## 3. CUDA techniques used in the kernels

**Concepts**
- **Indexing and memory access:**
  - grid and block indexing;
  - coalesced global memory access;
  - vectorized loads and stores (`float4`, which is what `ld4`/`st4` in the codegen are);
  - alignment requirements (multiples of 8 elements in the TK checks).
- **Reductions.** Warp shuffles (`__shfl_xor_sync`) and block reductions through shared memory.
  These are the core of the LayerNorm, RMSNorm and softmax "row kernels".
- **Shared memory tiling**, and bank conflicts at a basic level.
- **Kernel templates and code generation.** The own compiler generates CUDA C source as text
  from templates.
- **NVRTC.** Compiles CUDA C at runtime into PTX or cubin, and the CUDA driver API (via
  `cuda-bindings`) loads the module and launches kernels. Compare with `nvcc` ahead of time.
- **PTX, SASS, cubin and fat binaries**, and `-gencode arch=compute_90a,code=sm_90a`.
- **Fast math**: `__expf`, `tanh.approx`, and `--use_fast_math`, with their accuracy trade-offs.
- **Interop with PyTorch.** Raw device pointers (`data_ptr()`), PyTorch's current stream, and
  why a C API loaded with `ctypes` avoids the PyTorch C++ ABI.
- **Shared libraries and linking**: static versus dynamic `cudart`, `libcuda` (the driver) versus
  the runtime, and the glibc and libstdc++ symbol versions that decide where a `.so` loads.

**Where:**
- `fusion_lab/compiler/codegen.py` (PRELUDE, the templates, `ATTENTION_TEMPLATE`);
- `fusion_lab/compiler/runtime.py` (NVRTC, launches);
- `fusion_lab/compiler/tk/kernels.cu` and `scripts/7_thunderkittens/build_tk.py`.

**Self-check**
- Write a block-per-row LayerNorm kernel with warp-shuffle reductions.
- Why does the codegen store bf16 but compute in fp32?
- What does NVRTC give you that `nvcc` at build time doesn't, and what does it cost?

---

## 4. Matrix multiplication on GPUs: cuBLAS, cuBLASLt, autotuning

This module is the project's central finding: on the GTX 1660 Ti, *matmul selection* decided
more than fusion.

**Concepts**
- **Tiled GEMM**: block tiles, warp tiles, the K-loop, split-K, and why many kernel variants
  ("algorithms") exist for one shape.
- **cuBLAS and cuBLASLt.**
  - The heuristic picks an algorithm without timing it.
  - cuBLASLt exposes algorithms and epilogues: bias, GELU, and a bias+residual combination.
  - Hopper kernel names: `nvjet_*`, `sm90_xmma_*`.
- **Autotuning** is timing several candidates on the real GPU and keeping the fastest:
  - XLA autotunes its cuBLASLt algorithms at compile time.
  - Inductor's `max_autotune` also tries Triton GEMM templates, but skips GEMM autotuning on
    GPUs with fewer than 68 SMs. That covers the 1660 Ti.
  - **PyTorch TunableOp** times candidates per shape at runtime. That's the "TunableOp"
    configuration, which levels the matmuls across contestants.
- **The `torch.backends.cuda.preferred_blas_library` switch** between cuBLAS and cuBLASLt.
- **GEMM epilogues**: fusing bias, an activation or a residual into the matmul's output write.
  On Turing in fp32, cuBLASLt's epilogues turned out to be separate kernels.
- **Layouts**: row and column major, transposed operands (`nn.Linear` stores weights as
  `[N, K]`), leading dimensions, and strides.

**Where:**
- `docs/2_fusion_analysis/findings.md` (sections "Experiments: is it really the matmul
  algorithm?" and "The same autotuned matmuls on both sides");
- `fusion_lab/bench.py` (`configure_torch_blas`);
- the `CONFIGS` in `fusion_lab/pipeline.py`;
- conclusion 1 in `docs/conclusions.md`.

**Self-check**
- Why can two implementations with the same fusion differ by 20% end to end?
- What does TunableOp change, and why was it needed for a fair comparison?
- Why does a GPU with fewer SMs change Inductor's autotuning behavior?

---

## 5. Kernel fusion

**Concepts**
- **Why fuse.** Fewer DRAM round trips for intermediates, fewer launches, and better locality.
- **The kinds of fusion:**
  - elementwise into elementwise (pointwise or "loop" fusion);
  - elementwise into a reduction (input fusion);
  - reduction into elementwise consumers;
  - epilogue fusion into a matmul;
  - fully fused attention.
- **The limits of fusion:**
  - recomputation versus materialization;
  - reductions that change the iteration space;
  - register pressure;
  - fusion that blocks a fast library call;
  - layout and stride changes (views, transposes).
- **Views and copies.** When a `reshape` or `transpose` costs nothing (a stride change) and when
  it forces a copy kernel. The own compiler folds view chains into strides.
- **The two design philosophies** (in `docs/2_fusion_analysis/kernel_map.md`):
  - XLA fuses many small, simple fusions, plus library calls.
  - Inductor (and the own compiler) builds fewer, larger generated kernels.
- **The kernel map**: tracing each generated kernel back to the model ops it covers.

**Where:** `docs/2_fusion_analysis/kernel_map.md`, `docs/2_fusion_analysis/findings.md`,
`fusion_lab/compiler/fusion.py`, and the "Fusion rules" section of `docs/4_own_compiler/own_compiler.md`.

**Self-check**
- For one GPT-2 block, which ops end up in which kernel in Inductor, XLA and the own compiler,
  and why are the kernel counts 9, 16 and 7?
- Why is "row_absorb" (folding the residual add into the next norm's row kernel) as good as a
  residual GEMM epilogue?

---

## 6. Attention kernels: online softmax, FlashAttention

**Concepts**
- **Naive attention** materializes the `[T, T]` score matrix. Its memory and traffic grow
  quadratically.
- **Online softmax (safe softmax with a running max and sum).** It's what lets attention be
  computed tile by tile.
- **FlashAttention 1, 2 and 3.** Tiling over K and V, keeping the scores on-chip, causal tile
  skipping, and the split of work between warps. FA-3 adds Hopper's asynchrony (TMA, wgmma,
  warp specialization).
- **The masks.** Causal masks and padding masks, and the `-inf` (or `finfo.min`) choice and its
  numerical consequences.
- **`scale_log2` and `exp2`**: folding 1/√d and log₂e into one multiply.
- **PyTorch SDPA** (`scaled_dot_product_attention`) and its backends (math, memory-efficient,
  flash).

**Where:** `ATTENTION_TEMPLATE` in `fusion_lab/compiler/codegen.py`, `fusion_lab/compiler/patterns.py`
(attention pattern matching), `attention_fwd` in `fusion_lab/compiler/tk/kernels.cu`, and
`docs/6_guided_optimization/findings.md`.

**Self-check**
- Derive the online softmax update rule.
- Why can a causal FlashAttention kernel skip about half the tiles?
- How does GQA map query heads to k/v heads inside the kernel?

---

## 7. PyTorch's compiler stack: Dynamo, AOTAutograd, Inductor, Triton

**Concepts**
- **Eager mode.** One kernel (or library call) per op, dispatched from Python, through the ATen
  op library and the dispatcher.
- **TorchDynamo** captures Python bytecode into an FX graph. Covers guards, graph breaks and
  recompiles.
- **`torch.export`** gives a whole-graph, ahead-of-time capture. The own compiler's front end
  uses it.
- **The FX graph and ATen IR.** Core ATen ops, decompositions, and functionalization.
- **AOTAutograd**, which here just lowers the forward pass.
- **TorchInductor**:
  - lowering to its loop-level IR;
  - its scheduler, which decides fusion;
  - Triton code generation for pointwise and reduction kernels, with extern calls for matmuls
    (cuBLAS) or Triton GEMM templates;
  - `max_autotune` and coordinate-descent tuning;
  - the FX graph cache and the Triton cache (disabled in the pipeline so compile times are
    cold).
- **Triton**: a block-level language. Its compiler goes Triton IR → TTGIR → LLVM → PTX, with
  autotuning configs. Triton needs sm_80+ for bf16.
- **Reading Inductor's output**: `TORCH_LOGS=output_code` and the kernel names (`triton_poi_`,
  `triton_red_`, `triton_per_`, `triton_tem_`).
- **TunableOp** (module 4), from the PyTorch side.

**Where:** the `torch_compile` contestant in `fusion_lab/bench.py`,
`scripts/2_fusion_analysis/dump_kernels.py` (kernel dumps), `docs/2_fusion_analysis/kernel_map.md`.

**Self-check**
- Follow one `torch.compile(model)` call from Python bytecode to the launched Triton kernels.
  Name each stage and its IR.
- What's the difference between a `triton_per_` and a `triton_red_` kernel?

---

## 8. JAX and XLA

**Concepts**
- **JAX's model**: pure functions, tracing to a jaxpr, `jax.jit`, and pytrees.
- **StableHLO and HLO**, the XLA compiler's IR.
- **XLA GPU's pipeline:**
  - HLO optimization passes;
  - fusion (loop, input and multi-output fusion);
  - "custom calls" into cuBLASLt or cuDNN, with GEMM autotuning;
  - code generation (LLVM → PTX, and the Triton-based emitters for some fusions);
  - command buffers, XLA's CUDA Graphs.
- **`XLA_FLAGS`.** The pipeline toggles autotuning, command buffers and dumps.
  `--xla_dump_to` shows the HLO after optimization.
- **JAX's per-call overhead**: dispatch, `block_until_ready`, the allocator, and preallocation.
- **torchax.** Running an unchanged PyTorch model through JAX/XLA by tracing ATen ops into JAX
  (Stage 5). How it differs from PyTorch/XLA (LazyTensor).
- **`jax_default_matmul_precision`** (`"highest"` for fp32 comparisons).

**Where:** `fusion_lab/models/gpt2_jax.py`, `fusion_lab/models/gpt2_torchax.py`, `scripts/2_fusion_analysis/jax_overhead.py`,
`docs/5_pytorch_through_xla/findings.md`, and the XLA configurations in `fusion_lab/pipeline.py`.

**Self-check**
- Why does XLA launch more kernels than Inductor (16 against 9 per block), yet win out of the
  box?
- What did running the PyTorch model through torchax show about where XLA's results come from:
  the model code, or the compiler?

---

## 9. How the own compiler works

**Concepts** (this is ordinary compiler construction applied to tensor programs):
- **Capture**: `torch.export` → an ATen graph → the project's own IR (`ir.py`). Nodes carry shape,
  dtype, strides and attributes.
- **An interpreter as the oracle.** `ir.interpret` runs the graph with torch ops. Each pass is
  checked numerically against it (`check=True`).
- **Passes** (`passes.py`): dead code elimination, view and alias folding into strides, constant
  handling, and the pattern rewrites (`patterns.py`): matmul epilogues and fused attention.
- **Fusion** (`fusion.py`): grouping pointwise ops and reductions into kernel groups by rules
  (producer–consumer, same iteration space, and reductions as "row" kernels).
- **Code generation** (`codegen.py`): CUDA C templates for pointwise, row and attention
  kernels, and dtype handling (`CTYPE` and `PTYPE`, bf16 load and store).
- **Runtime** (`runtime.py`):
  - buffer planning (which intermediates materialize);
  - NVRTC compilation;
  - a step list of generated kernels, `torch.mm`/`addmm` library calls, and TK plans.
- **Compiler options and flags** (`options.py`), the toggles the Stage 6 ablation turns on and
  off.
- **Backends**: `backend="cuda"` (CUDA C) and `backend="tk"` (ThunderKittens for GEMMs and
  attention).

**Where:** `fusion_lab/compiler/*`, `docs/4_own_compiler/own_compiler.md`,
`scripts/4_own_compiler/check_own_compiler.py`.

**Self-check**
- Trace one GPT-2 MLP (`fc` → GELU → `proj` → residual) through capture, passes, fusion and
  codegen. Which kernels and library calls come out?
- Why does the compiler call `torch.mm` for matmuls instead of generating them?
- How do strides let the attention kernel read q, k and v straight out of the packed qkv buffer?

---

## 10. Benchmarking and profiling methodology, and the metrics

**Methodology**
- **Warmup, synchronization and timing.** Warm up first, synchronize, and time with CUDA events
  or wall clock. Report the median, not the mean. Variance, outliers and repeat counts matter.
- **Measure compile time separately.** First-call time comes from cold caches.
- **Fixed shapes**: 1×128 for the latency-bound case and 4×512 for the throughput-bound case.
  Plus the "block" scope (one transformer block) and the "model" scope (the full model).
- **Profilers:**
  - **CUPTI through `torch.profiler`**: kernel names, counts and a timeline. Used because
    Nsight Systems shows no GPU trace under WSL2.
  - **Nsight Compute (`ncu`)**: per-kernel hardware counters. It serializes kernels and
    replays them, so it gives kernel time without launch gaps.
- **Where launches are counted.** CUPTI misses the first launches, so the pipeline counts the
  last of 3 marked calls.

**Metrics gathered and analyzed**

| metric | what it is | tool | where reported |
|---|---|---|---|
| latency, median ms | wall time per forward call, after warmup | `bench.py` (CUDA events) | report "Latency", summary |
| compile time, s | first call, including compilation (cold caches) | `bench.py` | report and summary |
| kernels per call | number of GPU kernels per forward | CUPTI | report, kernel map |
| speedup vs eager | eager + TunableOp latency / implementation latency | derived | summary charts |
| kernel time per kernel | `gpu__time_duration.sum` | ncu | `kernel_profile.md`, reports |
| DRAM read / write MB | `dram__bytes_read.sum`, `dram__bytes_write.sum` | ncu | per kernel and per block |
| matmul vs "other" time | kernel time split by category (`pipeline.classify`) | ncu | "One block: matmuls vs everything else" |
| tensor-core utilization % | `sm__pipe_tensor_op_{gmma,hmma}_cycles_active` | ncu (Hopper only) | short report |
| busy / gaps / outside ms | kernel time, GPU idle between kernels, wall time before the first and after the last kernel | CUPTI timeline | `timeline.md` |
| mean gap µs | the average idle time between consecutive kernels | CUPTI timeline | `timeline.md` |
| JAX per-call overhead | a sweep of dispatch cost against output size | `jax_overhead.py` | `timeline.md`, "Open question" |
| accuracy: max abs diff | max \|logits − Hugging Face logits\| | `check_compilers.py` | report "Accuracy" |
| argmax agreement | share of positions where the predicted token matches | `check_compilers.py` | report "Accuracy" |
| predicted vs measured ms | the cost model's estimate against the measurement, per configuration | `estimate.py`, `ablation.py` | `6_guided_optimization/findings.md` |
| Shapley value per toggle | each optimization's average marginal contribution | `ablation.py` | Stage 6 findings, summary |
| TK vs cuBLAS / SDPA µs, TFLOP/s | kernel microbenchmarks | `check_tk.py` | short report (H100) |

**Where:** `fusion_lab/bench.py`, `scripts/1_baseline/bench.py`, `scripts/2_fusion_analysis/profile_kernels.py`,
`scripts/2_fusion_analysis/timeline.py`, `fusion_lab/pipeline.py` (`summarize`, `classify`),
`docs/2_fusion_analysis/kernel_profile.md`, `docs/2_fusion_analysis/timeline.md`.

**Self-check**
- Why can the ncu kernel-time sum be lower than the measured latency? Which timeline metric
  explains the difference?
- Why use the median? Why disable the compiler caches?
- Busy ms is almost equal to wall ms for XLA at 4×512. What does that say about launch overhead
  at that shape?

---

## 11. Numerical precision: fp32, TF32, bf16, tolerances

**Concepts**
- **Floating-point formats**: fp32, TF32 (tensor-core fp32 with a 10-bit mantissa), fp16, bf16
  (8-bit exponent, 7-bit mantissa), and fp8. What the ulp (unit in the last place) is at a given
  magnitude.
- **Accumulation precision.** Accumulating in fp32 inside bf16 matmuls. Non-associativity, which
  explains why implementations differ in the last bits.
- **Rounding**: round to nearest even when converting fp32 to bf16.
- **Tolerances.** Absolute (1e-3 in fp32) versus relative. The bf16 bound used here is "at most
  2 × eager bf16's own error against fp32", because errors grow with depth (SmolLM2's 30
  layers).
- **Disabling TF32** (`allow_tf32 = False`) and `jax_default_matmul_precision="highest"` so the
  fp32 comparisons are honest.
- **Fast-math approximations** (`tanh.approx`, `__expf`) and their error.

**Where:** `fusion_lab/precision.py`, `scripts/1_baseline/check_compilers.py`, and the
"Precision" section of `docs/7_thunderkittens/design.md`.

**Self-check**
- What is one bf16 ulp at 128?
- Why is a fixed absolute tolerance meaningless in bf16 for these models?

---

## 12. Cost models and attribution: roofline, Shapley values

**Concepts**
- **An analytical cost model.** Predicts a configuration's time from one profile: kernel times
  from bytes and FLOPs (roofline-like), plus launch cost from the timeline.
- **Ablation**: turn optimizations (toggles) on and off and measure every combination (2⁷ = 128
  configurations, plus extras).
- **Shapley values.** A fair attribution of the total gain to each toggle, averaged over every
  order of enabling them. Interactions between toggles are why "one at a time" credit is
  misleading.
- **Order curves**: the measured gain when toggles are enabled in a given order. Covers
  greedy-by-prediction versus the measured best.
- **Rank correlation**: does the model rank the toggles right, even where its absolute numbers
  are off?

**Where:** `fusion_lab/estimate.py`, `fusion_lab/ablation.py`, `scripts/6_guided_optimization/*`,
`docs/6_guided_optimization/plan.md` and `docs/6_guided_optimization/findings.md`.

**Self-check**
- Compute the Shapley values of 2 toggles from the 4 measured configurations.
- Why were the kernel-internal flags invisible to the cost model?

---

## 13. Hopper and ThunderKittens

**Concepts**
- **What's new on Hopper (sm_90 / sm_90a):**
  - **wgmma**: warpgroup-level asynchronous matrix multiply, 4 warps together.
  - **TMA (Tensor Memory Accelerator)**: asynchronous bulk tile copies between global and shared
    memory, described by a tensor map (a descriptor).
  - **Thread-block clusters and distributed shared memory**, at a basic level.
  - **mbarriers**: asynchronous transaction barriers.
  - `sm_90a`: the architecture-specific features, which run only on H100 or H200.
- **Warp specialization and producer/consumer pipelines.** Producer warps issue TMA loads into
  a multi-stage ring buffer; consumer warpgroups run wgmma. This is the "lcf" (load–compute–
  finish) template.
- **Register-level epilogues**: applying bias and GELU to the accumulator before the store.
- **ThunderKittens' abstractions**:
  - tiles in registers (`rt`) and in shared memory (`st`);
  - global layouts (`gl`, 4-D: batch, depth, rows, cols);
  - warp and warpgroup operations;
  - the `kittens::prototype::lcf` template.
- **The tile constraints and coverage.** M % 128, K % 64 and N % {64, 128, 192}. Why GPT-2's
  50257-wide vocabulary projection stays on cuBLAS.
- **Building for a GPU you don't have**: cross-compiling with `nvcc`, static runtimes, glibc
  requirements, and rebuilding on the target.
- **ncu tensor-core metrics** on Hopper: the gmma and hmma pipe utilization.

**Where:** `fusion_lab/compiler/tk/kernels.cu`, `fusion_lab/compiler/tk/__init__.py`,
`scripts/7_thunderkittens/*`, `docs/7_thunderkittens/design.md`. ThunderKittens' own
`kernels/flux/flux_gelu.cu` and `kernels/attention/mha_h100/mha_h100.cu`.

**Self-check**
- Draw the GEMM pipeline: who loads what, into which stage, and who waits on which barrier.
- Why does the TK backend need bf16?
- How is the tile width chosen so that at least 132 CTAs keep all 132 SMs busy?

---

## 14. Engineering around it: reproducible pipeline, cloud GPUs

**Concepts**
- **A reproducible experiment pipeline.** Trials as subprocesses, resumable runs, provenance
  (the git commit per trial), raw outputs → intermediate report → generated report, and every
  number traceable to a file.
- **Configurations versus implementations.** An implementation is a way to run the model; a
  configuration is its settings (BLAS library, TunableOp, XLA flags).
- **Profiles**: full (everything) or short (best configurations only, for rented GPUs).
- **Python packaging with `uv`**: pinned dependencies and CUDA wheels (`nvidia-*` pip packages).
- **Cloud GPUs on GCP**:
  - Spot VMs and preemption;
  - quotas, A3 machines and Deep Learning VM images;
  - shipping code as a git bundle;
  - a maximum run duration as a cost guard;
  - the Billing Catalog API for prices.
- **WSL2 specifics**: GPU passthrough, no Nsight Systems GPU trace, `/usr/lib/wsl/lib`, and a
  `/tmp` in RAM.

**Where:** `fusion_lab/pipeline.py`, `scripts/3_pipeline/*`, `docs/3_pipeline/pipeline.md`,
`scripts/remote/gcp_h100.sh`, `scripts/remote/gcp_prices.py`.

**Self-check**
- Starting from a number in `docs/report/gtx-1660-ti/gpt2.md`, find the raw trial file and the
  command that produced it.

---

## Suggested reading order and sources

1. Modules 1 and 2. Sources: the "Attention Is All You Need" and GPT-2 papers; Horace He's
   "Making Deep Learning Go Brrrr From First Principles" (compute, memory and overhead bound);
   NVIDIA's CUDA C++ Programming Guide (the hardware chapters).
2. Modules 3, 4 and 5. Sources: the CUDA Programming Guide and Best Practices Guide; Simon
   Boehm's "How to Optimize a CUDA Matmul Kernel"; the cuBLASLt docs (epilogues, heuristics);
   PyTorch's TunableOp README.
3. Module 6: the FlashAttention 1, 2 and 3 papers, and the "Online normalizer calculation for
   softmax" paper.
4. Modules 7 and 8:
   - for PyTorch, the PyTorch 2 paper (ASPLOS 2024) and the TorchInductor design posts on
     dev-discuss.pytorch.org, plus the Triton tutorials;
   - for JAX, the docs ("How JAX primitives work", jit), the XLA GPU architecture docs on
     openxla.org, and the torchax README.
5. Module 9: this repo's `docs/4_own_compiler/own_compiler.md`, then the code in pipeline order.
6. Modules 10, 11 and 12: the Nsight Compute docs (metrics, roofline); "What Every Computer
   Scientist Should Know About Floating-Point Arithmetic"; the bf16 format; any introduction to
   Shapley values.
7. Module 13: the NVIDIA Hopper architecture whitepaper; the CUTLASS docs on wgmma and TMA;
   the ThunderKittens paper and repo; the FlashAttention-3 paper (again, for warp
   specialization).
8. Module 14: this repo's `docs/3_pipeline/pipeline.md` and the header of
   `scripts/remote/gcp_h100.sh`.

Finally, read `docs/conclusions.md`. Every claim in it should now be explainable from these
modules.
