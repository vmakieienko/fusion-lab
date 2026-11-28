# Reproducible pipeline: from a clean checkout to the comparison report

Every number in the docs comes from two scripts. Neither needs an agent or manual steps.

```bash
uv sync
uv run scripts/3_pipeline/collect.py --impl eager      # intermediate report per implementation
uv run scripts/3_pipeline/collect.py --impl inductor
uv run scripts/3_pipeline/collect.py --impl xla
uv run scripts/3_pipeline/collect.py --impl own
uv run scripts/3_pipeline/report.py                    # comparison report: docs/report/<machine>.md
```

`report.py` on its own also works: it runs `collect.py` first for any implementation that has
no intermediate report yet.

## Requirements

The same as the [README](../../README.md#requirements). The per-kernel profile also needs
Nsight Compute (`ncu` on `PATH`, in `$NCU`, or under `/opt/nvidia/nsight-compute/`) and access
to the GPU performance counters. Without these, the `ncu_*` trials fail, the other trials still
run, and the report leaves out the per-kernel sections.

## What gets measured

An **implementation** is one way to run the model: `eager`, `inductor`, `xla` or `own`. Each one has
several **configurations**, and a **trial** runs one Stage 1 or Stage 2 script for one
configuration in a fresh process. The full list is in `fusion_lab/pipeline.py` (`CONFIGS`,
`trials()`); `collect.py --list` prints it.

| trial | script | what it measures |
|---|---|---|
| `accuracy` | `1_baseline/check_compilers.py` | logits vs Hugging Face, full model, 4×128 |
| `bench_<config>` | `1_baseline/bench.py` | compile time, latency, kernel count; block and full model at 1×128, 8×128, 1×512, 4×512 (the slow configurations: full model at 4×512 only) |
| `ncu_<config>` | `2_fusion_analysis/profile_kernels.py` | per-kernel time and DRAM traffic for one block at 4×512 (Nsight Compute) |
| `timeline_<config>_<scope>` | `2_fusion_analysis/timeline.py` | GPU busy time, gaps and time outside kernels per call, 4×512 |
| `kernels_block_<shape>` | `2_fusion_analysis/dump_kernels.py` | kernel → model operation map (inductor, xla, own) |
| `jax_overhead` | `2_fusion_analysis/jax_overhead.py` | JAX per-call cost vs output size and allocator (xla) |

Configurations:

| implementation | configurations |
|---|---|
| eager | `default`, `cublaslt`, `tunableop` |
| inductor | `default`, `cublaslt`, `tunableop`, `tunableop64`, `autotune` (slow), `autotune_cublaslt` (slow) |
| xla | `default`, `no_autotune` (`--xla_gpu_autotune_level=0`), `no_cmdbuf` (`--xla_gpu_enable_command_buffer=`) |

Each trial runs with Inductor's caches disabled (cold compiles), XLA preallocation off, and
`XLA_FLAGS` set only to what its configuration specifies.

## Outputs

```
results/<machine>/                 machine = slug of the GPU name, e.g. gtx-1660-ti
  machine.json                     GPU, driver, CPU, OS, package versions
  <impl>.json                      intermediate report: everything below, parsed and summarized
  <impl>.md                        the same as readable tables
  raw/<impl>/
    trials.json                    per trial: status, duration, finish time, code commit, command
    accuracy.json, bench_*.json, ncu_*.csv, timeline_*.json, kernels_*.json, jax_overhead.json
    dumps/                         HLO and Inductor code (git-ignored)
    logs/                          stdout/stderr of each trial (git-ignored)
docs/report/<machine>.md           comparison report built from the <impl>.json files
```

Results for each machine go in their own folder, so a run on a different GPU adds a new
report and leaves the existing ones in place.

## Re-running parts

```bash
collect.py --impl inductor --quick              # skip the two forced-autotune trials (~4 min each)
collect.py --impl inductor --only 'ncu_*'       # re-run matching trials
collect.py --impl xla --force                   # re-run every trial
collect.py --impl xla --summarize-only          # rebuild xla.json/.md from raw outputs
report.py --collect none                        # rebuild the report only
report.py --collect inductor                    # finish missing inductor trials, then rebuild
report.py --collect all --force                 # everything from scratch (about 25 minutes)
```

`collect.py` skips trials that already have output. A failed trial is logged and recorded in
`trials.json`, the remaining trials still run, and `collect.py` exits with status 1. Run it
again to retry only the failed trials.

## Adding an implementation

Stage 4's compiler joins the comparison the same way: add a contestant to `fusion_lab/bench.py`,
add an entry to `IMPLS`, `IMPL_LABELS` and `CONFIGS` in `fusion_lab/pipeline.py`, and run
`collect.py --impl <name>` followed by `report.py`.
