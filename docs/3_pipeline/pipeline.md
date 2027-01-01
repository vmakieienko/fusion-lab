# Reproducible pipeline: from a clean checkout to the comparison reports

Every number in the docs comes from two scripts. Neither needs an agent or manual steps.

```bash
uv sync
uv run scripts/3_pipeline/report.py        # collect whatever is missing, then build every report
```

`report.py` runs `collect.py` for every model and implementation that has no intermediate
report yet, then builds the reports. The same, step by step:

```bash
uv run scripts/3_pipeline/collect.py --model gpt2 --impl eager     # one model, one implementation
uv run scripts/3_pipeline/collect.py --model gpt2 --impl inductor
# ... every implementation of every model, see the tables below
uv run scripts/3_pipeline/report.py --collect none                 # build the reports only
```

To run it on a rented H100 instead of the local GPU, see [Remote runs](#remote-runs).

## Requirements

The same as the [README](../../README.md#requirements). The per-kernel profile also needs
Nsight Compute (`ncu` on `PATH`, in `$NCU`, or under `/opt/nvidia/nsight-compute/`) and access
to the GPU performance counters. Without these, the `ncu_*` trials fail, the other trials still
run, and the report leaves out the per-kernel sections. The Stage 6 calibration profiles
(`steps_*`) use `ncu` too.

## What gets measured

A **model** is one of the networks in `fusion_lab/models/`. An **implementation** is one way to
run it. Each implementation has several **configurations**, and a **trial** runs one script for
one configuration in a fresh process. Everything is defined in `fusion_lab/pipeline.py`
(`MODELS`, `IMPLS`, `CONFIGS`, `trials()`); `collect.py --model <m> --impl <i> --list` prints
the trials.

Models:

| model | what | implementations |
|---|---|---|
| `gpt2` | GPT-2 small (124M) | eager, inductor, xla, own, torchax |
| `smollm2` | SmolLM2-135M (Llama architecture) | eager, inductor, own, torchax |
| `bert` | BERT-base (110M, MLM head) | eager, inductor, own, torchax |

`xla` is the hand-written JAX port, which exists for GPT-2 only. `torchax` runs the unchanged
PyTorch model through XLA, for every model; where there is no JAX port it is the XLA entry in
the comparisons.

Trials:

| trial | script | what it measures |
|---|---|---|
| `accuracy` | `1_baseline/check_compilers.py` | logits vs Hugging Face, full model, 4×128 |
| `bench_<config>` | `1_baseline/bench.py` | compile time, latency, kernel count; block and full model at 1×128, 8×128, 1×512, 4×512 (some configurations: full model at 4×512 only) |
| `ncu_<config>` | `2_fusion_analysis/profile_kernels.py` | per-kernel time and DRAM traffic for one block at 4×512 (Nsight Compute) |
| `timeline_<config>_<scope>` | `2_fusion_analysis/timeline.py` | GPU busy time, gaps and time outside kernels per call, block and model, 4×512 |
| `kernels_block_<shape>` | `2_fusion_analysis/dump_kernels.py` | kernel → model operation map, 1×128 and 4×512 (inductor, xla, own, torchax) |
| `jax_overhead` | `2_fusion_analysis/jax_overhead.py` | JAX per-call cost vs output size and allocator (xla, GPT-2 only) |
| `steps_none`, `steps_all` | `6_guided_optimization/profile_steps.py` | per-step profile of the own compiler with every optimization off / on: the cost model's calibration (own) |
| `estimate` | `6_guided_optimization/estimate.py` | predicted gain of every ablation configuration, made before measuring them (own) |
| `ablation` | `6_guided_optimization/ablation.py` | every combination of the own compiler's optimizations, measured (own, slow) |

Configurations:

| implementation | configurations |
|---|---|
| eager | `default`, `cublaslt`, `tunableop` |
| inductor | `default`, `cublaslt`, `tunableop`, `tunableop64`, `autotune` (slow), `autotune_cublaslt` (slow) |
| xla | `default`, `no_autotune` (`--xla_gpu_autotune_level=0`), `no_cmdbuf` (`--xla_gpu_enable_command_buffer=`) |
| own | `default` (all optimizations), `cublaslt`, `tunableop` |
| torchax | `default`, `no_autotune` (`--xla_gpu_autotune_level=0`) |

`cublaslt` routes PyTorch's matmuls through cuBLASLt; `tunableop` additionally times 8
cuBLASLt candidates per matmul shape (PyTorch TunableOp), `tunableop64` times 64. `autotune` is
Inductor's max-autotune with the check that skips GEMM autotuning on GPUs with fewer than 68 SMs
bypassed.

Each trial runs with Inductor's caches disabled (cold compiles), XLA preallocation off,
`XLA_FLAGS` set only to what its configuration specifies, and compiler scratch files in
`~/.cache/fusion-lab/` (emptied at the start of each `collect.py` run) instead of `/tmp`.

How long it takes, GPT-2 on the GTX 1660 Ti: eager about 5 min, inductor about 18 min (9 of them
the two forced-autotune trials), xla about 5 min, torchax about 4 min, own about 43 min (35 of
them the ablation). Per-trial times are in `raw/<impl>/trials.json`.

## Outputs

```
results/<machine>/                 machine = slug of the GPU name, e.g. gtx-1660-ti
  machine.json                     GPU, driver, CPU, OS, package versions
  <model>/
    <impl>.json                    intermediate report: everything below, parsed and summarized
    <impl>.md                      the same as readable tables
    raw/<impl>/
      trials.json                  per trial: status, seconds, finish time, code commit, command
      accuracy.json, bench_*.json, ncu_*.csv, timeline_*.json, kernels_*.json,
      jax_overhead.json, steps_*.csv, estimate.json, ablation.json
      dumps/                       HLO and Inductor code (git-ignored)
      logs/                        stdout/stderr of each trial (git-ignored)
docs/report/<machine>/
  <model>.md                       comparison report for one model, built from its <impl>.json files
  summary.md                       all models side by side
  img/                             charts of the guided-optimization section
```

Results for each machine go in their own folder, so a run on a different GPU adds new reports
and leaves the existing ones in place.

## Re-running parts

```bash
collect.py --model gpt2 --impl inductor --quick           # skip the slow trials (forced autotuning, ablation)
collect.py --model gpt2 --impl inductor --only 'ncu_*'    # re-run matching trials
collect.py --model gpt2 --impl xla --force                # re-run every trial
collect.py --model gpt2 --impl xla --summarize-only       # rebuild xla.json/.md from raw outputs
report.py --collect none                                  # rebuild the reports only
report.py --model bert --collect own                      # finish missing own trials for BERT, then rebuild
report.py --collect all --force                           # everything from scratch
report.py --quick                                         # pass --quick to collect.py
```

`collect.py` skips trials that already have output. A failed trial is logged and recorded in
`trials.json`, the remaining trials still run, and `collect.py` exits with status 1. A failed
trial stays skipped on the next run; `--retry-failed` runs the failed ones again. Every trial runs
in its own process group with a timeout (`FUSION_LAB_TRIAL_TIMEOUT`, default 2 h): a hung trial is
killed with its children and recorded as failed. `--same-commit` (what remote runs use) counts an
earlier trial only if the same clean commit ran it, and writes `raw/<impl>/run.json`;
`check_fresh.py` then proves every trial of the run was measured by that commit.

## Remote runs

`scripts/remote/gcp_h100.sh` runs the same pipeline on a Google Cloud Spot VM with one H100
(`a3-highgpu-1g`) and copies `results/<machine>/` and `docs/report/<machine>/` back into the
local checkout. It needs `gcloud` logged in, a default project and Spot H100 quota; the options
and subcommands are in the script's header.

```bash
uv run scripts/7_thunderkittens/build_tk.py        # prebuild the ThunderKittens library (shipped)
MODELS=gpt2 scripts/remote/gcp_h100.sh             # a first run on one model
scripts/remote/gcp_h100.sh                         # every model; the VM is deleted at the end
PROFILE=full DTYPE=fp32 scripts/remote/gcp_h100.sh # the full GTX-style pipeline instead (hours)
```

By default a remote run uses the short profile in bf16 (`collect.py --profile short`, every
implementation in its best configuration, own + TK included on Hopper) and writes one report,
`docs/report/<machine>-bf16/summary.md`; see [Stage 7](../7_thunderkittens/design.md#the-h100-run).

`scripts/remote/gcp_prices.py` (standalone, standard library only) lists the hourly
list price of the machine per zone, Spot and on-demand, from the Cloud Billing Catalog API
(it enables that API in the project if needed); without `REGIONS` set, `up` tries
the European zones cheapest first.

It ships the committed HEAD, not uncommitted changes. Results collected earlier for the same
machine are shipped back too, so after a Spot preemption a second run picks up where the first
one stopped: `collect.py --same-commit` skips only the trials this commit finished. Trials of any
other commit, such as the committed results of an earlier session, are measured again (H100
session 2 skipped every trial as "done" from session 1's committed results), and `check_fresh.py`
fails the run if one was not. `FRESH=1` starts from nothing (no results shipped, the VM's copy
removed). The docker rehearsal keeps the committed results of the local GPU in its clone, so it
tests exactly this.

The VM is created with a maximum run duration (`MAX_RUN`, default 4 h) after which Google deletes
it, in case the local script dies before it can. `up` deletes a VM it could not set up (also on
Ctrl-C), records the zone before each create, refuses to create while a VM of the same name
exists, and `down` confirms the deletion. A paid `up` refuses uncommitted changes and rehearsal
settings. Every remote command is bounded (ssh connect and keep-alive timeouts, a per-command
limit, a per-collect limit on the VM). Exit status of `run` and `up`: 0 ok; 1 `run`: some trials
failed (only that: any other error once a VM exists, an abort included, is 3, or 2 if the VM is
gone), `up`: the create failed not for capacity (quota, permission, image, flags: retrying cannot
help); 2 VM lost or unreachable; 3 setup or preflight broken (needs a fix); 4 GPU dead (reset and
resume); 5 no capacity (only a stockout or an unfulfilled Flex-start request counts). A second
Ctrl-C or TERM never cuts a deletion short. After a dropped connection the fetch and the GPU probe
wait for the collect still running on the VM (its step lock); a fetch replaces `results/<machine>`
as a whole, and a trial's output counts only if the trial is ok in `trials.json`.

The failure handling is tested without a cloud or a GPU: `uv run pytest tests/remote`
(stubbed `gcloud`: setup failures delete the VM, Ctrl-C during a create withdraws it, an
unreachable VM is given up on in bounded time, a dead GPU is exit 4, failed shipping or fetching
fails the run, `FRESH=1` ships nothing, committed results are measured again).

### The session image

The GPU VM boots our own image, the newest of family `fusion-lab-h100`, so nothing is installed
while the H100 is billed. It is baked on a cheap CPU-only Spot VM (a few cents; storing it costs
about $0.05 per GB-month):

```bash
scripts/h100_session.sh image      # in volta-proved-kernels: fusion-lab's `gcp_h100.sh image bake` plus its toolchains
scripts/remote/gcp_h100.sh image   # which image `up` boots
```

The bake starts from the newest Deep Learning VM image (Google's guest software and gVNIC driver
stay) and adds: NVIDIA driver 620.70.10 (CUDA 13.5's), with the pinned gcp kernel
(`KERNEL_PIN`) whose prebuilt open modules match it, both held; unattended-upgrades purged and the
apt timers masked; the apt packages, uv (`UV_VERSION`) and the venv's packages (in the uv cache);
volta-proved-kernels' CUDA 13.5 env (nvcc, ncu, CUPTI; micromamba pinned, the env's full explicit
lock recorded) and NVBit tracer. Code is not baked: it is shipped at session time, and the bake
refuses uncommitted changes. The pipeline's own ncu trials use the env's pinned Nsight Compute
(the manifest's `ncu_path`), not the image's CUDA 12.9 one.
`/etc/fusion-lab-image.txt` lists what is in the image and the commits that built it. Logs of
every step land in `build/image/<image>/`.

On this image, setup installs nothing. It runs `vm_guest.sh imagecheck` instead (driver module,
libraries and packages all 620.70.10, kernel unchanged, nvidia-smi on the GPU, nvcc builds an
sm_90a kernel, ncu runs), and volta-proved-kernels checks the CUDA env against `env/cuda.txt`.
A mismatch stops the session before any GPU work.

Rebake after changing any of these:

- `NVIDIA_DRIVER`, `KERNEL_PIN`, `UV_VERSION` or `APT_PACKAGES` in `gcp_h100.sh`;
- `env/cuda.txt`, `MICROMAMBA_VERSION`, `NVBIT_VERSION` or `ACCELSIM_COMMIT` in volta-proved-kernels;
- the fusion-lab dependencies, if you don't want them downloaded at session time. A changed
  lock still works: `uv sync` downloads whatever the cache lacks.

After a bake, run the cpucheck and the docker rehearsal again: their stamps name the image.
`IMAGE_SOURCE=dlvm` boots the plain Deep Learning VM image and installs everything at boot, as
before.

## Adding an implementation or a model

An implementation: add a contestant to `fusion_lab/bench.py`, add an entry to `IMPLS`,
`IMPL_LABELS` and `CONFIGS` in `fusion_lab/pipeline.py`, and run `collect.py --impl <name>` for
each model, followed by `report.py`.

A model: add a `ModelSpec` to `fusion_lab/models/__init__.py` (PyTorch module, Hugging Face
reference, block accessor, block matmuls) and add its name to `MODELS` in
`fusion_lab/pipeline.py`. Then `report.py` collects it.
