"""Stage 3, reproducible pipeline: what to measure per implementation, and how to summarize it.

An *implementation* is one way of running the model: `eager` (PyTorch eager), `inductor`
(torch.compile), `xla` (jax.jit), `own` (the own compiler), `torchax` (the PyTorch model through
XLA) and, on Hopper GPUs only, `own_tk` (the own compiler with ThunderKittens kernels, Stage 7). Each has *configurations* (matmul library, TunableOp,
autotuning, XLA flags). A *trial* is one run of one Stage 1/2 script for one configuration,
in its own process, writing one raw output file.

Two axes: the *model* (fusion_lab/models: gpt2, smollm2, bert) and the implementation.
Layout, per machine (slug of the GPU name, e.g. `gtx-1660-ti`):

  results/<machine>/machine.json                 GPU, driver, OS, package versions
  results/<machine>/<model>/raw/<impl>/...       raw output of every trial, plus trials.json (status)
  results/<machine>/<model>/<impl>.json          intermediate report, machine-readable
  results/<machine>/<model>/<impl>.md            the same, readable
  docs/report/<machine>/<model>.md               comparison report per model (scripts/3_pipeline/report.py)
  docs/report/<machine>/summary.md               all models side by side, with charts

Two run settings, recorded in machine.json:
  precision  FUSION_LAB_DTYPE=fp32 (default) | bf16 (fusion_lab/precision.py). A bf16 run goes to
             results/<machine>-bf16/, so it never mixes with fp32 results of the same GPU.
  profile    "full" (default): every configuration and analysis trial below. "short": per
             implementation only its best configurations (all optimizations on, TunableOp for
             PyTorch's matmuls; Config.short) at SHORT_SHAPES, plus accuracy, one ncu block profile and the
             model timeline; no kernel dumps, no Stage 6. For runs on rented GPUs (the H100).

Used by scripts/3_pipeline/collect.py and scripts/3_pipeline/report.py. Nothing here imports
torch or jax: every measurement runs in a child process.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"
REPORTS = ROOT / "docs" / "report"

SHAPES = ["1x128", "8x128", "1x512", "4x512"]
PROFILE_SHAPE = "4x512"          # shape for ncu, timeline and the configuration comparison
KERNEL_MAP_SHAPES = ["1x128", "4x512"]
SHORT_SHAPES = ["1x128", "4x512"]
IMPLS = ("eager", "inductor", "xla", "own", "own_tk", "torchax")
MODELS = ("gpt2", "smollm2", "bert")
PROFILES = ("full", "short")


def tk_gpu() -> bool:
    """Is this a Hopper GPU (sm_90), where the ThunderKittens backend runs? FUSION_LAB_TK=1 forces it."""
    import os
    if os.environ.get("FUSION_LAB_TK") == "1":
        return True
    cap = _nvidia_smi("compute_cap")
    return bool(cap) and cap[0].startswith("9.")


def triton_bf16() -> bool:
    """Triton (Inductor) generates bf16 only from sm_80 (Ampere) on."""
    cap = _nvidia_smi("compute_cap")
    return not cap or float(cap[0]) >= 8.0


def impls(model: str) -> list[str]:
    """Implementations measured for a model: `xla` is the hand-written JAX port (GPT-2 only);
    every model goes through XLA via torchax; `own_tk` needs a Hopper GPU; `inductor` in bf16
    needs sm_80+ (Triton)."""
    from fusion_lab import models, precision
    return [i for i in IMPLS if (i != "xla" or models.get(model).has_jax_port) and (i != "own_tk" or tk_gpu())
            and (i != "inductor" or not precision.BF16 or triton_bf16())]


def xla_impl(model: str) -> str:
    """The implementation that stands for XLA in comparisons."""
    return "xla" if "xla" in impls(model) else "torchax"


def block_matmuls(model: str) -> list[str]:
    from fusion_lab import models
    return list(models.get(model).block_matmuls)
IMPL_LABELS = {"eager": "PyTorch eager", "inductor": "TorchInductor (torch.compile)", "xla": "XLA (jax.jit)",
               "own": "own compiler (fusion_lab.compiler)",
               "own_tk": "own compiler + ThunderKittens (TK GEMMs and attention)",
               "torchax": "XLA via torchax (unchanged PyTorch model)"}

# Matmuls of one transformer block, in launch order (same order for every implementation).
BLOCK_MATMULS = ["qkv", "q·kᵀ", "att·v", "attn proj", "mlp fc", "mlp proj"]

TUNABLEOP = ["--torch-blas", "cublaslt", "--torch-tunableop", "8"]


@dataclass
class Config:
    name: str
    label: str                 # short, used in charts
    contestant: str            # contestant name in fusion_lab.bench
    what: str                  # what this configuration changes
    torch_args: list[str] = field(default_factory=list)
    xla_flags: str = ""
    bench: str = "all"         # "all": both scopes x SHAPES; "model": full model at PROFILE_SHAPE only
    ncu: bool = False
    timeline: bool = False
    slow: bool = False         # skipped by collect.py --quick
    short: bool = False        # the implementation's configuration in the short profile


CONFIGS: dict[str, list[Config]] = {
    "eager": [
        Config("default", "eager", "torch_eager", "no compiler; PyTorch's default matmul library (cuBLAS), heuristic algorithm",
               ncu=True, timeline=True),
        Config("cublaslt", "eager cuBLASLt", "torch_eager", "matmuls through cuBLASLt, heuristic algorithm",
               ["--torch-blas", "cublaslt"]),
        Config("tunableop", "eager TunableOp", "torch_eager", "cuBLASLt with TunableOp: 8 candidates timed per matmul shape",
               TUNABLEOP, ncu=True, timeline=True, short=True),
    ],
    "inductor": [
        Config("default", "Inductor", "torch_compile", "torch.compile defaults: cuBLAS, heuristic algorithm, no GEMM autotuning on <68 SMs",
               ncu=True, timeline=True),
        Config("cublaslt", "Inductor cuBLASLt", "torch_compile", "matmuls through cuBLASLt, heuristic algorithm",
               ["--torch-blas", "cublaslt"]),
        Config("tunableop", "Inductor TunableOp", "torch_compile", "cuBLASLt with TunableOp: 8 candidates timed per matmul shape",
               TUNABLEOP, ncu=True, timeline=True, short=True),
        Config("cudagraphs", "Inductor CUDA Graphs", "torch_compile_cudagraphs",
               "mode=\"reduce-overhead\": CUDA Graphs (one replay per call), cuBLASLt with TunableOp",
               TUNABLEOP, ncu=True, timeline=True, short=True),
        Config("tunableop64", "Inductor TunableOp-64", "torch_compile", "TunableOp with 64 candidates per shape",
               ["--torch-blas", "cublaslt", "--torch-tunableop", "64"], bench="model"),
        Config("autotune", "Inductor autotune", "torch_compile_autotune",
               "max-autotune-no-cudagraphs with the 68-SM check bypassed: Triton templates vs cuBLAS",
               bench="model", slow=True),
        Config("autotune_cublaslt", "Inductor autotune cuBLASLt", "torch_compile_autotune",
               "forced max-autotune, extern matmul through cuBLASLt", ["--torch-blas", "cublaslt"],
               bench="model", slow=True),
    ],
    "xla": [
        Config("default", "XLA", "jax_jit", "jax.jit defaults: cuBLASLt with compile-time algorithm autotuning, command buffers",
               ncu=True, timeline=True, short=True),
        Config("no_autotune", "XLA no-autotune", "jax_jit", "--xla_gpu_autotune_level=0: cuBLASLt, heuristic algorithm",
               xla_flags="--xla_gpu_autotune_level=0", ncu=True),
        Config("no_cmdbuf", "XLA no-cmdbuf", "jax_jit", "--xla_gpu_enable_command_buffer= : no CUDA graphs, one launch per kernel",
               xla_flags="--xla_gpu_enable_command_buffer=", timeline=True),
    ],
    "own": [
        Config("default", "own", "own_compile", "own compiler, all optimizations; matmuls through torch.mm/bmm/addmm with PyTorch's default library (cuBLAS, cuBLASLt for addmm)",
               ncu=True, timeline=True),
        Config("cublaslt", "own cuBLASLt", "own_compile", "matmuls through cuBLASLt, heuristic algorithm",
               ["--torch-blas", "cublaslt"]),
        Config("tunableop", "own TunableOp", "own_compile", "cuBLASLt with TunableOp: 8 candidates timed per matmul shape",
               TUNABLEOP, ncu=True, timeline=True, short=True),
    ],
    "own_tk": [
        Config("tunableop", "own TK", "own_tk", "own compiler, ThunderKittens GEMMs (bias / GELU epilogues) and attention; "
               "matmuls TK can't tile (vocabulary projections) on cuBLASLt with TunableOp", TUNABLEOP,
               ncu=True, timeline=True, short=True),
        Config("tk_attention", "own TK attention", "own_tk_attn", "own compiler, ThunderKittens attention only; "
               "every matmul on cuBLASLt with TunableOp", TUNABLEOP, ncu=True, timeline=True, short=True),
    ],
    "torchax": [
        Config("default", "torchax", "torchax_jit", "the PyTorch model traced through torchax, jax.jit defaults (as XLA)",
               ncu=True, timeline=True, short=True),
        Config("no_autotune", "torchax no-autotune", "torchax_jit", "--xla_gpu_autotune_level=0: cuBLASLt, heuristic algorithm",
               xla_flags="--xla_gpu_autotune_level=0", ncu=True),
    ],
}


def config(impl: str, name: str) -> Config:
    return next(c for c in CONFIGS[impl] if c.name == name)


# ---------------------------------------------------------------------------
# Trials
# ---------------------------------------------------------------------------

@dataclass
class Trial:
    id: str
    script: str                # relative to scripts/
    args: list[str]
    output: str                # relative to raw/<impl>/
    config: str = ""
    xla_flags: str = ""
    slow: bool = False
    autotune_log: bool = False  # keep Inductor's AUTOTUNE tables from the log in <id>_autotune.txt

    def command(self, raw_dir: Path) -> list[str]:
        out = str(raw_dir / self.output)
        return [sys.executable, str(SCRIPTS / self.script), *[a.replace("{out}", out).replace("{raw}", str(raw_dir))
                                                               for a in self.args]]


def trials(impl: str, model: str = "gpt2", profile: str = "full") -> list[Trial]:
    ts = _trials(impl, model) if profile == "full" else _short_trials(impl, model)
    for t in ts:
        if t.id != "jax_overhead":
            t.args = ["--model", model, *t.args]
    return ts


def _trials(impl: str, model: str) -> list[Trial]:
    ts = [Trial("accuracy", "1_baseline/check_compilers.py", ["--impl", impl, "--out", "{out}"], "accuracy.json")]
    for c in CONFIGS[impl]:
        common = dict(config=c.name, xla_flags=c.xla_flags, slow=c.slow)
        scope = ["--scope", "both", "--shapes", *SHAPES] if c.bench == "all" else ["--scope", "model", "--shapes", PROFILE_SHAPE]
        ts.append(Trial(f"bench_{c.name}", "1_baseline/bench.py",
                        [*scope, "--contestants", c.contestant, *c.torch_args, "--out", "{out}"],
                        f"bench_{c.name}.json", autotune_log=c.contestant == "torch_compile_autotune", **common))
        if c.ncu:
            ts.append(Trial(f"ncu_{c.name}", "2_fusion_analysis/profile_kernels.py",
                            ["--scope", "block", "--shape", PROFILE_SHAPE, "--contestants", c.contestant,
                             *c.torch_args, "--out", "{out}"], f"ncu_{c.name}.csv", **common))
        if c.timeline:
            for s in ("block", "model"):
                ts.append(Trial(f"timeline_{c.name}_{s}", "2_fusion_analysis/timeline.py",
                                ["--scope", s, "--shape", PROFILE_SHAPE, "--contestants", c.contestant,
                                 *c.torch_args, "--out", "{out}"], f"timeline_{c.name}_{s}.json", **common))
    if impl in ("inductor", "xla", "own", "torchax"):
        for shape in KERNEL_MAP_SHAPES:
            ts.append(Trial(f"kernels_block_{shape}", "2_fusion_analysis/dump_kernels.py",
                            ["--compiler", impl, "--scope", "block", "--shape", shape,
                             "--out", "{raw}/dumps", "--json", "{out}"], f"kernels_block_{shape}.json"))
    if impl == "xla" and model == "gpt2":
        ts.append(Trial("jax_overhead", "2_fusion_analysis/jax_overhead.py", ["--out", "{out}"], "jax_overhead.json"))
    if impl == "own":
        # Stage 6: calibrate the cost model on the configurations with every toggle off and on,
        # predict every ablation configuration, then measure them all.
        ts.append(Trial("steps_none", "6_guided_optimization/profile_steps.py",
                        ["--options", "none", "--scope", "model", "--shape", PROFILE_SHAPE, "--out", "{out}"],
                        "steps_none.csv"))
        ts.append(Trial("steps_all", "6_guided_optimization/profile_steps.py",
                        ["--options", "all", "--scope", "model", "--shape", PROFILE_SHAPE, *TUNABLEOP, "--out", "{out}"],
                        "steps_all.csv"))
        ts.append(Trial("estimate", "6_guided_optimization/estimate.py",
                        ["--calib-none", "{raw}/steps_none.csv", "--calib-all", "{raw}/steps_all.csv",
                         "--timeline", "{raw}/timeline_default_model.json", "--shape", PROFILE_SHAPE, "--out", "{out}"],
                        "estimate.json"))
        ts.append(Trial("ablation", "6_guided_optimization/ablation.py",
                        ["--shape", PROFILE_SHAPE, "--out", "{out}"], "ablation.json", slow=True))
    return ts


def _short_trials(impl: str, model: str) -> list[Trial]:
    """The short profile: accuracy, then the best configuration only (see module docstring)."""
    ts = [Trial("accuracy", "1_baseline/check_compilers.py", ["--impl", impl, "--out", "{out}"], "accuracy.json")]
    for c in CONFIGS[impl]:
        if not c.short:
            continue
        common = dict(config=c.name, xla_flags=c.xla_flags)
        ts.append(Trial(f"bench_{c.name}", "1_baseline/bench.py",
                        ["--scope", "both", "--shapes", *SHORT_SHAPES, "--contestants", c.contestant, *c.torch_args,
                         "--out", "{out}"], f"bench_{c.name}.json", **common))
        ts.append(Trial(f"ncu_{c.name}", "2_fusion_analysis/profile_kernels.py",
                        ["--scope", "block", "--shape", PROFILE_SHAPE, "--contestants", c.contestant,
                         *c.torch_args, "--out", "{out}"], f"ncu_{c.name}.csv", **common))
        ts.append(Trial(f"timeline_{c.name}_model", "2_fusion_analysis/timeline.py",
                        ["--scope", "model", "--shape", PROFILE_SHAPE, "--contestants", c.contestant,
                         *c.torch_args, "--out", "{out}"], f"timeline_{c.name}_model.json", **common))
    if impl == "own_tk" and model == MODELS[0]:
        # Kernel-level check and microbenchmark of the TK library (model-independent; run once).
        ts.insert(0, Trial("tk_check", "7_thunderkittens/check_tk.py", ["--out", "{out}"], "tk_check.json"))
    return ts


def autotune_tables(log: str) -> str:
    """Inductor's 'AUTOTUNE mm(...)' blocks: each candidate's time for one matmul shape."""
    out, keep = [], False
    for line in log.splitlines():
        if line.startswith("AUTOTUNE "):
            keep = True
            out += [""] if out else []
            out.append(line)
        elif keep and (line.startswith((" ", "\t", "strides", "dtypes")) or "AUTOTUNE benchmarking" in line):
            out.append(line)
        else:
            keep = False
    return "\n".join(out).strip() + "\n" if out else ""


# Compiler scratch files (Inductor, Triton). Their defaults live in /tmp, which is a small RAM
# disk on WSL2 and fills up during the forced-autotuning trials. collect.py empties it per run.
CACHE_DIR = Path.home() / ".cache" / "fusion-lab"


def trial_env(t: Trial) -> dict[str, str]:
    """Environment for a trial's process: cold Inductor compiles, no XLA preallocation, explicit
    XLA_FLAGS, compiler scratch files on disk instead of /tmp."""
    return {"TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "XLA_FLAGS": t.xla_flags, "PYTHONUNBUFFERED": "1",
            "TORCHINDUCTOR_CACHE_DIR": str(CACHE_DIR / "inductor"), "TRITON_CACHE_DIR": str(CACHE_DIR / "triton")}


# ---------------------------------------------------------------------------
# Machine
# ---------------------------------------------------------------------------

def _nvidia_smi(fields: str) -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        return [v.strip() for v in out.splitlines()[0].split(",")]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return []


def machine_slug(gpu_name: str | None = None) -> str:
    """Slug of the GPU name, plus "-bf16" for a bf16 run (fusion_lab.precision)."""
    from fusion_lab import precision
    name = gpu_name or (_nvidia_smi("name") or ["unknown-gpu"])[0]
    name = re.sub(r"^(NVIDIA\s+)?(GeForce\s+)?", "", name)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug + ("-bf16" if precision.BF16 else "")


def machine_info() -> dict:
    gpu = _nvidia_smi("name,driver_version,memory.total,compute_cap")
    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                   if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    versions = {}
    for pkg in ("torch", "triton", "jax", "jaxlib", "jax-cuda12-plugin", "transformers", "numpy"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    release = platform.release()
    return {
        "gpu": gpu[0] if gpu else "", "driver": gpu[1] if len(gpu) > 1 else "",
        "gpu_memory": gpu[2] if len(gpu) > 2 else "", "compute_capability": gpu[3] if len(gpu) > 3 else "",
        "cpu": cpu, "os": platform.platform(), "wsl": "microsoft" in release.lower(),
        "python": platform.python_version(), "packages": versions,
    }


def git_state() -> dict:
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "fusion_lab", "scripts"))}


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def machine_dir(slug: str) -> Path:
    return RESULTS / slug


def model_dir(slug: str, model: str) -> Path:
    return RESULTS / slug / model


# ---------------------------------------------------------------------------
# Intermediate report per implementation
# ---------------------------------------------------------------------------

def classify(kernel: str) -> str:
    if "cublasLt::" in kernel and "gemm" not in kernel.lower():
        return "epilogue"          # extra cuBLASLt launch for a bias/residual epilogue
    # nvjet_*, sm90_xmma_*: cuBLAS's Hopper kernels; gemm_template: the ThunderKittens GEMM.
    if re.search(r"gemm|cutlass|cublas|triton_tem_|nvjet|xmma", kernel, re.I):
        return "matmul"
    return "generated"


def matmul_names(model: str, impl: str, n_mm: int) -> list[str] | None:
    """Names of a block's matmuls in launch order, or None when the order is not known.

    Names are assigned by position, which holds where the launch order follows the module:
    eager, the own compiler (topological order; no q·kᵀ / att·v when attention is fused) and
    every implementation of GPT-2 (checked by hand in Stage 2). Inductor and XLA reorder
    the separate q, k, v projections of SmolLM2 and BERT."""
    names = block_matmuls(model)
    if impl == "own" and n_mm == len(names) - 2:
        names = [n for n in names if n not in ("q·kᵀ", "att·v")]
    if impl == "own_tk" and n_mm == len(names) - 2:            # both TK configurations fuse attention
        names = [n for n in names if n not in ("q·kᵀ", "att·v")]
    trusted = model == "gpt2" or impl in ("eager", "own", "own_tk")
    return names if trusted and n_mm == len(names) else None


def ncu_summary(rows: list[dict], model: str = "gpt2", impl: str = "") -> dict:
    n_mm = sum(classify(r["kernel"]) == "matmul" for r in rows)
    BLOCK_MATMULS = matmul_names(model, impl, n_mm) or [f"matmul {i + 1}" for i in range(n_mm)]
    kernels, mm = [], 0
    for r in rows:
        cat = classify(r["kernel"])
        op = ""
        if cat == "matmul":
            op = BLOCK_MATMULS[mm] if mm < len(BLOCK_MATMULS) else f"matmul {mm}"
            mm += 1
        elif cat == "epilogue" and mm:
            op = (BLOCK_MATMULS + [""] * 99)[mm - 1] + " epilogue"
        kernels.append({"idx": int(r["idx"]), "kernel": r["kernel"], "category": cat, "op": op,
                        "grid": r["grid"], "block": r["block"], "time_us": float(r["time_us"]),
                        "read_MB": float(r["read_MB"]), "write_MB": float(r["write_MB"]),
                        "tensor_pct": float(r["tensor_pct"]) if r.get("tensor_pct") not in (None, "") else None})

    def total(ks):
        return {"count": len(ks), "time_ms": sum(k["time_us"] for k in ks) / 1e3,
                "read_MB": sum(k["read_MB"] for k in ks), "write_MB": sum(k["write_MB"] for k in ks),
                "dram_MB": sum(k["read_MB"] + k["write_MB"] for k in ks)}
    lib = [k for k in kernels if k["category"] in ("matmul", "epilogue")]
    gen = [k for k in kernels if k["category"] == "generated"]
    return {"scope": "block", "shape": PROFILE_SHAPE, "kernels": kernels,
            "totals": {"matmul_library": total(lib), "matmul_epilogue": total([k for k in lib if k["category"] == "epilogue"]),
                       "generated": total(gen), "all": total(kernels)}}


def summarize(impl: str, mdir: Path, model: str = "gpt2") -> dict:
    """mdir: results/<machine>/<model>."""
    raw = mdir / "raw" / impl
    status = json.loads((raw / "trials.json").read_text()) if (raw / "trials.json").exists() else {}
    # the outputs of trials that are not ok now (a re-run failed) are not results, even if an older file survived
    stale = {t.output for prof in PROFILES for t in trials(impl, model, prof)
             if status.get(t.id, {}).get("status") not in (None, "ok")}

    def load(name):
        p = raw / name
        return json.loads(p.read_text()) if p.exists() and name not in stale else None

    s = {"impl": impl, "model": model, "label": IMPL_LABELS[impl], "generated_at": now(),
         "machine": json.loads((mdir.parent / "machine.json").read_text()) if (mdir.parent / "machine.json").exists() else {},
         "configs": [asdict(c) for c in CONFIGS[impl]], "trials": status,
         "accuracy": load("accuracy.json"), "bench": [], "bench_env": {}, "ncu": {}, "timeline": {},
         "kernel_map": {}, "jax_overhead": load("jax_overhead.json") if impl == "xla" else None,
         "estimate": load("estimate.json") if impl == "own" else None,
         "ablation": load("ablation.json") if impl == "own" else None,
         "tk_check": load("tk_check.json") if impl == "own_tk" else None}
    for c in CONFIGS[impl]:
        if (b := load(f"bench_{c.name}.json")):
            s["bench_env"][c.name] = b["env"]
            for r in b["results"]:
                r = {k: v for k, v in r.items() if k != "kernel_names"}
                s["bench"].append({"impl": impl, "config": c.name, **r})
        p = raw / f"ncu_{c.name}.csv"
        if p.exists() and p.name not in stale:
            with p.open() as f:
                s["ncu"][c.name] = ncu_summary(list(csv.DictReader(f)), model, impl)
        for scope in ("block", "model"):
            if (t := load(f"timeline_{c.name}_{scope}.json")):
                s["timeline"].setdefault(c.name, {})[scope] = t["results"][c.contestant]
    for shape in KERNEL_MAP_SHAPES:
        if (k := load(f"kernels_block_{shape}.json")) and impl in k:
            s["kernel_map"][f"block_{shape}"] = k[impl]
    return s


# ---------------------------------------------------------------------------
# Markdown helpers
# ---------------------------------------------------------------------------

def table(headers: list[str], rows: list[list], align: str = "") -> str:
    """align: one char per column, 'l' or 'r' (default: first column l, rest r)."""
    align = align or "l" + "r" * (len(headers) - 1)
    sep = ["---" if a == "l" else "--:" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def f(v, fmt: str = ".2f", na: str = "n/a") -> str:
    return na if v is None else format(v, fmt)


def bench_row(s: dict, config_name: str, scope: str, shape: str) -> dict | None:
    b, t = (int(v) for v in shape.split("x"))
    return next((r for r in s["bench"] if r["config"] == config_name and r["scope"] == scope
                 and r["batch"] == b and r["seq"] == t), None)


def impl_markdown(s: dict) -> str:
    impl = s["impl"]
    out = [f"# Intermediate report: {s['label']}", "",
           f"Generated by `scripts/3_pipeline/collect.py --impl {impl}` on {s['generated_at']}. "
           f"Machine: {s['machine'].get('gpu', '?')}. Machine-readable version: `{impl}.json`; "
           f"raw outputs: `raw/{impl}/`.", ""]

    out += ["## Trials", "", table(["trial", "status", "seconds", "finished"],
            [[t, v["status"], f(v.get("seconds"), ".0f"), v.get("finished", "")] for t, v in s["trials"].items()],
            "llrl"), ""]

    out += ["## Configurations", "", table(["config", "label", "what changes", "args / flags"],
            [[c["name"], c["label"], c["what"], " ".join(c["torch_args"]) or c["xla_flags"] or "—"]
             for c in s["configs"]], "llll"), ""]

    if s["accuracy"]:
        a = s["accuracy"]
        out += ["## Accuracy", "", f"Max |logits − Hugging Face| at batch {a['batch']} × seq {a['seq']}, "
                f"tolerance {a['tol']:g}.", "",
                table(["variant", "max abs diff", "argmax agree", "ok"],
                      [[r["variant"], f(r["max_abs_diff"], ".2e"), f(r["argmax_agree"], ".4f"), "yes" if r["ok"] else "**no**"]
                       for r in a["results"]]), ""]

    if s["bench"]:
        out += ["## Benchmark", "", "Median of 100 synchronized calls after 25 warm-up calls; compile = first call, cold caches.", "",
                table(["config", "scope", "B×T", "compile s", "median ms", "p90 ms", "tokens/s", "kernels"],
                      [[r["config"], r["scope"], f"{r['batch']}×{r['seq']}", f(r["compile_s"]), f(r["latency_ms_median"], ".2f"),
                        f(r["latency_ms_p90"], ".2f"), f(r["tokens_per_s"], ".0f"), r["kernels"]] for r in s["bench"]], "lllrrrrr"), ""]

    if s["ncu"]:
        out += [f"## Per-kernel profile (Nsight Compute, one block, {PROFILE_SHAPE})", ""]
        out += [table(["config", "kernels", "matmul ms", "generated kernels", "generated ms", "generated DRAM MB", "all ms", "all DRAM MB"],
                      [[c, n["totals"]["all"]["count"], f(n["totals"]["matmul_library"]["time_ms"], ".3f"),
                        n["totals"]["generated"]["count"], f(n["totals"]["generated"]["time_ms"], ".3f"),
                        f(n["totals"]["generated"]["dram_MB"], ".0f"), f(n["totals"]["all"]["time_ms"], ".3f"),
                        f(n["totals"]["all"]["dram_MB"], ".0f")] for c, n in s["ncu"].items()]), ""]
        for c, n in s["ncu"].items():
            out += [f"### {c}", "", table(["#", "category", "op", "kernel", "µs", "read MB", "write MB"],
                    [[k["idx"], k["category"], k["op"], f"`{k['kernel'][:70]}`", f(k["time_us"], ".1f"),
                      f(k["read_MB"], ".1f"), f(k["write_MB"], ".1f")] for k in n["kernels"]], "rlllrrr"), ""]

    if s["timeline"]:
        out += [f"## Timeline ({PROFILE_SHAPE}, median of 10 calls)", "",
                table(["config", "scope", "kernels", "wall ms", "busy ms", "gaps ms", "mean gap µs", "outside ms"],
                      [[c, sc, t["kernels_per_call"], f(t["wall_ms"]), f(t["busy_ms"]), f(t["gaps_ms"]),
                        f(t["mean_gap_us"], ".1f"), f(t["outside_ms"])]
                       for c, d in s["timeline"].items() for sc, t in d.items()], "llrrrrrr"), ""]

    for key, ks in s["kernel_map"].items():
        out += [f"## Kernel map: {key} ({len(ks)} kernels)", "", kernel_map_table(impl, ks), ""]

    if s.get("jax_overhead"):
        out += ["## JAX per-call overhead", "", overhead_table(s["jax_overhead"]), ""]
    return "\n".join(out)


def kernel_map_table(impl: str, ks: list[dict]) -> str:
    if impl in ("xla", "own", "torchax"):
        return table(["#", "kernel", "kind", "output", "model ops"],
                     [[i, f"`{k['name']}`", k["kind"], f"`{k['shape']}`", "<br>".join(k["ops"])] for i, k in enumerate(ks)], "rllll")
    return table(["#", "kernel", "kind", "FX source nodes", "ATen ops"],
                 [[i, f"`{k['name']}`", k["kind"], k["nodes"], k["aten"]] for i, k in enumerate(ks)], "rllll")


def overhead_table(o: dict) -> str:
    settings = list(o["settings"])
    sizes = [r["size_mb"] for r in o["settings"][settings[0]]["rows"]]
    rows = []
    for i, mb in enumerate(sizes):
        row = [f"{mb:g}"]
        for name in settings:
            r = o["settings"][name]["rows"][i]
            row.append(f"{r['hold_median_ms']:.2f} / {r['free_median_ms']:.2f} / {r['pipelined_ms_per_call']:.2f}")
        rows.append(row)
    text = (f"`{o['function']}`: median wall ms per call over {o['iters']} calls, for each allocator setting "
            "**hold / free / pipelined**: synchronized calls with the previous output kept alive / "
            "deleted before the next call / calls issued back to back with one sync at the end.\n\n"
            + table(["output MB", *settings], rows))
    for name, v in o.get("failed", {}).items():
        text += f"\n\nSetting `{name}` failed (exit {v['exit']}): `{v['error']}`"
    return text
