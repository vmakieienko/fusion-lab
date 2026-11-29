"""Benchmark harness: compile time, latency, kernel count and throughput.

Every contestant is reduced to a `Runner`: a function that runs one forward
pass on a fixed input and returns once the GPU has finished. The harness
measures all runners the same way:

  compile_s     wall time of the first call (tracing + compilation + one run);
                scripts/1_baseline/bench.py disables Inductor's on-disk caches so this is a
                cold compile for both compilers
  latency       per-call wall time after warm-up, synchronized each call;
                median and p90 over `iters` calls
  kernels       GPU kernels launched by one call, counted with torch.profiler
                (CUPTI) on the last of three marked calls (see count_kernels). CUPTI sees every kernel in the process, so this also
                counts the kernels XLA launches. Memset/memcpy are counted
                separately.
  tokens/s      batch * seq / median latency

Scopes:
  "block"  one transformer block (layer 0 weights), input [B, T, C] fp32
  "model"  the full 12-layer model, input [B, T] token ids -> logits

Contestants: torch_eager, torch_compile (Inductor, default mode), jax_jit, own_compile (the
Stage 4 compiler, fusion_lab.compiler), torchax_jit (the PyTorch model through XLA via torchax,
Stage 5), and opt-in: torch_compile_autotune (Inductor max-autotune with the small-GPU check
bypassed), torch_compile_cudagraphs (Inductor mode="reduce-overhead": CUDA Graphs), own_tk and
own_tk_attn (the own compiler with ThunderKittens GEMMs and attention, or attention only; Hopper)
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from fusion_lab import precision
from fusion_lab.models import gpt2_jax as jax_gpt2
from fusion_lab import models as model_registry
from fusion_lab.config import GPT2_SMALL

Runner = Callable[[], None]

CONTESTANTS = ("torch_eager", "torch_compile", "jax_jit", "own_compile", "torchax_jit")
# Opt-in: Inductor with matmul autotuning forced on. Compiles take minutes per shape.
# torch_compile_cudagraphs: Inductor with CUDA Graphs (Stage 7 follow-up).
# own_tk, own_tk_attn: the own compiler with ThunderKittens kernels; Hopper GPUs only (Stage 7).
EXTRA_CONTESTANTS = ("torch_compile_autotune", "torch_compile_cudagraphs", "own_tk", "own_tk_attn")


def configure_torch_blas(blas: str = "default", tunableop_algos: int = 0) -> None:
    """Pick PyTorch's matmul library and optionally enable TunableOp.

    blas: "default" | "cublas" | "cublaslt" (torch.backends.cuda.preferred_blas_library).
    tunableop_algos > 0: on the first call of each matmul shape, time that many cuBLASLt
    heuristic candidates and keep the fastest (requires blas="cublaslt"). This is the
    PyTorch counterpart of XLA's compile-time GEMM autotuning. Results go to a fresh temp
    file, so every run tunes from scratch. Candidates are timed without TunableOp's rotating
    buffer (warm caches), see below.
    """
    if blas != "default":
        torch.backends.cuda.preferred_blas_library(blas)
    if tunableop_algos:
        if blas != "cublaslt":
            raise ValueError("TunableOp tunes cuBLASLt candidates on CUDA; use blas='cublaslt'")
        import os
        import tempfile
        torch.cuda.tunable.enable(True)
        torch.cuda.tunable.tuning_enable(True)
        torch.cuda.tunable.set_cublaslt_requested_algo_count(tunableop_algos)
        # No rotating buffer: by default TunableOp times each candidate on fresh copies of the
        # inputs, sized from the matmul's shape and strides. For the batch-1 attention bmm, q and
        # k are overlapping strided views into the qkv output (ld 2304), the copies come out too
        # small, and a candidate reads out of bounds (CUDA illegal address at block 1x128).
        torch.cuda.tunable.set_rotating_buffer_size(0)
        torch.cuda.tunable.set_filename(os.path.join(tempfile.mkdtemp(), "tunableop.csv"))


def force_inductor_gemm_autotune() -> None:
    """Let Inductor autotune matmuls on GPUs it considers too small.

    Inductor only autotunes matmuls (its Triton templates vs the cuBLAS call) when
    torch._inductor.utils.is_big_gpu() is true, i.e. the GPU has at least 68 SMs. The GTX
    1660 Ti has 24. Replacing the check is enough: it is looked up by module-level name.
    """
    import torch._inductor.utils as inductor_utils

    inductor_utils.is_big_gpu = lambda *args, **kwargs: True


@dataclass
class Result:
    contestant: str
    scope: str
    batch: int
    seq: int
    compile_s: float
    latency_ms_median: float
    latency_ms_p90: float
    tokens_per_s: float
    kernels: int
    mem_ops: int
    kernel_names: dict[str, int] = field(default_factory=dict, repr=False)

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

def is_gpu_event(e) -> bool:
    """A GPU activity record from torch.profiler. Normally its device type is CUDA; once
    torchax is imported (it renames PyTorch's private backend to "jax"), the same CUPTI
    records come back labelled with the private backend's device type instead."""
    return e.device_type != torch.autograd.DeviceType.CPU


def count_kernels(run: Runner, calls: int = 3) -> tuple[int, int, dict[str, int]]:
    """Run `calls` times under CUPTI; return (kernels, memset/memcpy ops, kernel name histogram)
    of the last call.

    CUPTI starts recording asynchronously, so the first launches after the profiler starts
    can be missed. Each call is preceded by a marker kernel (torch.cuda._sleep) and only the
    last call, well after recording started, is counted."""
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            torch.cuda._sleep(1)
            torch.cuda.synchronize()
            run()
    events = sorted((e.time_range.start, e.name) for e in prof.events() if is_gpu_event(e))
    marks = [i for i, (_, n) in enumerate(events) if "spin_kernel" in n]
    if not marks:
        raise RuntimeError("count_kernels: marker kernel not recorded")
    kernels, mem_ops, names = 0, 0, {}
    for _, name in events[marks[-1] + 1:]:
        if name.startswith(("Memset", "Memcpy")):
            mem_ops += 1
        else:
            kernels += 1
            names[name] = names.get(name, 0) + 1
    return kernels, mem_ops, names


def measure(contestant: str, scope: str, batch: int, seq: int, run: Runner,
            warmup: int, iters: int) -> Result:
    t0 = time.perf_counter()
    run()
    compile_s = time.perf_counter() - t0

    for _ in range(warmup):
        run()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    times_ms = sorted(t * 1e3 for t in times)
    median = statistics.median(times_ms)
    p90 = times_ms[min(len(times_ms) - 1, int(0.9 * len(times_ms)))]

    kernels, mem_ops, names = count_kernels(run)
    return Result(contestant, scope, batch, seq, compile_s, median, p90,
                  batch * seq / (median / 1e3), kernels, mem_ops, names)


# ---------------------------------------------------------------------------
# Contestants
# ---------------------------------------------------------------------------

class Models:
    """Loads the PyTorch model once (model axis: fusion_lab.models). For GPT-2, the JAX port's
    parameters (same weights) are loaded on first use, so processes that don't need them keep
    the GPU memory (a torchax run already holds two copies of the weights)."""

    def __init__(self, attn_impl: str = "manual", model: str = "gpt2"):
        self.spec = model_registry.get(model)
        self.torch_model = self.spec.load(attn_impl)
        self._jax_params = None

    def module(self, scope: str):
        return self.torch_model if scope == "model" else self.spec.block(self.torch_model)

    @property
    def jax_params(self):
        if not self.spec.has_jax_port:
            raise ValueError(f"{self.spec.name} has no JAX port; use torchax_jit for XLA")
        if self._jax_params is None:
            self._jax_params = jax_gpt2.load_params()
        return self._jax_params

    @jax_params.setter
    def jax_params(self, value):
        self._jax_params = value


def _inputs(scope: str, batch: int, seq: int, seed: int = 0, model: str = "gpt2") -> np.ndarray:
    return model_registry.get(model).inputs(scope, batch, seq, seed)


def make_runner(contestant: str, scope: str, models: Models, x_np: np.ndarray) -> Runner:
    if contestant.startswith("torch_"):
        module = models.module(scope)
        cudagraphs = contestant == "torch_compile_cudagraphs"
        if contestant == "torch_compile":
            torch._dynamo.reset()
            module = torch.compile(module, dynamic=False)
        elif cudagraphs:
            torch._dynamo.reset()
            # CUDA Graphs (cudagraph trees): one graph replay per call instead of one launch per kernel.
            module = torch.compile(module, dynamic=False, mode="reduce-overhead")
        elif contestant == "torch_compile_autotune":
            torch._dynamo.reset()
            force_inductor_gemm_autotune()
            # no-cudagraphs: keep launch behaviour comparable to the other contestants.
            module = torch.compile(module, dynamic=False, mode="max-autotune-no-cudagraphs")
        x = precision.torch_input(x_np)

        @torch.no_grad()
        def run() -> None:
            if cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()   # the previous call's output may be overwritten
            module(x)
            torch.cuda.synchronize()
        return run

    if contestant in ("own_compile", "own_tk", "own_tk_attn"):
        from fusion_lab import compiler
        backend = {"own_compile": "cuda", "own_tk": "tk", "own_tk_attn": "tk_attn"}[contestant]

        module = models.module(scope)
        x = precision.torch_input(x_np)
        compiled = None

        def run() -> None:
            nonlocal compiled
            if compiled is None:               # compile on the first call, so measure() times it
                compiled = compiler.compile(module, (x,), backend=backend)
            compiled(x)
            torch.cuda.synchronize()
        return run

    if contestant == "jax_jit":
        if scope == "model":
            fn = jax.jit(lambda p, x: jax_gpt2.forward(p, x, GPT2_SMALL))
            params = models.jax_params
            x = precision.jax_input(x_np)
        else:
            fn = jax.jit(lambda p, x: jax_gpt2._block(x, p, GPT2_SMALL))
            params = models.jax_params["blocks"][0]
            x = precision.jax_input(x_np)

        def run() -> None:
            jax.block_until_ready(fn(params, x))
        return run

    if contestant == "torchax_jit":
        from fusion_lab.models.gpt2_torchax import torchax_function

        module = models.module(scope)
        fn, states = torchax_function(module)
        x = precision.jax_input(x_np)

        def run() -> None:
            jax.block_until_ready(fn(states, x))
        return run

    raise ValueError(f"unknown contestant {contestant!r}")


def run_benchmark(scope: str, shapes: list[tuple[int, int]], contestants=CONTESTANTS,
                  attn_impl: str = "manual", warmup: int = 25, iters: int = 100,
                  models: Models | None = None, log=print, model: str = "gpt2") -> list[Result]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    jax.config.update("jax_default_matmul_precision", "highest")

    models = models or Models(attn_impl, model)
    results = []
    for batch, seq in shapes:
        x_np = _inputs(scope, batch, seq, model=models.spec.name)
        for c in contestants:
            r = measure(c, scope, batch, seq, make_runner(c, scope, models, x_np), warmup, iters)
            log(format_row(r))
            results.append(r)
    return results


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

HEADER = (f"{'scope':<6} {'B':>3} {'T':>5}  {'contestant':<14} {'compile s':>9} "
          f"{'median ms':>10} {'p90 ms':>8} {'tokens/s':>10} {'kernels':>8} {'mem ops':>8}")


def format_row(r: Result) -> str:
    return (f"{r.scope:<6} {r.batch:>3} {r.seq:>5}  {r.contestant:<14} {r.compile_s:>9.2f} "
            f"{r.latency_ms_median:>10.3f} {r.latency_ms_p90:>8.3f} {r.tokens_per_s:>10.0f} "
            f"{r.kernels:>8} {r.mem_ops:>8}")
