"""A tiny fusing compiler for PyTorch modules (Stage 4).

    compiled = fusion_lab.compiler.compile(module, (example_input,))
    y = compiled(x)

Pipeline: torch.export -> core ATen -> IR (capture.py) -> passes (passes.py) -> fusion into
library matmuls, pointwise kernels and row kernels (fusion.py) -> CUDA C (codegen.py) ->
NVRTC + launch plan (runtime.py). Shapes are fixed at compile time.

backend="tk" (Stage 7): ThunderKittens GEMMs (with bias / GELU epilogues) and attention on
Hopper, from the prebuilt library in fusion_lab/compiler/tk; everything else as above.
backend="tk_attn": ThunderKittens attention only; every matmul stays a cuBLAS library call.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import torch

from fusion_lab.compiler import capture as _capture
from fusion_lab.compiler import fusion as _fusion
from fusion_lab.compiler import passes as _passes
from fusion_lab.compiler import patterns as _patterns
from fusion_lab.compiler.options import Options
from fusion_lab.compiler.runtime import Executable


@dataclass
class Compiled:
    executable: Executable
    pass_stats: list[dict]
    options: Options = Options()
    timings: dict = field(default_factory=dict)

    def __call__(self, *inputs):
        return self.executable(*inputs)

    def kernel_list(self) -> list[dict]:
        """Launch-ordered steps with the model operations each one computes."""
        out = []
        kernels = iter(self.executable.kernels)
        mat = self.executable.materialized
        tk_specs = self.executable.tk_specs
        for i, s in enumerate(self.executable.steps):
            if i in tk_specs:
                out.append({"name": s.name, "kind": f"thunderkittens {s.kind}", "function": tk_specs[i].name,
                            "shape": list(s.roots[0].shape), "ops": [s.roots[0].src]})
                continue
            if s.kind in ("mm", "bmm"):
                fn = {None: f"torch.{s.kind}", "bias": "torch.addmm", "gelu": "aten._addmm_activation",
                      "gelu_erf": "torch.addmm + gelu"}[
                    s.roots[0].attrs.get("act") or ("bias" if s.roots[0].attrs.get("bias") else None)]
                out.append({"name": s.name, "kind": f"library {s.kind}", "function": fn,
                            "shape": list(s.roots[0].shape), "ops": [s.roots[0].src]})
                continue
            k = next(kernels)
            ops = []
            own = {r.id for r in s.roots}
            seen, stack = set(), list(s.roots) + list(s.reduces)
            while stack:
                n = stack.pop()
                if n.id in seen:
                    continue
                seen.add(n.id)
                if n.op not in ("view", "scalar", "const", "input") and n.src and n.src not in ops:
                    ops.append(n.src)
                for i in n.inputs:
                    if i.id in own or (i.id not in mat and i.op not in ("const", "input", "mm", "bmm")):
                        stack.append(i)
            out.append({"name": s.name, "kind": f"{s.kind} kernel", "function": k["function"],
                        "shape": list(s.row_shape or s.roots[0].shape), "outputs": len(s.roots),
                        "reductions": len(s.reduces), "grid": k["grid"][0], "block": k["block"][0],
                        "ops": sorted(ops)})
        return out


def capture(module: torch.nn.Module, example_inputs: tuple):
    """The captured IR graph, reusable across compiles of the same module and shapes (graph=)."""
    return _capture.capture(module, example_inputs)


def _copy(g):
    """Deep copy of a captured graph that shares the constant tensors (the weights)."""
    memo = {id(n.attrs["value"]): n.attrs["value"] for n in g.nodes if n.op == "const"}
    return copy.deepcopy(g, memo)


def plan(module: torch.nn.Module, example_inputs: tuple, options: Options | str | None = None,
         check: bool = False, graph=None, backend: str = "cuda"):
    """Capture, passes and fusion, without code generation: (graph, steps, materialized, stats)."""
    opts = options if isinstance(options, Options) else Options.parse(options)
    g = _copy(graph) if graph is not None else _capture.capture(module, example_inputs)
    g, stats = _passes.run_passes(g, list(example_inputs) if check else None, extra=_extra_passes(opts, backend))
    g, steps, materialized = _fusion.fuse(g, opts)
    return g, steps, materialized, stats


def _extra_passes(opts: Options, backend: str = "cuda") -> list:
    out = []
    if opts.epilogue:
        erf = backend == "tk"                  # erf-GELU epilogue: TK only (cuBLASLt has tanh)
        out.append(("matmul_epilogues", lambda g: _patterns.matmul_epilogues(g, erf=erf), 1e-3))
    if opts.attention:
        out.append(("fuse_attention", _patterns.fuse_attention, 1e-3))
    if out:                                    # compose the views the rewrites left behind
        out.append(("simplify_views", _passes.simplify_views, 1e-3))   # tolerances are cumulative
    return out


def compile(module: torch.nn.Module, example_inputs: tuple, check: bool = False,  # noqa: A001
            options: Options | str | None = None, graph=None, backend: str = "cuda") -> Compiled:
    """Compile `module` for the shapes of `example_inputs`. check=True verifies every pass
    against the reference interpreter. `options`: an Options or a spec string (options.py);
    default all optimizations on. `graph`: a graph from capture() to start from (copied).
    `backend`: "cuda" (generated CUDA C + cuBLAS), "tk" (ThunderKittens where it applies) or
    "tk_attn" (ThunderKittens attention, cuBLAS matmuls)."""
    opts = options if isinstance(options, Options) else Options.parse(options)
    t = {}
    t0 = time.perf_counter()
    g = _copy(graph) if graph is not None else _capture.capture(module, example_inputs)
    t["capture_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    g, stats = _passes.run_passes(g, list(example_inputs) if check else None, extra=_extra_passes(opts, backend))
    g, steps, materialized = _fusion.fuse(g, opts)
    t["passes_fusion_s"] = time.perf_counter() - t0
    exe = Executable(g, steps, materialized, opts, backend)
    t["codegen_nvrtc_s"] = exe.compile_s
    stats.append({"pass": "fusion", "steps": len(steps),
                  "kernels": sum(s.kind not in ("mm", "bmm") for s in steps),
                  "library_calls": sum(s.kind in ("mm", "bmm") for s in steps),
                  "unique_kernels": exe.unique_kernels, "buffer_MB": round(exe.buffer_bytes / 1e6, 1),
                  **({"tk_steps": len(exe.tk_specs)} if backend != "cuda" else {})})
    return Compiled(exe, stats, opts, t)
