"""A tiny fusing compiler for PyTorch modules (Stage 4).

    compiled = fusion_lab.compiler.compile(module, (example_input,))
    y = compiled(x)

Pipeline: torch.export -> core ATen -> IR (capture.py) -> passes (passes.py) -> fusion into
library matmuls, pointwise kernels and row kernels (fusion.py) -> CUDA C (codegen.py) ->
NVRTC + launch plan (runtime.py). Shapes are fixed at compile time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from fusion_lab.compiler import capture as _capture
from fusion_lab.compiler import fusion as _fusion
from fusion_lab.compiler import passes as _passes
from fusion_lab.compiler.runtime import Executable


@dataclass
class Compiled:
    executable: Executable
    pass_stats: list[dict]
    timings: dict = field(default_factory=dict)

    def __call__(self, *inputs):
        return self.executable(*inputs)

    def kernel_list(self) -> list[dict]:
        """Launch-ordered steps with the model operations each one computes."""
        out = []
        kernels = iter(self.executable.kernels)
        mat = self.executable.materialized
        for s in self.executable.steps:
            if s.kind in ("mm", "bmm"):
                out.append({"name": s.name, "kind": f"library {s.kind}", "function": f"torch.{s.kind}",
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


def compile(module: torch.nn.Module, example_inputs: tuple, check: bool = False) -> Compiled:  # noqa: A001
    """Compile `module` for the shapes of `example_inputs`. check=True verifies every pass
    against the reference interpreter."""
    t = {}
    t0 = time.perf_counter()
    g = _capture.capture(module, example_inputs)
    t["capture_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    g, stats = _passes.run_passes(g, list(example_inputs) if check else None)
    g, steps, materialized = _fusion.fuse(g)
    t["passes_fusion_s"] = time.perf_counter() - t0
    exe = Executable(g, steps, materialized)
    t["codegen_nvrtc_s"] = exe.compile_s
    stats.append({"pass": "fusion", "steps": len(steps),
                  "kernels": sum(s.kind not in ("mm", "bmm") for s in steps),
                  "library_calls": sum(s.kind in ("mm", "bmm") for s in steps),
                  "unique_kernels": exe.unique_kernels, "buffer_MB": round(exe.buffer_bytes / 1e6, 1)})
    return Compiled(exe, stats, t)
