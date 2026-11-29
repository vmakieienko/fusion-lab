"""Compile generated kernels with NVRTC and run the step plan.

- Kernels with identical source (every layer's LayerNorm, say) are compiled once. All
  kernels go into one NVRTC program for the GPU's architecture, loaded as one CUDA module.
- Every materialized value gets a buffer, planned statically: shapes are fixed, so a buffer
  is reused by a later value of the same size once its last reader has run. The graph
  output is allocated fresh on every call.
- Launch arguments are prepared once; per call only the input and output pointers change.
- Matmuls run through PyTorch (torch.mm / torch.bmm with out=; torch.addmm and
  aten._addmm_activation for bias and GELU epilogues), so they follow PyTorch's BLAS
  settings: cuBLAS or cuBLASLt, TunableOp.
- Everything runs on PyTorch's current stream.
- backend="tk" (Stage 7, Hopper): matmuls and fused attention that ThunderKittens can tile run
  as TK kernels from a prebuilt library (fusion_lab/compiler/tk); the rest as above.
  backend="tk_attn": only the fused attention runs on ThunderKittens; matmuls stay on cuBLAS.
"""

from __future__ import annotations

import ctypes
import hashlib
import time

import torch
from cuda.bindings import driver, nvrtc

from fusion_lab.compiler import codegen
from fusion_lab.compiler.fusion import Step, _base, _single_view
from fusion_lab.compiler.ir import Graph, Node
from fusion_lab.compiler.options import Options


def _check(result, what: str):
    err = result[0] if isinstance(result, tuple) else result
    if int(err) != 0:
        raise RuntimeError(f"{what} failed: {err}")
    return result[1:] if isinstance(result, tuple) and len(result) > 1 else None


def nvrtc_compile(source: str) -> bytes:
    major, minor = torch.cuda.get_device_capability()
    err, prog = nvrtc.nvrtcCreateProgram(source.encode(), b"fusion_lab_own.cu", 0, [], [])
    _check(err, "nvrtcCreateProgram")
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-default-device", b"--std=c++17"]
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if int(err) != 0:
        _, size = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("NVRTC compile failed:\n" + log.decode(errors="replace")[:4000])
    _, size = nvrtc.nvrtcGetCUBINSize(prog)
    cubin = b" " * size
    nvrtc.nvrtcGetCUBIN(prog, cubin)
    nvrtc.nvrtcDestroyProgram(prog)
    return cubin


def tk_select(steps: list[Step], backend: str) -> dict[int, object]:
    """Steps ThunderKittens takes (static: shapes, strides, dtype), as step index -> spec.
    backend "tk": matmuls it can tile and fused attention; "tk_attn": attention only, every
    matmul stays on cuBLAS; "cuda": none."""
    if backend not in ("cuda", "tk", "tk_attn"):
        raise ValueError(f"backend {backend!r}: cuda, tk or tk_attn")
    if backend == "cuda":
        return {}
    from fusion_lab.compiler import tk
    out = {}
    for i, s in enumerate(steps):
        node = s.roots[0]
        if s.kind == "mm" and backend == "tk":
            spec = tk.gemm_spec(node, [_operand(x) for x in node.inputs])
        elif s.kind == "attention":
            spec = tk.attention_spec(node)
        else:
            spec = None
        if spec is not None:
            out[i] = spec
    return out


def _operand(n: Node):
    base, shape, strides, offset = _single_view(n)
    return base.id, shape, strides, offset


class Executable:
    def __init__(self, g: Graph, steps: list[Step], materialized: set[int], opts: Options = Options(),
                 backend: str = "cuda"):
        self.graph, self.steps = g, steps
        self.backend = backend
        by_id = {n.id: n for n in g.nodes}
        t0 = time.perf_counter()

        # TK backend: which steps ThunderKittens takes (static: shapes, strides, dtype).
        self.tk_specs = tk_select(steps, backend)   # step index -> tk.GemmSpec | tk.AttentionSpec
        if self.tk_specs:
            from fusion_lab.compiler import tk
            tk.load()

        # Generate, deduplicate by body, compile one module.
        self.kernels = []                       # per generated step: dict(source, grid, block, ...)
        unique: dict[str, str] = {}             # body hash -> function name
        for i, s in enumerate(steps):
            if s.kind in ("mm", "bmm") or i in self.tk_specs:
                continue
            k = codegen.generate(s, materialized, by_id, opts)
            h = hashlib.sha1(k["source"].encode()).hexdigest()[:10]
            if h not in unique:
                unique[h] = f"{s.name}_{len(unique)}"
            k["function"] = unique[h]
            k["step"] = s
            self.kernels.append(k)
        sources = {k["function"]: k["source"].replace("KERNEL", k["function"]) for k in self.kernels}
        self.source = codegen.PRELUDE + "\n".join(sources.values())
        torch.cuda.init()
        torch.cuda.current_stream()             # make sure PyTorch's context is current
        cubin = nvrtc_compile(self.source)
        err, self.module = driver.cuModuleLoadData(cubin)
        _check(err, "cuModuleLoadData")
        self.functions = {}
        for name in sources:
            err, fn = driver.cuModuleGetFunction(self.module, name.encode())
            _check(err, "cuModuleGetFunction")
            self.functions[name] = fn
        for k in self.kernels:
            if k.get("shared", 0) > 48 * 1024:   # dynamic shared memory above 48 KB needs an opt-in
                (err,) = driver.cuFuncSetAttribute(
                    self.functions[k["function"]],
                    driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, k["shared"])
                _check(err, "cuFuncSetAttribute")
        self.compile_s = time.perf_counter() - t0
        self.unique_kernels = len(sources)

        # Buffer plan.
        self.input_ids = [n.id for n in g.inputs]
        out_bases = []
        self.output_views = []
        for o in g.outputs:
            base, shape, strides, offset = _single_view(o)
            out_bases.append(base.id)
            self.output_views.append((base.id, shape, strides, offset))
        self.out_base_ids = set(out_bases)
        produced = []                           # node ids in production order
        for s in steps:
            produced += [r.id for r in s.roots]
        last_use: dict[int, int] = {}
        for i, s in enumerate(steps):
            for nid in self._reads(s, materialized):
                last_use[nid] = i
        self.buffers: dict[int, torch.Tensor] = {}
        free: dict[tuple, list[torch.Tensor]] = {}
        frees_at: dict[int, list[int]] = {}
        for nid, i in last_use.items():
            frees_at.setdefault(i, []).append(nid)
        self.buffer_bytes = 0                   # total size of all intermediate buffers
        for i, s in enumerate(steps):
            for r in s.roots:
                if r.id in self.out_base_ids:
                    continue
                pool = free.get((r.dtype, r.numel))
                if pool:
                    self.buffers[r.id] = pool.pop()
                else:
                    self.buffers[r.id] = torch.empty(r.numel, dtype=r.dtype, device="cuda")
                    self.buffer_bytes += r.numel * r.dtype.itemsize
            for nid in frees_at.get(i, []):
                if nid in self.buffers and by_id[nid].op not in ("const", "input"):
                    n = by_id[nid]
                    free.setdefault((n.dtype, n.numel), []).append(self.buffers[nid])
        for n in g.nodes:
            if n.op == "const":
                self.buffers[n.id] = n.attrs["value"].reshape(-1)
        self.by_id = by_id
        self.materialized = materialized
        self.marker = None                      # if set, called before every step (profiling)

        # Launch plan.
        self.plan = []
        kern = iter(self.kernels)
        for i, s in enumerate(steps):
            if i in self.tk_specs:
                self.plan.append(self._tk_step(s.roots[0], self.tk_specs[i]))
            elif s.kind in ("mm", "bmm"):
                node = s.roots[0]
                self.plan.append(("mm", node, [self._operand(i) for i in node.inputs]))
            else:
                k = next(kern)
                args = [ctypes.c_void_p(0) for _ in k["inputs"] + k["outputs"]]
                ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
                slots = []
                for a, nid in zip(args, k["inputs"] + k["outputs"]):
                    if nid in self.buffers:
                        a.value = self.buffers[nid].data_ptr()
                    else:
                        slots.append((a, nid))      # graph input or output: set per call
                self.plan.append(("kernel", self.functions[k["function"]], k["grid"], k["block"], k.get("shared", 0),
                                  args, ptrs, slots))

    def _tk_step(self, node: Node, spec):
        """("tk", plan) when every pointer is a planned buffer; ("tk_dynamic", make) when one is
        a graph input or output (new every call), so the plan is built per call."""
        from fusion_lab.compiler import tk
        if node.op == "mm":
            refs = [(bid, off) for bid, _, _, off in (self._operand(x) for x in node.inputs)]
            refs.append((node.id, 0))

            def make(ptr):
                a, b, *bias, c = (ptr(bid, off) for bid, off in refs)
                return tk.gemm_plan(spec, a, b, bias[0] if bias else None, c)
        else:
            refs = [(x.id, off) for x, off in zip(node.inputs, spec.offsets)] + [(node.id, 0)]

            def make(ptr):
                return tk.attention_plan(spec, *(ptr(bid, off) for bid, off in refs))
        item = node.dtype.itemsize
        if all(bid in self.buffers for bid, _ in refs):
            return ("tk", make(lambda bid, off: self.buffers[bid].data_ptr() + off * item))
        return ("tk_dynamic", make, item)

    def _reads(self, s: Step, materialized) -> set[int]:
        return s.reads(materialized)

    def _operand(self, n: Node):
        return _operand(n)

    def _tensor(self, nid: int, env: dict[int, torch.Tensor]) -> torch.Tensor:
        return env[nid] if nid in env else self.buffers[nid]

    def __call__(self, *inputs: torch.Tensor):
        env = {nid: x.contiguous().reshape(-1) for nid, x in zip(self.input_ids, inputs)}
        for nid in self.out_base_ids:
            n = self.by_id[nid]
            env[nid] = torch.empty(n.numel, dtype=n.dtype, device="cuda")
        stream = torch.cuda.current_stream().cuda_stream
        marker = self.marker
        for step in self.plan:
            if marker is not None:
                marker()
            if step[0] == "tk":
                step[1].launch(stream)
            elif step[0] == "tk_dynamic":
                _, make, item = step
                make(lambda bid, off: self._tensor(bid, env).data_ptr() + off * item).launch(stream)
            elif step[0] == "mm":
                node, ops = step[1], step[2]
                a, b, *bias = (torch.as_strided(self._tensor(bid, env), sh, st, off) for bid, sh, st, off in ops)
                out = self._tensor(node.id, env).view(node.shape)
                if node.attrs.get("act") == "gelu":
                    torch.ops.aten._addmm_activation.out(bias[0], a, b, use_gelu=True, out=out)
                elif node.attrs.get("act") == "gelu_erf":      # TK backend, matmul TK declined
                    torch.addmm(bias[0], a, b, out=out)
                    out.copy_(torch.nn.functional.gelu(out))
                elif bias:
                    torch.addmm(bias[0], a, b, out=out)
                else:
                    (torch.mm if node.op == "mm" else torch.bmm)(a, b, out=out)
            else:
                _, fn, grid, block, shared, args, ptrs, slots = step
                for a, nid in slots:
                    a.value = env[nid].data_ptr()
                err, = driver.cuLaunchKernel(fn, *grid, *block, shared, stream, ctypes.addressof(ptrs), 0)
                if int(err) != 0:
                    raise RuntimeError(f"cuLaunchKernel failed: {err}")
        outs = [torch.as_strided(self._tensor(bid, env), sh, st, off) for bid, sh, st, off in self.output_views]
        return outs[0] if len(outs) == 1 else tuple(outs)
