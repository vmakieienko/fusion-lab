"""The compiler's IR: a dataflow graph of tensor values with value semantics.

Every node produces one tensor of a static shape and dtype. There is no memory layout in the
IR except in `view` nodes: a view reads its input (in the input's logical, row-major order)
through an affine map, `out[i] = in_flat[offset + sum(i[d] * strides[d])]`. Whether a value
is ever written to memory is decided later, by fusion.

Node ops:

  input     a runtime argument                         attrs: index
  const     a weight, buffer or folded constant        attrs: value (torch.Tensor)
  scalar    a 0-d constant, used through a view         attrs: value (float/bool)
  view      layout-only reindexing of inputs[0]        attrs: strides, offset
  pointwise elementwise op, all inputs of `shape`      attrs: fn (see POINTWISE)
            fn "cat": concatenation along attrs dim; input k covers [offsets[k], offsets[k+1])
            of that dim and has the output's shape elsewhere
  gather    rows of inputs[0] [V, C] picked by the     (embedding lookup)
            int64 ids in inputs[1]: out[..., c] = w[ids[...], c]
  reduce    sum or max over the last axis, keepdim      attrs: fn ("sum" | "max")
  mm, bmm   matrix multiply (library call); mm may carry an epilogue:
            inputs[2] = 1-D bias, attrs act = "gelu" (Stage 6, patterns.py)
  attention fused causal attention over strided q, k, v bases (Stage 6, patterns.py)

`interpret()` evaluates a graph with PyTorch ops. It is the reference semantics: every pass
is checked against it, and constant folding uses it.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import torch

# fn -> (arity, PyTorch reference)
POINTWISE = {
    "add": (2, torch.add), "sub": (2, torch.sub), "mul": (2, torch.mul), "div": (2, torch.div),
    "max": (2, torch.maximum),
    "neg": (1, torch.neg), "exp": (1, torch.exp), "tanh": (1, torch.tanh), "rsqrt": (1, torch.rsqrt),
    "erf": (1, torch.erf), "not": (1, torch.logical_not), "sigmoid": (1, torch.sigmoid),
    "where": (3, torch.where), "convert": (1, None),   # convert: to the node dtype, see eval_node
}

_ids = itertools.count()

# Device of the helper tensors the compiler makes itself (address maps, ramps, scalars in the
# interpreter): that of the module being compiled, set by capture(). CPU works for everything
# up to code generation (the tests run there); code generation and launch need CUDA.
_device = torch.device("cuda")


def device() -> torch.device:
    return _device


def set_device(d) -> None:
    global _device
    _device = torch.device(d)


@dataclass(eq=False)
class Node:
    op: str
    inputs: list["Node"]
    shape: tuple[int, ...]
    dtype: torch.dtype
    attrs: dict = field(default_factory=dict)
    src: str = ""                      # provenance: "<module path>: <aten op>"
    id: int = field(default_factory=lambda: next(_ids))

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def name(self) -> str:
        fn = self.attrs.get("fn", "")
        return f"%{self.id}:{self.op}{'.' + fn if fn else ''}"

    def __repr__(self) -> str:
        ins = ", ".join(f"%{i.id}" for i in self.inputs)
        extra = {k: v for k, v in self.attrs.items() if k not in ("value", "fn", "vfn", "name")}
        if self.op == "scalar":
            extra["value"] = self.attrs["value"]
        return f"{self.name}({ins}) {list(self.shape)} {str(self.dtype).removeprefix('torch.')} {extra or ''}".rstrip()


@dataclass
class Graph:
    nodes: list[Node]                  # topologically sorted
    inputs: list[Node]
    outputs: list[Node]

    def users(self) -> dict[int, list[Node]]:
        u: dict[int, list[Node]] = {n.id: [] for n in self.nodes}
        for n in self.nodes:
            for i in n.inputs:
                u[i.id].append(n)
        return u

    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for n in self.nodes:
            c[n.op] = c.get(n.op, 0) + 1
        return c

    def dump(self) -> str:
        outs = {o.id for o in self.outputs}
        return "\n".join(("out " if n.id in outs else "    ") + repr(n) for n in self.nodes)


# ---------------------------------------------------------------------------
# Constructors (used by capture and the passes)
# ---------------------------------------------------------------------------

def view(x: Node, shape, strides, offset: int = 0, src: str = "", vfn=None) -> Node:
    attrs = {"strides": tuple(strides), "offset": int(offset)}
    if vfn is not None:
        attrs["vfn"] = vfn             # the PyTorch view op, kept so views can be composed
    return Node("view", [x], tuple(shape), x.dtype, attrs, src)


def meta_view(x: Node, fn, src: str = "") -> Node:
    """Apply a PyTorch view op `fn` to x's logical layout and record the resulting map.

    `fn` must only use true view ops (view, permute, expand, narrow, ...), never reshape, so
    that applying it to an already strided tensor fails instead of silently copying.
    """
    m = fn(torch.empty(x.shape, dtype=x.dtype, device="meta"))
    return view(x, m.shape, m.stride(), m.storage_offset(), src, fn)


def broadcast(x: Node, shape, src: str = "") -> Node:
    shape = tuple(shape)
    if x.shape == shape:
        return x
    lead = len(shape) - len(x.shape)
    return meta_view(x, lambda m, v=(1,) * lead + tuple(x.shape), s=shape: m.view(v).expand(s), src)


def pointwise(fn: str, inputs: list[Node], src: str = "", dtype=None) -> Node:
    shape = tuple(torch.broadcast_shapes(*(i.shape for i in inputs)))
    ins = [broadcast(i, shape, src) for i in inputs]
    if dtype is None:
        dtype = torch.bool if fn == "not" else (ins[1].dtype if fn == "where" else ins[0].dtype)
    return Node("pointwise", ins, shape, dtype, {"fn": fn}, src)


def scalar(value, dtype=torch.float32, src: str = "") -> Node:
    return Node("scalar", [], (), dtype, {"value": value}, src)


def reduce(fn: str, x: Node, src: str = "") -> Node:
    return Node("reduce", [x], x.shape[:-1] + (1,), x.dtype, {"fn": fn}, src)


# ---------------------------------------------------------------------------
# Reference interpreter
# ---------------------------------------------------------------------------

def eval_node(n: Node, args: list[torch.Tensor]) -> torch.Tensor:
    if n.op == "scalar":
        # A bf16 scalar stays fp32 (0-dim, so it doesn't promote a bf16 tensor): the generated
        # code uses the literal at full precision too.
        dt = torch.float32 if n.dtype == torch.bfloat16 else n.dtype
        return torch.tensor(n.attrs["value"], dtype=dt, device=_device)
    if n.op == "const":
        return n.attrs["value"]
    if n.op == "view":
        x = args[0].contiguous()
        return torch.as_strided(x, n.shape, n.attrs["strides"], x.storage_offset() + n.attrs["offset"])
    if n.op == "pointwise":
        if n.attrs["fn"] == "cat":
            return torch.cat([a.expand(i.shape) for a, i in zip(args, n.inputs)], n.attrs["dim"])
        if n.attrs["fn"] == "convert":
            return args[0].to(n.dtype)
        return POINTWISE[n.attrs["fn"]][1](*args)
    if n.op == "gather":
        return torch.nn.functional.embedding(args[1], args[0])
    if n.op == "reduce":
        return args[0].sum(-1, keepdim=True) if n.attrs["fn"] == "sum" else args[0].amax(-1, keepdim=True)
    if n.op == "mm":
        if len(args) > 2 or n.attrs:
            from fusion_lab.compiler.patterns import eval_mm
            return eval_mm(n, args)
        return args[0] @ args[1]
    if n.op == "attention":
        from fusion_lab.compiler.patterns import eval_attention
        return eval_attention(n, args)
    if n.op == "bmm":
        return torch.bmm(args[0], args[1])
    raise NotImplementedError(n.op)


@torch.no_grad()
def interpret(g: Graph, inputs: list[torch.Tensor], fp32: bool = False) -> list[torch.Tensor]:
    """Evaluate the graph op by op. fp32=True: evaluate bf16 values in fp32 (explicit
    conversions still round), so that comparing two graphs shows what a rewrite changed,
    not bf16 rounding noise."""
    def up(t):
        return t.float() if fp32 and t.dtype == torch.bfloat16 else t
    last = {}
    for k, n in enumerate(g.nodes):
        for i in n.inputs:
            last[i.id] = k
    keep = {o.id for o in g.outputs}
    env: dict[int, torch.Tensor] = {}
    for k, n in enumerate(g.nodes):
        if n.op == "input":
            env[n.id] = up(inputs[n.attrs["index"]])
        elif n.op == "pointwise" and n.attrs["fn"] == "convert" and fp32:
            env[n.id] = up(env[n.inputs[0].id].to(n.dtype))
        else:
            env[n.id] = up(eval_node(n, [env[i.id] for i in n.inputs]))
        for i in n.inputs:                     # free values after their last use
            if last.get(i.id) == k and i.id not in keep:
                env.pop(i.id, None)
    return [env[o.id] for o in g.outputs]
