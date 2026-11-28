"""Graph passes on the IR. Each takes a Graph and returns a (possibly new) Graph.

  constant_fold      evaluate compute nodes whose inputs are all constants (the causal mask
                     slice and its negation, arange). Views of constants (transposed
                     weights, broadcast biases) are left as views: they cost nothing and the
                     matmul or kernel reads them in place.
  simplify_views     compose chains of views into one strided access on the producing node,
                     wherever PyTorch's stride rules allow it, and drop identity views
  cse                merge identical scalars and identical views of the same node
  dce                drop nodes the outputs don't depend on

`run_passes` applies them in order and records the node counts after each one.
"""

from __future__ import annotations

import math

import torch

from fusion_lab.compiler import ir
from fusion_lab.compiler.ir import Graph, Node

COMPUTE = ("pointwise", "reduce", "gather", "mm", "bmm")


def _replace_uses(g: Graph, old: Node, new: Node) -> None:
    for n in g.nodes:
        n.inputs = [new if i is old else i for i in n.inputs]
    g.outputs = [new if o is old else o for o in g.outputs]


def dce(g: Graph) -> Graph:
    live = set()
    stack = list(g.outputs)
    while stack:
        n = stack.pop()
        if n.id in live:
            continue
        live.add(n.id)
        stack.extend(n.inputs)
    return Graph([n for n in g.nodes if n.id in live or n.op == "input"], g.inputs, g.outputs)


def constant_fold(g: Graph) -> Graph:
    for n in g.nodes:
        if n.op not in COMPUTE or not n.inputs:
            continue
        if not all(_is_constant(i) for i in n.inputs):
            continue
        # Don't materialize broadcasts: only fold if the result is no larger than an input.
        biggest = max(_root(i).numel for i in n.inputs)
        if n.numel > biggest:
            continue
        value = ir.interpret(Graph(_ancestors(n), [], [n]), [])[0].contiguous()
        n.op, n.inputs, n.attrs = "const", [], {"value": value, "name": f"folded {n.attrs.get('fn', n.op)}"}
    return dce(g)


def _root(n: Node) -> Node:
    while n.op == "view":
        n = n.inputs[0]
    return n


def _is_constant(n: Node) -> bool:
    return _root(n).op in ("const", "scalar")


def _ancestors(n: Node) -> list[Node]:
    order, seen = [], set()

    def visit(m):
        if m.id in seen:
            return
        seen.add(m.id)
        for i in m.inputs:
            visit(i)
        order.append(m)
    visit(n)
    return order


def _contiguous_strides(shape) -> tuple[int, ...]:
    s, out = 1, []
    for d in reversed(shape):
        out.append(s)
        s *= d
    return tuple(reversed(out))


def simplify_views(g: Graph) -> Graph:
    for n in g.nodes:
        if n.op != "view":
            continue
        src = n.inputs[0]
        if src.op == "view" and "vfn" in n.attrs:
            # src is already composed onto its producer; try n's view op on src's strided map.
            base = torch.empty(src.inputs[0].shape, dtype=n.dtype, device="meta")
            m_src = torch.as_strided(base, src.shape, src.attrs["strides"], src.attrs["offset"])
            try:
                m = n.attrs["vfn"](m_src)
            except RuntimeError:
                m = None                  # e.g. merging a permuted dim: needs a copy, keep the chain
            if m is not None:
                n.inputs = [src.inputs[0]]
                n.attrs.update(strides=tuple(m.stride()), offset=m.storage_offset())
                n.attrs["vfn"] = _compose(src.attrs.get("vfn"), n.attrs["vfn"])
    # Identity views: same shape as their input, contiguous, no offset.
    for n in list(g.nodes):
        if n.op == "view" and n.shape == n.inputs[0].shape and n.attrs["offset"] == 0 and \
                _same_strides(n.shape, n.attrs["strides"], _contiguous_strides(n.shape)):
            _replace_uses(g, n, n.inputs[0])
    return dce(g)


def _compose(f, h):
    if f is None:
        return None
    return lambda m: h(f(m))


def _same_strides(shape, a, b) -> bool:
    # Strides of size-1 dims don't matter.
    return all(x == y for d, x, y in zip(shape, a, b) if d != 1)


def cse(g: Graph) -> Graph:
    seen: dict[tuple, Node] = {}
    for n in g.nodes:
        key = None
        if n.op == "scalar":
            key = ("scalar", n.attrs["value"], n.dtype)
        elif n.op == "view":
            key = ("view", n.inputs[0].id, n.shape, n.attrs["strides"], n.attrs["offset"])
        elif n.op == "pointwise":
            key = ("pointwise", n.attrs["fn"], n.attrs.get("dim"), tuple(i.id for i in n.inputs))
        if key is None:
            continue
        if key in seen:
            _replace_uses(g, n, seen[key])
        else:
            seen[key] = n
    return dce(g)


PIPELINE = [("constant_fold", constant_fold), ("simplify_views", simplify_views), ("cse", cse)]


def run_passes(g: Graph, check_inputs: list[torch.Tensor] | None = None, tol: float = 1e-4,
               extra: list | None = None) -> tuple[Graph, list[dict]]:
    """Run PIPELINE, then `extra` (name, fn, tol) passes; return the graph and per-pass stats.
    With check_inputs, verify each pass against the interpreter output of the unoptimized
    graph. The extra passes change the rounding (cuBLASLt's GELU, online softmax), so they
    carry their own tolerance."""
    # bf16 graphs are checked in fp32 (ir.interpret(fp32=True)), against the same tolerances.
    ref = ir.interpret(g, check_inputs, fp32=True) if check_inputs is not None else None
    stats = [{"pass": "lowered", "nodes": len(g.nodes), **g.counts()}]
    for name, fn, *pass_tol in [(n, f) for n, f in PIPELINE] + list(extra or []):
        g = fn(g)
        st = {"pass": name, "nodes": len(g.nodes), **g.counts()}
        if ref is not None:
            out = ir.interpret(g, check_inputs, fp32=True)
            st["max_diff"] = max(float((a - b).abs().max()) for a, b in zip(out, ref))
            limit = pass_tol[0] if pass_tol else tol
            if any(n.op == "pointwise" and n.attrs["fn"] == "convert" for n in g.nodes):
                # Explicit roundings to bf16 inside the graph turn tiny fp32 differences into
                # one-ulp flips: allow two units in the last place of the largest output.
                limit = max(limit, 2 ** -7 * max(float(r.abs().max()) for r in ref))
            assert st["max_diff"] <= limit, f"pass {name} changed the result by {st['max_diff']}"
        stats.append(st)
    return g, stats
