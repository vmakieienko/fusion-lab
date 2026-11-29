"""Capture a PyTorch module with torch.export and lower it to the compiler's IR.

torch.export gives a graph of core ATen ops. Lowering maps each op to IR nodes and
decomposes the composite ones into primitives, so the compiler has to rediscover their
fusion itself:

  native_layer_norm   sum, mul 1/N, sub, mul, sum, add eps, rsqrt, mul, mul w, add b
  _softmax            max, sub, exp, sum, div
  gelu (tanh)         0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))
  addmm               mm + broadcast bias  (the bias add becomes a fusible pointwise op)
  clone               identity: the IR has value semantics; layout is fusion's decision

View ops (view, permute, transpose, expand, slice, split, unsqueeze, ...) become `view`
nodes computed with PyTorch's own stride logic on meta tensors.
"""

from __future__ import annotations

import math
import operator

import torch

from fusion_lab.compiler import ir
from fusion_lab.compiler.ir import Graph, Node

aten = torch.ops.aten


def _src(fx_node) -> str:
    stack = fx_node.meta.get("nn_module_stack") or {}
    path = list(stack.values())[-1][0] if stack else ""
    return f"{path}: {fx_node.target.__name__ if hasattr(fx_node.target, '__name__') else fx_node.target}"


def _ln(x: Node, w: Node, b: Node, eps: float, src: str) -> tuple[Node, Node, Node]:
    n = x.shape[-1]
    inv_n = ir.scalar(1.0 / n, x.dtype, src)
    mean = ir.pointwise("mul", [ir.reduce("sum", x, src), inv_n], src)
    d = ir.pointwise("sub", [x, mean], src)
    var = ir.pointwise("mul", [ir.reduce("sum", ir.pointwise("mul", [d, d], src), src), inv_n], src)
    rstd = ir.pointwise("rsqrt", [ir.pointwise("add", [var, ir.scalar(float(eps), x.dtype, src)], src)], src)
    y = ir.pointwise("mul", [d, rstd], src)
    y = ir.pointwise("add", [ir.pointwise("mul", [y, w], src), b], src)
    return y, mean, rstd


def _softmax(x: Node, src: str) -> Node:
    e = ir.pointwise("exp", [ir.pointwise("sub", [x, ir.reduce("max", x, src)], src)], src)
    return ir.pointwise("div", [e, ir.reduce("sum", e, src)], src)


def _gelu(x: Node, approximate: str, src: str) -> Node:
    def s(v):
        return ir.scalar(v, x.dtype, src)
    if approximate == "tanh":
        x3 = ir.pointwise("mul", [ir.pointwise("mul", [x, x], src), x], src)
        inner = ir.pointwise("mul", [ir.pointwise("add", [x, ir.pointwise("mul", [x3, s(0.044715)], src)], src),
                                     s(math.sqrt(2 / math.pi))], src)
        t = ir.pointwise("add", [ir.pointwise("tanh", [inner], src), s(1.0)], src)
    else:
        t = ir.pointwise("add", [ir.pointwise("erf", [ir.pointwise("mul", [x, s(1 / math.sqrt(2))], src)], src), s(1.0)], src)
    return ir.pointwise("mul", [ir.pointwise("mul", [x, s(0.5)], src), t], src)


def _as_node(v, src: str, like: Node | None = None) -> Node:
    if isinstance(v, Node):
        return v
    dtype = like.dtype if like is not None and like.dtype.is_floating_point else torch.float32
    if isinstance(v, bool):
        dtype = torch.bool
    return ir.scalar(float(v) if dtype.is_floating_point else v, dtype, src)


def lower(ep: torch.export.ExportedProgram) -> Graph:
    sig = ep.graph_signature
    consts = {**ep.state_dict, **ep.constants}
    param_of = {**sig.inputs_to_parameters, **sig.inputs_to_buffers, **sig.inputs_to_lifted_tensor_constants}
    env: dict[str, object] = {}
    inputs: list[Node] = []
    outputs: list[Node] = []
    nodes: list[Node] = []

    def add(n: Node) -> Node:
        return n

    for fx in ep.graph.nodes:
        if fx.op == "placeholder":
            v = fx.meta["val"]
            if fx.name in param_of:
                t = consts[param_of[fx.name]].detach().contiguous()
                env[fx.name] = Node("const", [], tuple(t.shape), t.dtype, {"value": t, "name": param_of[fx.name]}, param_of[fx.name])
            else:
                n = Node("input", [], tuple(v.shape), v.dtype, {"index": len(inputs)}, fx.name)
                inputs.append(n)
                env[fx.name] = n
            continue
        if fx.op == "output":
            outs = fx.args[0]
            outputs = [env[o.name] for o in (outs if isinstance(outs, (list, tuple)) else [outs])]
            continue

        t, src = fx.target, _src(fx)
        a = [env[x.name] if isinstance(x, torch.fx.Node) else
             ([env[y.name] if isinstance(y, torch.fx.Node) else y for y in x] if isinstance(x, (list, tuple)) else x)
             for x in fx.args]
        kw = fx.kwargs
        val = fx.meta.get("val")

        if t is operator.getitem:
            r = a[0][a[1]]
        elif t in (aten.view.default, aten._unsafe_view.default, aten.reshape.default):
            r = ir.meta_view(a[0], lambda m, s=tuple(a[1]): m.view(s), src)
        elif t is aten.permute.default:
            r = ir.meta_view(a[0], lambda m, p=tuple(a[1]): m.permute(p), src)
        elif t is aten.transpose.int:
            r = ir.meta_view(a[0], lambda m, i=a[1], j=a[2]: m.transpose(i, j), src)
        elif t is aten.t.default:
            r = ir.meta_view(a[0], lambda m: m.t(), src)
        elif t is aten.expand.default:
            r = ir.meta_view(a[0], lambda m, s=tuple(a[1]): m.expand(s), src)
        elif t is aten.unsqueeze.default:
            r = ir.meta_view(a[0], lambda m, d=a[1]: m.unsqueeze(d), src)
        elif t is aten.squeeze.dim:
            r = ir.meta_view(a[0], lambda m, d=a[1]: m.squeeze(d), src)
        elif t is aten.select.int:
            r = ir.meta_view(a[0], lambda m, d=a[1], i=a[2]: m.select(d, i), src)
        elif t is aten.slice.Tensor:
            dim, start, end, step = (list(a[1:]) + [0, None, None, 1][len(a) - 1:])[:4]
            r = ir.meta_view(a[0], lambda m, d=dim, sl=slice(start, end, step): m[(slice(None),) * (d % m.dim()) + (sl,)], src)
        elif t in (aten.split_with_sizes.default, aten.split.Tensor):
            dim = a[2] if len(a) > 2 else 0
            sizes = [o.shape[dim] for o in val]
            starts = [sum(sizes[:i]) for i in range(len(sizes))]
            r = tuple(ir.meta_view(a[0], lambda m, s=s, n=n, d=dim: m.narrow(d, s, n), src) for s, n in zip(starts, sizes))
        elif t is aten._to_copy.default:           # dtype conversion (bf16 models); layout/device ignored
            dt = kw.get("dtype") or a[0].dtype
            r = a[0] if dt == a[0].dtype else ir.pointwise("convert", [a[0]], src, dtype=dt)
        elif t in (aten.clone.default, aten.alias.default, aten.contiguous.default, aten.detach.default):
            r = a[0]
        elif t in (aten.add.Tensor, aten.sub.Tensor, aten.mul.Tensor, aten.div.Tensor):
            fn = {aten.add.Tensor: "add", aten.sub.Tensor: "sub", aten.mul.Tensor: "mul", aten.div.Tensor: "div"}[t]
            like = a[0] if isinstance(a[0], Node) else a[1]
            x, y = _as_node(a[0], src, like), _as_node(a[1], src, like)
            alpha = kw.get("alpha", 1)
            if alpha != 1:
                y = ir.pointwise("mul", [y, ir.scalar(float(alpha), like.dtype, src)], src)
            r = ir.pointwise(fn, [x, y], src)
        elif t in (aten.neg.default, aten.rsqrt.default, aten.sigmoid.default, aten.exp.default, aten.tanh.default):
            r = ir.pointwise(t.__name__.split(".")[0], [a[0]], src)
        elif t is aten.pow.Tensor_Scalar:
            if a[1] == 2:
                r = ir.pointwise("mul", [a[0], a[0]], src)
            elif a[1] == 3:
                r = ir.pointwise("mul", [ir.pointwise("mul", [a[0], a[0]], src), a[0]], src)
            else:
                raise NotImplementedError(f"pow with exponent {a[1]}")
        elif t is aten.mean.dim:
            dims = [d % len(a[0].shape) for d in a[1]]
            assert dims == [len(a[0].shape) - 1], "mean over the last axis only"
            r = ir.pointwise("mul", [ir.reduce("sum", a[0], src), ir.scalar(1.0 / a[0].shape[-1], a[0].dtype, src)], src)
            if not (len(a) > 2 and a[2]):
                r = ir.meta_view(r, lambda m: m.squeeze(-1), src)
        elif t is aten.cat.default:
            parts, dim = a[0], (a[1] if len(a) > 1 else 0) % len(a[0][0].shape)
            offsets = [0]
            for p in parts:
                offsets.append(offsets[-1] + p.shape[dim])
            r = Node("pointwise", list(parts), tuple(val.shape), val.dtype,
                     {"fn": "cat", "dim": dim, "offsets": offsets}, src)
        elif t is aten.scalar_tensor.default:
            r = ir.scalar(float(a[0]), kw.get("dtype") or torch.float32, src)
        elif t is aten.where.self:
            like = a[1] if isinstance(a[1], Node) else (a[2] if isinstance(a[2], Node) else None)
            r = ir.pointwise("where", [a[0], _as_node(a[1], src, like), _as_node(a[2], src, like)], src)
        elif t is aten.bitwise_not.default:
            r = ir.pointwise("not", [a[0]], src)
        elif t is aten.arange.start_step or t is aten.arange.start or t is aten.arange.default:
            ar = torch.arange(*fx.args, dtype=val.dtype, device=ir.device())
            r = Node("const", [], tuple(ar.shape), ar.dtype, {"value": ar}, src)
        elif t is aten.embedding.default:
            w, ids = a[0], a[1]
            r = Node("gather", [w, ids], tuple(ids.shape) + (w.shape[1],), w.dtype, {}, src)
        elif t is aten.addmm.default:
            r = ir.pointwise("add", [Node("mm", [a[1], a[2]], (a[1].shape[0], a[2].shape[1]), a[1].dtype, {}, src), a[0]], src)
        elif t is aten.mm.default:
            r = Node("mm", [a[0], a[1]], (a[0].shape[0], a[1].shape[1]), a[0].dtype, {}, src)
        elif t is aten.bmm.default:
            r = Node("bmm", [a[0], a[1]], (a[0].shape[0], a[0].shape[1], a[1].shape[2]), a[0].dtype, {}, src)
        elif t is aten.native_layer_norm.default:
            r = _ln(a[0], a[2], a[3], a[4], src)
        elif t is aten._softmax.default:
            assert a[1] in (-1, len(a[0].shape) - 1), "softmax over the last axis only"
            r = _softmax(a[0], src)
        elif t is aten.gelu.default:
            r = _gelu(a[0], kw.get("approximate", "none"), src)
        else:
            raise NotImplementedError(f"lowering for {t} ({fx.name})")
        env[fx.name] = r

    return _toposort(inputs, outputs)


def _toposort(inputs: list[Node], outputs: list[Node]) -> Graph:
    order, seen = [], set()

    def visit(n: Node):
        stack = [(n, False)]
        while stack:
            m, done = stack.pop()
            if done:
                order.append(m)
                continue
            if m.id in seen:
                continue
            seen.add(m.id)
            stack.append((m, True))
            stack.extend((i, False) for i in reversed(m.inputs) if i.id not in seen)
    for i in inputs:
        visit(i)
    for o in outputs:
        visit(o)
    return Graph(order, inputs, outputs)


def capture(module: torch.nn.Module, example_inputs: tuple) -> Graph:
    ir.set_device(next((t.device for t in example_inputs if isinstance(t, torch.Tensor)), "cuda"))
    with torch.no_grad():
        ep = torch.export.export(module, example_inputs).run_decompositions()
    return lower(ep)
