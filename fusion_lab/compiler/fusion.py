"""Fusion: decide which values are written to memory and group the rest into kernels.

Decisions, in order:

1. Matmul operands. mm/bmm are library calls (cuBLAS through PyTorch). An operand that is a
   single strided view of a value, with a layout cuBLAS accepts (one unit-stride inner dim),
   is passed as that view, and the value is materialized. Any other operand (e.g. the
   per-head q, k, v views at batch > 1, which no single batch stride describes) gets an
   explicit `copy` node, materialized contiguously; the copy then fuses with its producer.
2. Graph outputs are materialized.
3. A pointwise value used by more than one consumer is materialized if recomputing it in
   each consumer would reload more than one full-size tensor; otherwise it is inlined
   (recomputed) wherever it is used. Broadcast loads (biases, LayerNorm weights) are free.
4. Reductions are never materialized on their own. Reductions over rows of the same shape
   that feed each other (LayerNorm's mean and variance, softmax's max and sum) form a *row
   kernel*, together with every materialized value that depends on them (the normalized
   output, the softmax probabilities) and every materialized value of the same row shape
   that only feeds them (the residual add before a LayerNorm: computed, stored, and reduced
   in one pass).
5. The remaining materialized values become pointwise kernels. Independent pointwise
   kernels with the same number of elements and the same inputs (q, k and v copies) are
   merged into one launch.

The result is a list of steps in execution order: library matmuls and generated kernels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from fusion_lab.compiler import ir
from fusion_lab.compiler.ir import Graph, Node, eval_node, meta_view
from fusion_lab.compiler.options import Options

BUFFER_OPS = ("input", "const", "mm", "bmm", "attention")
LIBRARY = ("mm", "bmm")


@dataclass(eq=False)
class Step:
    kind: str                                 # "pointwise" | "row" | "attention" | "mm" | "bmm"
    roots: list[Node]                         # values this step writes
    reduces: list[Node] = field(default_factory=list)
    row_shape: tuple[int, ...] | None = None
    name: str = ""

    def reads(self, materialized: set[int]) -> set[int]:
        """Materialized values this step loads."""
        if self.kind in ("mm", "bmm", "attention"):
            return {_base(i).id for i in self.roots[0].inputs if _base(i).op != "scalar"}
        own = {r.id for r in self.roots}
        out, seen = set(), set()
        stack = [i for r in self.roots for i in r.inputs] + [i for r in self.reduces for i in r.inputs]
        while stack:
            n = stack.pop()
            if n.id in seen:
                continue
            seen.add(n.id)
            if n.id in own:
                stack.extend(n.inputs)
            elif n.op in BUFFER_OPS or n.id in materialized:
                out.add(n.id)
            elif n.op != "scalar":
                stack.extend(n.inputs)
        return out


def _base(n: Node) -> Node:
    while n.op == "view":
        n = n.inputs[0]
    return n


def _single_view(n: Node) -> tuple[Node, tuple, tuple, int] | None:
    """(base, shape, strides, offset) if n is a value or one view of a non-view value."""
    if n.op != "view":
        s, st = 1, []
        for d in reversed(n.shape):
            st.append(s)
            s *= d
        return n, n.shape, tuple(reversed(st)), 0
    if n.inputs[0].op == "view":
        return None
    return n.inputs[0], n.shape, n.attrs["strides"], n.attrs["offset"]


def blas_compatible(shape, strides) -> bool:
    """Can cuBLAS read this 2-D matrix or 3-D batch of matrices in place?"""
    r, c = shape[-2], shape[-1]
    sr, sc = strides[-2], strides[-1]
    ok = (sc == 1 or c == 1) and sr >= max(c, 1) or (sr == 1 or r == 1) and sc >= max(r, 1)
    if len(shape) == 3 and shape[0] > 1 and strides[0] == 0:
        return False
    return ok


def _copy(n: Node, src: str) -> Node:
    return Node("pointwise", [n], n.shape, n.dtype, {"fn": "copy"}, src or n.src)


def _reads_transposed(opnd: Node) -> bool:
    """Does this matmul operand read its source with unit stride along rows rather than columns?

    Evaluates the operand's view chain on an address tensor (arange over the source). For the
    k operand of q·kᵀ, consecutive columns are 2304 floats apart and consecutive rows are
    adjacent: copying it in this layout would make the copy's reads uncoalesced."""
    chain, n = [], opnd
    while n.op == "view":
        chain.append(n)
        n = n.inputs[0]
    if not chain or n.op == "scalar" or min(opnd.shape[-2:]) < 2:
        return False
    a = torch.arange(n.numel, device=ir.device()).view(n.shape)
    for v in reversed(chain):
        a = eval_node(v, [a])
    a = a.reshape(-1, *opnd.shape[-2:])[0]
    return abs(int(a[1, 0] - a[0, 0])) == 1 and abs(int(a[0, 1] - a[0, 0])) != 1


def fuse(g: Graph, opts: Options = Options()) -> tuple[Graph, list[Step], set[int]]:
    nodes = list(g.nodes)
    materialized: set[int] = set()

    def insert_before(anchor: Node, new: Node):
        nodes.insert(nodes.index(anchor), new)

    # 1. Matmul operands. The attention kernel reads its inputs through their strides.
    for n in list(nodes):
        if n.op == "attention":
            materialized.update(i.id for i in n.inputs if i.op not in BUFFER_OPS)
        if n.op not in ("mm", "bmm"):
            continue
        for k, opnd in enumerate(n.inputs[:2]):        # inputs[2], if any: the epilogue bias
            sv = _single_view(opnd)
            if sv and blas_compatible(sv[1], sv[2]) and sv[0].op != "scalar":
                if sv[0].op not in BUFFER_OPS:
                    materialized.add(sv[0].id)
            elif opts.transposed_copy and _reads_transposed(opnd):
                # Copy in the source's order ([.., cols, rows], coalesced reads and writes) and
                # hand cuBLAS the transposed view of it.
                t = meta_view(opnd, lambda m: m.transpose(-1, -2), opnd.src)
                c = _copy(t, n.src)
                v = meta_view(c, lambda m: m.transpose(-1, -2), n.src)
                for new in (t, c, v):
                    insert_before(n, new)
                n.inputs[k] = v
                materialized.add(c.id)
            else:
                c = _copy(opnd, n.src)
                insert_before(n, c)
                n.inputs[k] = c
                materialized.add(c.id)

    # 2. Outputs.
    outputs = []
    for o in g.outputs:
        sv = _single_view(o)
        if sv is None:
            c = _copy(o, o.src)
            nodes.append(c)
            o = c
            sv = _single_view(o)
        if sv[0].op not in ("const", "input"):
            materialized.add(sv[0].id)
        outputs.append(o)
    g = Graph(nodes, g.inputs, outputs)

    # 3. Multi-consumer pointwise values.
    users = g.users()

    def consumers(n: Node) -> set[int]:
        out, stack = set(), list(users[n.id])
        while stack:
            u = stack.pop()
            if u.op == "view":
                stack.extend(users[u.id])
            else:
                out.add(u.id)
        return out

    def big_loads(n: Node) -> int:
        loads, seen, stack = set(), set(), [(i, False) for i in n.inputs]
        while stack:
            m, broadcast = stack.pop()
            if m.id in seen:
                continue
            seen.add(m.id)
            if m.op == "view":
                b = broadcast or any(s == 0 and d > 1 for s, d in zip(m.attrs["strides"], m.shape))
                stack.append((m.inputs[0], b))
            elif m.op in BUFFER_OPS or m.id in materialized:
                if not broadcast and m.op != "const" or (m.op == "const" and not broadcast and m.numel > 1 << 16):
                    loads.add(m.id)
            elif m.op in ("pointwise", "gather", "reduce"):
                stack.extend((i, broadcast) for i in m.inputs)
        return len(loads)

    for n in g.nodes:
        if n.op in ("pointwise", "gather") and n.id not in materialized:
            if len(consumers(n)) > 1 and big_loads(n) > 1:
                materialized.add(n.id)

    # 4. Row kernels.
    def inline_reach(n: Node) -> set[int]:
        """Reductions reached from n's inputs without crossing a materialized value."""
        out, seen, stack = set(), set(), list(n.inputs)
        while stack:
            m = stack.pop()
            if m.id in seen:
                continue
            seen.add(m.id)
            if m.op == "reduce":
                out.add(m.id)
                stack.extend(m.inputs)
            elif m.op in BUFFER_OPS or m.id in materialized or m.op == "scalar":
                continue
            else:
                stack.extend(m.inputs)
        return out

    by_id = {n.id: n for n in g.nodes}
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    reduces = [n for n in g.nodes if n.op == "reduce"]
    for r in reduces:
        find(r.id)
        for r2 in inline_reach(r):
            union(r.id, r2)
    roots = [n for n in g.nodes if n.id in materialized and n.op in ("pointwise", "gather")]
    root_reach = {r.id: inline_reach(r) for r in roots}
    for rid, reach in root_reach.items():
        reach = list(reach)
        for a in reach[1:]:
            union(reach[0], a)

    groups: dict[int, Step] = {}
    for r in reduces:
        gid = find(r.id)
        st = groups.setdefault(gid, Step("row", [], [], r.inputs[0].shape))
        if st.row_shape != r.inputs[0].shape:
            raise NotImplementedError(f"reductions over different row shapes in one group: {st.row_shape} vs {r.inputs[0].shape}")
        st.reduces.append(r)

    pointwise_roots = []
    for x in roots:
        reach = root_reach[x.id]
        if reach:
            st = groups[find(next(iter(reach)))]
            red_shape = st.row_shape[:-1] + (1,)
            if x.shape not in (st.row_shape, red_shape):
                raise NotImplementedError(f"{x} depends on a row reduction but has shape {x.shape}")
            st.roots.append(x)
        else:
            pointwise_roots.append(x)

    # Absorb same-shape materialized inputs of a row group's reductions (residual before LN).
    for st in (groups.values() if opts.row_absorb else ()):
        for r in st.reduces:
            m, path = r.inputs[0], []
            stack = [r.inputs[0]]
            seen = set()
            while stack:
                m = stack.pop()
                if m.id in seen:
                    continue
                seen.add(m.id)
                if m.id in materialized and m in pointwise_roots and m.shape == st.row_shape:
                    pointwise_roots.remove(m)
                    st.roots.insert(0, m)
                elif m.op == "pointwise" and m.id not in materialized and m.shape == st.row_shape:
                    stack.extend(m.inputs)
    for st in groups.values():
        if not st.roots:
            raise NotImplementedError("row reduction whose result is never stored")

    # 5. Pointwise kernels, horizontally merged when independent with identical inputs.
    steps: list[Step] = []
    pw_steps: list[Step] = []
    for x in pointwise_roots:
        st = Step("pointwise", [x])
        deps = st.reads(materialized)
        for other in pw_steps:
            o_roots = {r.id for r in other.roots}
            if opts.horizontal and other.roots[0].numel == x.numel and other.reads(materialized) == deps \
                    and not (deps & o_roots):
                other.roots.append(x)
                break
        else:
            pw_steps.append(st)
    steps = pw_steps + list(groups.values()) + [Step(n.op, [n]) for n in g.nodes if n.op in ("mm", "bmm", "attention")]

    # Execution order: dependencies first, then graph order.
    pos = {n.id: i for i, n in enumerate(g.nodes)}
    writer = {r.id: s for s in steps for r in s.roots}
    order, done = [], set()
    pending = sorted(steps, key=lambda s: min(pos[r.id] for r in s.roots))
    while pending:
        for s in pending:
            if all(d not in writer or writer[d] in done or writer[d] is s for d in s.reads(materialized)):
                order.append(s)
                done.add(s)
                pending.remove(s)
                break
        else:
            raise RuntimeError("cyclic step dependencies")
    for i, s in enumerate(order):
        s.name = _name(s, i)
    return g, order, materialized


def _tag(n: Node) -> str:
    """Short label from the node's provenance: module path without layer index, or the
    ATen op for ops at the top of the captured module (residual adds, embeddings)."""
    path, _, op = n.src.partition(":")
    parts = [p for p in path.strip().split(".") if p not in ("transformer", "h") and not p.isdigit() and p]
    if parts:
        return "_".join(parts[-2:])
    op = op.strip().split(".")[0]
    return op or "op"


def _name(s: Step, i: int) -> str:
    if s.kind == "attention":
        return "own_attention"
    if s.kind in ("mm", "bmm"):
        return f"{s.kind}_{_tag(s.roots[0])}"
    tags = []
    for r in s.roots:
        t = _tag(r)
        if t not in tags:
            tags.append(t)
    return f"own_{s.kind}_{'_'.join(tags[:3])}"
