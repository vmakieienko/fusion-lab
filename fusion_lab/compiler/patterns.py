"""Pattern rewrites behind two Stage 6 flags. They run after the generic passes, before fusion.

  matmul_epilogues  (flag `epilogue`)
      mm(a, b) + broadcast bias        -> mm(a, b, bias)              torch.addmm
      tanh-GELU of that                -> mm(a, b, bias, act=gelu)    aten._addmm_activation
      The GELU is recognized numerically: a cone of pointwise ops whose only tensor leaf is
      the matmul output, and which computes F.gelu(x, approximate="tanh") on a test ramp.

  fuse_attention  (flag `attention`)
      bmm(P, v) with P = softmax(where(causal, -inf, scale · bmm(q, kᵀ)))
                                       -> attention(q_base, k_base, v_base)
      q, k and v are read in place through their strides (fitted from the view chains), so
      their producer is stored once and never copied per head. If the result only feeds the
      usual head merge [B, H, T, D] -> [B, T, H, D], the kernel writes that layout directly.
      Matched only when the head dim is 64, T is a multiple of 64 and the accesses are
      float4-aligned; otherwise the graph is left alone.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fusion_lab.compiler import ir
from fusion_lab.compiler.ir import Graph, Node, eval_node, view
from fusion_lab.compiler.passes import dce


def _is_reshape(v: Node) -> bool:
    if v.op != "view" or v.attrs["offset"] != 0 or v.numel != v.inputs[0].numel:
        return False
    s, ok = 1, True
    for d, st in zip(reversed(v.shape), reversed(v.attrs["strides"])):
        if d != 1 and st != s:
            ok = False
        s *= d
    return ok


def _through_reshapes(n: Node, path: list[Node]) -> Node:
    while _is_reshape(n):
        path.append(n)
        n = n.inputs[0]
    return n


def _scalar_value(n: Node):
    while n.op == "view":
        n = n.inputs[0]
    return n.attrs["value"] if n.op == "scalar" else None


def _const_value(n: Node) -> torch.Tensor | None:
    """Value of a view chain over a constant."""
    if n.op == "const":
        return n.attrs["value"]
    if n.op == "view":
        inner = _const_value(n.inputs[0])
        return None if inner is None else eval_node(n, [inner])
    return None


def _replace_uses(g: Graph, old: Node, new: Node) -> None:
    for n in g.nodes:
        n.inputs = [new if i is old else i for i in n.inputs]
    g.outputs = [new if o is old else o for o in g.outputs]


# ---------------------------------------------------------------------------
# Matmul epilogues
# ---------------------------------------------------------------------------

def _bias_of(add: Node, m: Node) -> Node | None:
    """The 1-D constant that `add` adds to matmul output m (broadcast over rows), if any."""
    other = add.inputs[1] if add.inputs[0] is m else add.inputs[0]
    if other.op != "view" or other.attrs["offset"] != 0 or other.inputs[0].op != "const":
        return None
    c = other.inputs[0]
    if c.shape != (m.shape[-1],) or other.attrs["strides"] != (0, 1):
        return None
    return c


def _eval(n: Node, env: dict) -> torch.Tensor:
    """Evaluate n from the values in env (module-level, so no closure keeps env alive)."""
    if n.id not in env:
        env[n.id] = eval_node(n, [_eval(i, env) for i in n.inputs])
    return env[n.id]


def _gelu_root(m: Node, g: Graph, users, approximate: str = "tanh") -> tuple[Node, Node] | None:
    """(root of a GELU of m, the node it reads: m or its one reshape view). approximate:
    "tanh" (GPT-2) or "none" (erf, BERT)."""
    x = m
    if len(users[m.id]) == 1 and _is_reshape(users[m.id][0]):
        x = users[m.id][0]
    reach, stack = [], list(users[x.id])
    seen = set()
    while stack:
        n = stack.pop()
        if n.id in seen or n.op != "pointwise":
            continue
        seen.add(n.id)
        reach.append(n)
        stack.extend(users[n.id])
    pos = {n.id: i for i, n in enumerate(g.nodes)}
    for cand in sorted(reach, key=lambda n: -pos[n.id]):
        if cand.shape != x.shape or cand.dtype != x.dtype:
            continue
        cone, ok, stack = {}, True, [cand]
        while stack and ok:
            n = stack.pop()
            if n.id in cone or n is x:
                continue
            if n.op == "pointwise":
                cone[n.id] = n
                stack.extend(n.inputs)
            elif _scalar_value(n) is None:
                ok = False                     # another tensor leaf
        if not ok or any(u.id not in cone for u in users[x.id]):
            continue
        if any(u.id not in cone for n in cone.values() if n is not cand for u in users[n.id]):
            continue
        if cand in g.outputs:
            continue
        # Numerical identity check on a ramp.
        t = torch.linspace(-6, 6, x.numel, device=ir.device()).view(x.shape)
        env = {x.id: t}
        ok = float((_eval(cand, env) - F.gelu(t, approximate=approximate)).abs().max()) < 1e-5
        env.clear()
        if ok:
            return cand, x
    return None


def matmul_epilogues(g: Graph, erf: bool = False) -> Graph:
    """Bias adds, then a following tanh-GELU (act "gelu"), into the matmul. erf=True also takes
    an erf-GELU (act "gelu_erf"): the TK backend applies it in the GEMM epilogue; cuBLASLt's
    GELU epilogue is the tanh form only."""
    users = g.users()
    for a in list(g.nodes):
        if a.op != "pointwise" or a.attrs["fn"] != "add":
            continue
        m = next((i for i in a.inputs if i.op == "mm" and len(i.inputs) == 2), None)
        if m is None or len(users[m.id]) != 1 or a.shape != m.shape:
            continue
        bias = _bias_of(a, m)
        if bias is None:
            continue
        a.op, a.inputs, a.attrs = "mm", [m.inputs[0], m.inputs[1], bias], {"bias": True}
    g = dce(g)
    users = g.users()
    for m in [n for n in g.nodes if n.op == "mm" and n.attrs.get("bias")]:
        found, act = _gelu_root(m, g, users), "gelu"
        if found is None and erf:
            found, act = _gelu_root(m, g, users, "none"), "gelu_erf"
        if found is not None:
            root, x = found
            m.attrs["act"] = act
            _replace_uses(g, root, x)
            g = dce(g)
            users = g.users()
    return g


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

def _fit_strides(opnd: Node, B: int, H: int, transposed: bool):
    """(base, (sb, sh, st, sd), offset, G) such that opnd[b*H + h, t, d] (or [.., d, t] when
    transposed) reads base_flat[offset + b*sb + (h // G)*sh + t*st + d*sd]; None if not
    affine. G > 1: grouped-query attention, G query heads share one key/value head."""
    chain, n = [], opnd
    while n.op == "view":
        chain.append(n)
        n = n.inputs[0]
    base = n
    if base.op == "scalar":
        return None
    a = torch.arange(base.numel, device=ir.device()).view(base.shape)
    for v in reversed(chain):
        a = eval_node(v, [a])
    a = a.reshape(B, H, *opnd.shape[1:])
    if transposed:
        a = a.transpose(-1, -2)
    for G in [1] + [g for g in range(2, H + 1) if H % g == 0]:
        a5 = a.reshape(B, H // G, G, *a.shape[2:])
        if G > 1 and not torch.equal(a5, a5[:, :, :1].expand_as(a5)):
            continue
        fit = _affine(a5[:, :, 0])
        if fit is not None:
            return base, fit[0], fit[1], G
    return None


def _affine(a: torch.Tensor):
    off = int(a[0, 0, 0, 0])
    strides = []
    for d in range(4):
        if a.shape[d] == 1:
            strides.append(0)
            continue
        idx = [0, 0, 0, 0]
        idx[d] = 1
        strides.append(int(a[tuple(idx)]) - off)
    grid = off + sum(torch.arange(s, device=ir.device()).view([-1 if k == d else 1 for k in range(4)]) * st
                     for d, (s, st) in enumerate(zip(a.shape, strides)))
    if not torch.equal(a, grid.expand_as(a)):
        return None
    return tuple(strides), off


def _match_attention(n2: Node, users):
    """Return (q, k, v, B, H, T, D, scale, causal, pattern nodes) or None."""
    if n2.op != "bmm":
        return None
    pat: list[Node] = []
    P3, v = n2.inputs
    div = _through_reshapes(P3, pat)
    if div.op != "pointwise" or div.attrs["fn"] != "div":
        return None
    e, rs_v = div.inputs
    if rs_v.op != "view" or rs_v.inputs[0].op != "reduce" or rs_v.inputs[0].attrs["fn"] != "sum" \
            or rs_v.inputs[0].inputs[0] is not e or e.op != "pointwise" or e.attrs["fn"] != "exp":
        return None
    sub = e.inputs[0]
    if sub.op != "pointwise" or sub.attrs["fn"] != "sub":
        return None
    x, rm_v = sub.inputs
    if rm_v.op != "view" or rm_v.inputs[0].op != "reduce" or rm_v.inputs[0].attrs["fn"] != "max" \
            or rm_v.inputs[0].inputs[0] is not x:
        return None
    pat += [div, e, rs_v, rs_v.inputs[0], sub, rm_v, rm_v.inputs[0]]
    causal, cond = False, None
    if x.op == "pointwise" and x.attrs["fn"] == "where":
        cond, tval, fval = x.inputs
        if _scalar_value(tval) != float("-inf"):
            return None
        pat.append(x)
        x = fval
    scale = 1.0
    if x.op == "pointwise" and x.attrs["fn"] == "mul":
        sv = [_scalar_value(i) for i in x.inputs]
        if sv[1] is not None or sv[0] is not None:
            scale = float(sv[1] if sv[1] is not None else sv[0])
            pat.append(x)
            x = x.inputs[0] if sv[1] is not None else x.inputs[1]
    n1 = _through_reshapes(x, pat)
    if n1.op != "bmm":
        return None
    pat.append(n1)
    q, k = n1.inputs
    BH, T, T2 = n1.shape
    D = q.shape[-1]
    if T != T2 or D != 64 or T % 64 or v.shape != (BH, T, D) or n2.shape != (BH, T, D):
        return None
    four = next((p for p in [div, e, sub] if len(p.shape) == 4), None)
    B, H = (four.shape[0], four.shape[1]) if four is not None else (BH, 1)
    if cond is not None:
        mask = _const_value(cond)
        if mask is None:
            return None
        want = torch.triu(torch.ones(T, T, dtype=torch.bool, device=mask.device), 1)
        if not torch.equal(mask.reshape(-1, T, T), want.expand(mask.numel() // (T * T), T, T)):
            return None
        causal = True
    # Every intermediate must be private to the pattern.
    ids = {p.id for p in pat} | {n2.id}
    if any(u.id not in ids for p in pat for u in users[p.id]):
        return None
    fits = [_fit_strides(q, B, H, False), _fit_strides(k, B, H, True), _fit_strides(v, B, H, False)]
    if any(f is None for f in fits):
        return None
    for _, (sb, sh, st, sd), off, _g in fits:
        if sd != 1 or any(s % 4 for s in (sb, sh, st, off)):
            return None
    if fits[0][3] != 1:
        return None
    return fits, B, H, T, D, scale, causal


def fuse_attention(g: Graph) -> Graph:
    users = g.users()
    for n2 in list(g.nodes):
        m = _match_attention(n2, users)
        if m is None:
            continue
        fits, B, H, T, D, scale, causal = m
        attrs = {"B": B, "H": H, "T": T, "D": D, "scale": scale, "causal": causal}
        for name, (_, strides, off, G) in zip("qkv", fits):
            attrs[f"{name}_strides"], attrs[f"{name}_offset"], attrs[f"{name}_group"] = strides, off, G
        # Output layout: [B, T, H, D] if the only consumer is the head merge, else [B, H, T, D].
        merge = None
        if len(users[n2.id]) == 1 and users[n2.id][0].op == "view" and users[n2.id][0].shape == (B, T, H, D):
            u = users[n2.id][0]
            a = torch.arange(n2.numel, device=ir.device()).view(n2.shape)
            if torch.equal(eval_node(u, [a]), a.view(B, H, T, D).transpose(1, 2)):
                merge = u
        if merge is not None:
            attrs["layout"], shape, attrs["out_strides"] = "bthd", (B, T, H, D), (T * H * D, D, H * D)
        else:
            attrs["layout"], shape, attrs["out_strides"] = "bhtd", (B, H, T, D), (H * T * D, T * D, D)
        node = Node("attention", [f[0] for f in fits], shape, n2.dtype, attrs, n2.src)
        g.nodes.insert(g.nodes.index(n2), node)
        if merge is not None:
            _replace_uses(g, merge, node)
        else:
            flat = view(node, n2.shape, (T * D, D, 1), 0, n2.src)
            _replace_uses(g, n2, flat)
            g.nodes.insert(g.nodes.index(node) + 1, flat)
        g = dce(g)
        users = g.users()
    return g


def eval_attention(n: Node, args: list[torch.Tensor]) -> torch.Tensor:
    a = n.attrs
    B, H, T, D = a["B"], a["H"], a["T"], a["D"]
    qkv = []
    for name, x in zip("qkv", args):
        flat = x.contiguous().reshape(-1)
        G = a.get(f"{name}_group", 1)
        y = torch.as_strided(flat, (B, H // G, T, D), a[f"{name}_strides"], a[f"{name}_offset"])
        qkv.append(y.repeat_interleave(G, dim=1) if G > 1 else y)
    q, k, v = qkv
    s = (q @ k.transpose(-1, -2)) * a["scale"]
    if a["causal"]:
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=s.device), 1), float("-inf"))
    o = torch.softmax(s, -1) @ v
    return o.transpose(1, 2).contiguous() if a["layout"] == "bthd" else o.contiguous()


def eval_mm(n: Node, args: list[torch.Tensor]) -> torch.Tensor:
    y = args[0] @ args[1]
    if len(args) > 2:
        y = y + args[2]
    if n.attrs.get("act") == "gelu":
        y = F.gelu(y, approximate="tanh")
    elif n.attrs.get("act") == "gelu_erf":
        y = F.gelu(y)
    return y

