"""CUDA C code generation for fused kernels.

Pointwise kernel: one thread per output element (flat index `i`); each root's expression is
inlined from its inputs down to materialized buffers, views turning into index arithmetic.

Row kernel: one thread block per row of the row shape [..., N]. Each thread handles the
elements j = tid, tid + BLOCK, ... (E = ceil(N / BLOCK) per thread, at most MAX_E). Every
distinct load is fetched once into registers; then each reduction is computed in turn (block
reduce with warp shuffles), later ones using the results of earlier ones, and finally the
roots are computed from the registers and stored. LayerNorm or softmax costs one read and one
write of the row, like Inductor's persistent reductions, unlike XLA's split reductions.

Index expressions only use non-negative integers, so the same strings evaluate in C and
(with / -> //) in Python; that's used to check that a row kernel reads each reduction
result at its own row.
"""

from __future__ import annotations

import math
import random
import re

import torch

from fusion_lab.compiler.fusion import Step
from fusion_lab.compiler.ir import Node
from fusion_lab.compiler.options import Options

# Register (compute) type per dtype, and the element type of buffers. bf16 is stored as raw
# 16-bit words and computed in fp32: loads widen, stores round to nearest even.
CTYPE = {torch.float32: "float", torch.bfloat16: "float", torch.bool: "bool", torch.int64: "long long"}
PTYPE = {torch.float32: "float", torch.bfloat16: "bf16_t", torch.bool: "bool", torch.int64: "long long"}


def _ld(dtype, expr: str) -> str:
    return f"bf2f({expr})" if dtype == torch.bfloat16 else expr


def _st(dtype, expr: str) -> str:
    return f"f2bf({expr})" if dtype == torch.bfloat16 else expr
MAX_E = 8
POINTWISE_BLOCK = 256

PRELUDE = r"""
typedef unsigned short bf16_t;
__device__ __forceinline__ float bf2f(bf16_t x) { return __uint_as_float(((unsigned)x) << 16); }
__device__ __forceinline__ bf16_t f2bf(float f) {
  unsigned u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16_t)0x7fc0;     // NaN
  u += 0x7fffu + ((u >> 16) & 1u);                               // round to nearest even
  return (bf16_t)(u >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ float4 ld4(const float* p) { return *(const float4*)p; }
__device__ __forceinline__ float4 ld4(const bf16_t* p) {
  const uint2 u = *(const uint2*)p;
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                     __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}
__device__ __forceinline__ void st4(float* p, float4 v) { *(float4*)p = v; }
__device__ __forceinline__ void st4(bf16_t* p, float4 v) {
  uint2 u;
  u.x = (unsigned)f2bf(v.x) | ((unsigned)f2bf(v.y) << 16);
  u.y = (unsigned)f2bf(v.z) | ((unsigned)f2bf(v.w) << 16);
  *(uint2*)p = u;
}
#define NEG_INF __int_as_float(0xff800000)
#define POS_INF __int_as_float(0x7f800000)
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}
// Block-wide reduction; result broadcast to all threads. `sh` holds 32 floats.
__device__ __forceinline__ float block_sum(float v, float* sh) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  v = threadIdx.x < (blockDim.x >> 5) ? sh[lane] : 0.f;
  if (warp == 0) v = warp_sum(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  return sh[0];
}
__device__ __forceinline__ float block_max(float v, float* sh) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  v = threadIdx.x < (blockDim.x >> 5) ? sh[lane] : NEG_INF;
  if (warp == 0) v = warp_max(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  return sh[0];
}
"""


def _cstrides(shape) -> list[int]:
    s, out = 1, []
    for d in reversed(shape):
        out.append(s)
        s *= d
    return out[::-1]


class Idx:
    """A multi-index into a tensor of `shape`, as a linear expression and/or per-dim ones."""

    def __init__(self, shape, lin: str | None = None, dims: list[str] | None = None):
        self.shape, self._lin, self._dims = tuple(shape), lin, dims

    def lin(self) -> str:
        if self._lin is None:
            terms = [f"{d}*{s}" if s != 1 else d for d, s, n in zip(self._dims, _cstrides(self.shape), self.shape) if n != 1 and d != "0"]
            self._lin = "(" + " + ".join(terms) + ")" if terms else "0"
        return self._lin

    def dims(self) -> list[str]:
        if self._dims is None:
            out = []
            for k, (n, s) in enumerate(zip(self.shape, _cstrides(self.shape))):
                if n == 1:
                    out.append("0")
                    continue
                e = self._lin if s == 1 else f"({self._lin}/{s})"
                if k > 0 and any(m != 1 for m in self.shape[:k]):
                    e = f"({e}%{n})"
                out.append(e)
            self._dims = out
        return self._dims

    def key(self) -> str:
        return self._lin if self._lin is not None else "|".join(self._dims)


def view_index(n: Node, idx: Idx, per_dim: bool = True) -> Idx:
    """Index into a view's input for index `idx` into the view, as simple as possible:

    1. a plain reshape of the whole input (contiguous strides, no offset): same linear index;
    2. each view dim reads along one input dim (permute, slice, split of a dim, broadcast):
       per-dim input indices, no division at all, provided the bounds rule out carries;
    3. otherwise: the linear input address, which the input unravels with / and %.
    """
    src = n.inputs[0]
    strides, offset = n.attrs["strides"], n.attrs["offset"]
    shape = n.shape
    cs = _cstrides(shape)
    if offset == 0 and math.prod(shape) == src.numel and all(s == c for s, c, d in zip(strides, cs, shape) if d != 1):
        return Idx(src.shape, lin=idx.lin())
    src_cs = _cstrides(src.shape)
    # Offset per input dim.
    off, rem = [], offset
    for c in src_cs:
        off.append(rem // c)
        rem %= c
    terms: list[list[str]] = [[str(o)] if o else [] for o in off]
    hi = list(off)                                   # max index reached per input dim
    ok = True
    dims = idx.dims()
    for d, (s, size) in enumerate(zip(strides, shape)):
        if s == 0 or size == 1 or dims[d] == "0":
            continue
        k = next((k for k, c in enumerate(src_cs) if src.shape[k] != 1 and s % c == 0 and (k == 0 or s < src_cs[k - 1])), None)
        if k is None:
            ok = False
            break
        coef = s // src_cs[k]
        terms[k].append(f"{dims[d]}*{coef}" if coef != 1 else dims[d])
        hi[k] += (size - 1) * coef
    if per_dim and ok and all(h < n_ for h, n_ in zip(hi, src.shape)):
        return Idx(src.shape, dims=["(" + " + ".join(t) + ")" if t else "0" for t in terms])
    lin_terms = [str(offset)] if offset else []
    lin_terms += [f"{d}*{s}" if s != 1 else d for d, s, size in zip(dims, strides, shape) if s != 0 and size != 1 and d != "0"]
    return Idx(src.shape, lin="(" + " + ".join(lin_terms) + ")" if lin_terms else "0")


def _literal(value, dtype) -> str:
    if dtype == torch.bool:
        return "true" if value else "false"
    if dtype == torch.int64:
        return f"{int(value)}LL"
    v = float(value)
    if math.isinf(v):
        return "POS_INF" if v > 0 else "NEG_INF"
    return repr(v) + "f"


OPS = {
    "add": "({0} + {1})", "sub": "({0} - {1})", "mul": "({0} * {1})", "div": "({0} / {1})",
    "max": "fmaxf({0}, {1})", "neg": "(-{0})", "exp": "expf({0})", "tanh": "tanhf({0})",
    "rsqrt": "rsqrtf({0})", "erf": "erff({0})", "not": "(!{0})", "where": "({0} ? {1} : {2})",
    "copy": "{0}", "sigmoid": "(1.f / (1.f + expf(-{0})))",
}


class Emitter:
    """Emits statements for expressions; `mode` is "direct" (plain loads) or "elem" (loads
    from per-thread register arrays filled by the row kernel's prefetch loop)."""

    def __init__(self, params: dict[int, str], own: set[int], reduce_vars: dict[int, str], mode: str,
                 loads: dict | None = None, row_check=None, carried: dict | None = None,
                 opts: Options = Options()):
        self.params, self.own, self.reduce_vars, self.mode = params, own, reduce_vars, mode
        self.opts = opts
        # Without register_carry, elem-mode temporaries are plain locals of one phase's loop.
        self.carry = mode == "elem" and opts.register_carry
        self.lines: list[str] = []
        self.memo: dict[tuple, str] = {}
        self.loads = loads if loads is not None else {}
        self.row_check = row_check
        # elem mode: values computed in an earlier phase of the row kernel, kept in registers
        # (key -> "V<n>[e]"); shared by all phases of one kernel.
        self.carried = carried if carried is not None else {}
        self.n = 0

    def tmp(self, ctype: str, expr: str) -> str:
        if self.carry:
            v = f"V{len(self.carried)}"
            self.carried[("tmp", v)] = ctype
            self.lines.append(f"{v}[e] = {expr};")
            return f"{v}[e]"
        v = f"v{self.n}"
        self.n += 1
        self.lines.append(f"{ctype} {v} = {expr};")
        return v

    def load(self, node: Node, idx: Idx) -> str:
        expr = _ld(node.dtype, f"{self.params[node.id]}[{idx.lin()}]")
        if self.mode == "elem":
            key = (node.id, idx.lin())
            if key not in self.loads:
                self.loads[key] = (f"L{len(self.loads)}", CTYPE[node.dtype], expr)
            return f"{self.loads[key][0]}[e]"
        return self.tmp(CTYPE[node.dtype], expr)

    def emit(self, n: Node, idx: Idx) -> str:
        key = (n.id, idx.key())
        if key in self.memo:
            return self.memo[key]
        if self.carry and key in self.carried:
            return self.carried[key]
        if n.op == "scalar":
            r = _literal(n.attrs["value"], n.dtype)
        elif n.id in self.params and n.id not in self.own:
            r = self.load(n, idx)
        elif n.op == "view":
            r = self.emit(n.inputs[0], view_index(n, idx, self.opts.view_index))
        elif n.op == "pointwise" and n.attrs["fn"] == "cat":
            r = self._cat(n, idx)
        elif n.op == "pointwise" and n.attrs["fn"] == "convert":
            x = self.emit(n.inputs[0], idx)
            expr = {torch.bfloat16: f"rbf({x})", torch.float32: f"(float)({x})", torch.int64: f"(long long)({x})",
                    torch.bool: f"({x} != 0)"}[n.dtype]
            r = self.tmp(CTYPE[n.dtype], expr)
        elif n.op == "pointwise":
            args = [self.emit(i, idx) for i in n.inputs]
            r = self.tmp(CTYPE[n.dtype], OPS[n.attrs["fn"]].format(*args))
        elif n.op == "gather":
            w, ids = n.inputs
            d = idx.dims()
            row = self.emit(ids, Idx(ids.shape, dims=d[:-1]))
            r = self.emit(w, Idx(w.shape, lin=f"({row}*{w.shape[1]} + {d[-1]})"))
        elif n.op == "reduce":
            if n.id not in self.reduce_vars:
                raise RuntimeError(f"reduction {n} used outside its row kernel")
            if self.row_check:
                self.row_check(idx.lin())
            r = self.reduce_vars[n.id]
        else:
            raise NotImplementedError(f"codegen for {n}")
        self.memo[key] = r
        if self.carry:
            self.carried[key] = r
        return r


def _cat_emit(self, n: Node, idx: Idx) -> str:
    """Concatenation: every input is loaded at a clamped (in-bounds) index, then selected."""
    d = n.attrs["dim"]
    dims = idx.dims()
    j = dims[d]
    vals, offs = [], n.attrs["offsets"]
    for k, inp in enumerate(n.inputs):
        o, size = offs[k], inp.shape[d]
        jk = f"(({j}) < {o} ? 0 : (({j}) - {o} > {size - 1} ? {size - 1} : ({j}) - {o}))"
        vals.append(self.emit(inp, Idx(inp.shape, dims=dims[:d] + [jk] + dims[d + 1:])))
    expr = vals[-1]
    for k in range(len(vals) - 2, -1, -1):
        expr = f"(({j}) < {offs[k + 1]} ? {vals[k]} : {expr})"
    return self.tmp(CTYPE[n.dtype], expr)


Emitter._cat = _cat_emit


def _signature(step: Step, materialized: set[int]) -> tuple[list[int], list[int]]:
    ins = sorted(step.reads(materialized))
    outs = [r.id for r in step.roots]
    return ins, outs


def _params(ins, outs, by_id) -> tuple[dict[int, str], list[str]]:
    names, decl = {}, []
    for k, nid in enumerate(ins):
        names[nid] = f"in{k}"
        decl.append(f"const {PTYPE[by_id[nid].dtype]}* __restrict__ in{k}")
    for k, nid in enumerate(outs):
        names[nid] = f"out{k}"
        decl.append(f"{PTYPE[by_id[nid].dtype]}* __restrict__ out{k}")
    return names, decl


def generate(step: Step, materialized: set[int], by_id: dict[int, Node], opts: Options = Options()) -> dict:
    """Source of one kernel, with a placeholder name, plus its launch configuration."""
    ins, outs = _signature(step, materialized)
    params, decl = _params(ins, outs, by_id)
    own = set(outs)
    if step.kind == "attention":
        return attention_kernel(step.roots[0], params, decl, ins, outs)
    if step.kind == "pointwise":
        numel = step.roots[0].numel
        em = Emitter(params, own, {}, "direct", opts=opts)
        stores = []
        for k, r in enumerate(step.roots):
            v = em.emit(r, Idx(r.shape, lin="i"))
            stores.append(f"out{k}[i] = {_st(r.dtype, v)};")
        it = index_type(by_id)
        body = "\n  ".join([f"const {it} i = ({it})blockIdx.x * blockDim.x + threadIdx.x;",
                            f"if (i >= {numel}) return;"] + em.lines + stores)
        src = f'extern "C" __global__ void __launch_bounds__({POINTWISE_BLOCK}) KERNEL({", ".join(decl)}) {{\n  {body}\n}}\n'
        return {"source": src, "grid": (math.ceil(numel / POINTWISE_BLOCK), 1, 1), "block": (POINTWISE_BLOCK, 1, 1),
                "inputs": ins, "outputs": outs}
    return _row_kernel(step, ins, outs, params, decl, own, index_type(by_id), opts)


def index_type(by_id: dict[int, Node]) -> str:
    """32-bit index arithmetic unless some tensor in the graph has 2**31 elements or more."""
    return "int" if max(n.numel for n in by_id.values()) < 2**31 else "long long"


def _row_kernel(step: Step, ins, outs, params, decl, own, it: str, opts: Options) -> dict:
    shape = step.row_shape
    n_cols = shape[-1]
    rows = math.prod(shape[:-1])
    if opts.row_block:
        # About 4 elements per thread: enough work between the block-wide reductions, enough
        # threads per block to keep loads in flight. 32..256 threads.
        block = min(256, max(32, 1 << max(0, math.ceil(n_cols / 4) - 1).bit_length()))
    else:
        block = min(1024, max(32, 1 << max(0, n_cols - 1).bit_length()))   # one thread per element
    e_max = math.ceil(n_cols / block)
    if e_max > MAX_E:
        raise NotImplementedError(f"row of {n_cols} elements exceeds {MAX_E * block}")
    lead = Idx(shape[:-1], lin="row").dims() if len(shape) > 1 else []
    elem_idx = lambda: Idx(shape, lin=f"(row*{n_cols} + j)", dims=lead + ["j"])  # noqa: E731
    red_shape = shape[:-1] + (1,)
    rng = random.Random(0)
    samples = [(r, j) for r in {0, 1, rows - 1, rng.randrange(rows)} for j in {0, n_cols - 1, rng.randrange(n_cols)}]

    def row_check(lin: str):
        py = re.sub(r"(?<![/])/(?![/])", "//", lin.replace("LL", ""))
        for r, j in samples:
            if eval(py, {"row": r, "j": j}) != r:          # noqa: S307 (our own integer expressions)
                raise RuntimeError(f"row kernel reads a reduction at {lin}, not at its own row")

    loads: dict = {}
    carried: dict = {}
    reduce_vars: dict[int, str] = {}
    phases = []
    for k, r in enumerate(step.reduces):
        em = Emitter(params, own, dict(reduce_vars), "elem", loads, row_check, carried, opts)
        v = em.emit(r.inputs[0], elem_idx())
        op, init, block_fn = ("+", "0.f", "block_sum") if r.attrs["fn"] == "sum" else ("max", "NEG_INF", "block_max")
        acc = f"acc{k} = {'fmaxf(acc%d, %s)' % (k, v) if op == 'max' else 'acc%d + %s' % (k, v)};"
        phases.append([f"float acc{k} = {init};",
                       "#pragma unroll",
                       f"for (int e = 0; e < {e_max}; ++e) {{",
                       f"  const int j = tid + e * {block};",
                       f"  if (j < {n_cols}) {{",
                       *("    " + l for l in em.lines),
                       "    " + acc,
                       "  }", "}",
                       f"const float red{k} = {block_fn}(acc{k}, sh);"])
        reduce_vars[r.id] = f"red{k}"

    store_lines, scalar_lines = [], []
    em = Emitter(params, own, dict(reduce_vars), "elem", loads, row_check, carried, opts)
    em_s = Emitter(params, own, dict(reduce_vars), "direct", None, row_check, opts=opts)
    for k, root in enumerate(step.roots):
        if root.shape == shape:
            v = em.emit(root, elem_idx())
            store_lines.append(f"out{k}[row*{n_cols} + j] = {_st(root.dtype, v)};")
        else:
            assert root.shape == red_shape
            v = em_s.emit(root, Idx(red_shape, lin="row", dims=lead + ["0"]))
            scalar_lines.append(f"out{k}[row] = {_st(root.dtype, v)};")

    prefetch = [f"{ct} {name}[{e_max}];" for name, ct, _ in loads.values()]
    prefetch += [f"{ct} {key[1]}[{e_max}];" for key, ct in carried.items() if key[0] == "tmp"]
    prefetch += ["#pragma unroll", f"for (int e = 0; e < {e_max}; ++e) {{",
                 f"  const int j = tid + e * {block};", f"  if (j < {n_cols}) {{"]
    prefetch += [f"    {name}[e] = {expr};" for name, ct, expr in loads.values()]
    prefetch += ["  }", "}"]
    stores = []
    if store_lines:
        stores = ["#pragma unroll", f"for (int e = 0; e < {e_max}; ++e) {{",
                  f"  const int j = tid + e * {block};", f"  if (j < {n_cols}) {{",
                  *("    " + l for l in em.lines + store_lines), "  }", "}"]
    if scalar_lines:
        stores += ["if (tid == 0) {", *("  " + l for l in em_s.lines + scalar_lines), "}"]
    body = [f"const {it} row = blockIdx.x;", "const int tid = threadIdx.x;", "__shared__ float sh[32];"]
    body += prefetch + [l for p in phases for l in p] + stores
    src = (f'extern "C" __global__ void __launch_bounds__({block}) KERNEL({", ".join(decl)}) {{\n  '
           + "\n  ".join(body) + "\n}\n")
    return {"source": src, "grid": (rows, 1, 1), "block": (block, 1, 1), "inputs": ins, "outputs": outs}


# ---------------------------------------------------------------------------
# Fused causal attention (Stage 6, flag `attention`)
# ---------------------------------------------------------------------------

ATTN_TILE = 64           # query rows and key rows per tile; the head dim must be 64 too
ATTN_LD = ATTN_TILE + 4  # padded shared-memory row: float4-aligned, no bank conflicts on P

ATTENTION_TEMPLATE = r"""
extern "C" __global__ void __launch_bounds__(256) KERNEL(PARAMS) {
  // One block per (64 query rows, batch*head). 256 threads as 16 x 16; thread (ty, tx) owns
  // a 4 x 4 tile of the scores S (query rows ty*4.., key rows tx*4..) and of the output O
  // (query rows ty*4.., head-dim columns tx*4..). Online softmax over key tiles, so the
  // scores never leave the SM. Shared memory, 64 x LD floats each:
  //   Qs[d][i]   Q tile, transposed
  //   Ks[d][j]   K tile, transposed; reused as Ps[i][j] for the probabilities
  //   Vs[j][d]   V tile
  extern __shared__ float4 smem4[];
  float* Qs = (float*)smem4;
  float* Ks = Qs + 64 * LD;
  float* Vs = Ks + 64 * LD;
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int qt = NQT - 1 - blockIdx.x;          // heaviest (most key tiles) first
  const int bh = blockIdx.y, b = bh / H, h = bh % H;
  const auto* q = QPTR + QOFF + b * QSB + h * QSH;
  const auto* k = KPTR + KOFF + b * KSB + (h / KG) * KSH;   // KG, VG: query heads per k/v head
  const auto* v = VPTR + VOFF + b * VSB + (h / VG) * VSH;
  const int q0 = qt * 64;

  // Q tile: thread loads float4s of rows i = tid & 63, transposes into Qs.
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int i = tid & 63, d4 = (tid >> 6) + 4 * r;
    const float4 x = ld4(q + (q0 + i) * QST + d4 * 4);
    Qs[(d4 * 4 + 0) * LD + i] = x.x; Qs[(d4 * 4 + 1) * LD + i] = x.y;
    Qs[(d4 * 4 + 2) * LD + i] = x.z; Qs[(d4 * 4 + 3) * LD + i] = x.w;
  }

  float o[4][4] = {}, m[4], l[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) { m[r] = 0.f; l[r] = 0.f; }   // m is set on the first tile

  const int n_kt = CAUSAL ? qt + 1 : NQT;
  for (int kt = 0; kt < n_kt; ++kt) {
    const int k0 = kt * 64;
    __syncthreads();                            // previous tile's Ps and Vs fully used
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int j = tid & 63, d4 = (tid >> 6) + 4 * r;
      const float4 x = ld4(k + (k0 + j) * KST + d4 * 4);
      Ks[(d4 * 4 + 0) * LD + j] = x.x; Ks[(d4 * 4 + 1) * LD + j] = x.y;
      Ks[(d4 * 4 + 2) * LD + j] = x.z; Ks[(d4 * 4 + 3) * LD + j] = x.w;
      const int jv = (tid >> 4) + 16 * r, c4 = tid & 15;
      *(float4*)(Vs + jv * LD + c4 * 4) = ld4(v + (k0 + jv) * VST + c4 * 4);
    }
    __syncthreads();

    float s[4][4] = {};
    #pragma unroll 16
    for (int d = 0; d < 64; ++d) {
      const float4 a = *(const float4*)(Qs + d * LD + ty * 4);
      const float4 c = *(const float4*)(Ks + d * LD + tx * 4);
      const float av[4] = {a.x, a.y, a.z, a.w}, cv[4] = {c.x, c.y, c.z, c.w};
      #pragma unroll
      for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc) s[r][cc] = fmaf(av[r], cv[cc], s[r][cc]);
    }

    // Every float op is an explicit fmaf or __f*_rn: ptxas may not contract or reorder them, so the
    // PTX fixes the rounding and a bit-exact equivalence check of the PTX covers the SASS.
    // No -inf anywhere, so the equivalence checker (Volta) can reason about the kernel: masked keys
    // are left out of the max and get p = 0, and the first tile starts the running max and sum
    // instead of rescaling from -inf. Bit-identical to masking with -inf.
    const bool diag = CAUSAL && kt == qt;       // only the diagonal tile has masked keys
    float p[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int i = q0 + ty * 4 + r;
      bool has = !diag || k0 + tx * 4 <= i;      // this lane holds at least one unmasked key
      #pragma unroll
      for (int cc = 0; cc < 4; ++cc) s[r][cc] = __fmul_rn(s[r][cc], SCALE);
      float mx = s[r][0];
      #pragma unroll
      for (int cc = 1; cc < 4; ++cc)
        if (!diag || k0 + tx * 4 + cc <= i) mx = fmaxf(mx, s[r][cc]);
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {    // lane tx = 0 always has key k0 <= i
        const float o_mx = __shfl_xor_sync(0xffffffff, mx, off);
        const bool o_has = __shfl_xor_sync(0xffffffff, (int)has, off);
        mx = has ? (o_has ? fmaxf(mx, o_mx) : mx) : o_mx;
        has = has || o_has;
      }
      const float m_new = kt == 0 ? mx : fmaxf(m[r], mx);
      const float corr = kt == 0 ? 0.f : expf(__fsub_rn(m[r], m_new));
      float sum = 0.f;
      #pragma unroll
      for (int cc = 0; cc < 4; ++cc) {
        p[r][cc] = !diag || k0 + tx * 4 + cc <= i ? expf(__fsub_rn(s[r][cc], m_new)) : 0.f;
        sum = __fadd_rn(sum, p[r][cc]);
      }
      l[r] = fmaf(l[r], corr, sum);              // this thread's partial row sum
      m[r] = m_new;
      #pragma unroll
      for (int cc = 0; cc < 4; ++cc) o[r][cc] = __fmul_rn(o[r][cc], corr);
    }

    __syncthreads();                            // everyone done reading Ks
    float* Ps = Ks;
    #pragma unroll
    for (int r = 0; r < 4; ++r)
      *(float4*)(Ps + (ty * 4 + r) * LD + tx * 4) = make_float4(p[r][0], p[r][1], p[r][2], p[r][3]);
    __syncthreads();

    #pragma unroll 4
    for (int j = 0; j < 64; j += 4) {
      float4 pa[4];
      #pragma unroll
      for (int r = 0; r < 4; ++r) pa[r] = *(const float4*)(Ps + (ty * 4 + r) * LD + j);
      #pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float4 vv = *(const float4*)(Vs + (j + jj) * LD + tx * 4);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const float pr = jj == 0 ? pa[r].x : jj == 1 ? pa[r].y : jj == 2 ? pa[r].z : pa[r].w;
          o[r][0] = fmaf(pr, vv.x, o[r][0]); o[r][1] = fmaf(pr, vv.y, o[r][1]);
          o[r][2] = fmaf(pr, vv.z, o[r][2]); o[r][3] = fmaf(pr, vv.w, o[r][3]);
        }
      }
    }
  }

  auto* out = OUTPTR + b * OSB + h * OSH;
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    float lt = l[r];
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) lt = __fadd_rn(lt, __shfl_xor_sync(0xffffffff, lt, off));
    const float inv = 1.f / lt;
    st4(out + (q0 + ty * 4 + r) * OST + tx * 4,
        make_float4(__fmul_rn(o[r][0], inv), __fmul_rn(o[r][1], inv), __fmul_rn(o[r][2], inv),
                    __fmul_rn(o[r][3], inv)));
  }
}
"""


def attention_kernel(n: Node, params, decl, ins, outs) -> dict:
    a = n.attrs
    B, H, T = a["B"], a["H"], a["T"]
    subs = {"PARAMS": ", ".join(decl), "LD": ATTN_LD, "NQT": T // ATTN_TILE, "H": H,
            "SCALE": _literal(a["scale"], torch.float32), "CAUSAL": "true" if a["causal"] else "false",
            "OUTPTR": params[n.id], "OSB": a["out_strides"][0], "OSH": a["out_strides"][1],
            "OST": a["out_strides"][2]}
    for name, inp in zip("QKV", n.inputs):
        sb, sh, st, _sd = a[f"{name.lower()}_strides"]
        subs.update({f"{name}PTR": params[inp.id], f"{name}OFF": a[f"{name.lower()}_offset"],
                     f"{name}SB": sb, f"{name}SH": sh, f"{name}ST": st, f"{name}G": a.get(f"{name.lower()}_group", 1)})
    src = ATTENTION_TEMPLATE
    for key in subs:
        src = re.sub(rf"\b{key}\b", str(subs[key]), src)
    m = re.search(r"//\s*shared-bytes:\s*(\d+)", src)          # a template may size its own smem
    shared = int(m.group(1)) if m else 3 * ATTN_TILE * ATTN_LD * 4
    block = int(re.search(r"__launch_bounds__\((\d+)\)", src).group(1))  # the template picks its block size
    return {"source": src, "grid": (T // ATTN_TILE, B * H, 1), "block": (block, 1, 1), "shared": shared,
            "inputs": ins, "outputs": outs}
