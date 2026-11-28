"""Stage 6: a mechanical cost model for the own compiler's optimization flags.

Given one *calibration* profile (ncu, per step, of one configuration) the model predicts the
GPU time of any other configuration of flags, without running it:

  1. Compile the target configuration's plan (capture, passes, fusion, code generation; no
     NVRTC, nothing runs).
  2. A step identical to a step of the calibration plan (same generated source and launch
     shape, or the same library call) keeps its measured time.
  3. A new or changed generated kernel costs  bytes / BW,  where
       bytes = distinct elements loaded per access + elements stored, times 4 B, and an
               access whose consecutive threads are more than one element apart counts one
               32 B sector per element (as XLA's coalescing analysis assumes);
       BW    = calibrated: model bytes / measured time over the calibration's coalesced
               generated kernels.
  4. The attention kernel costs  max(bytes / BW, FLOPs / R),  FLOPs counting only the causal
     tiles, R = the throughput of the calibration's measured attention kernel, else of its
     q·kᵀ and att·v bmms.
  5. A new library matmul costs the measured time of the same-shape call in the calibration
     (a bias or GELU epilogue is assumed free), else FLOPs / the median throughput of the
     calibration's calls of the same op. Turning TunableOp on, from a calibration without it,
     caps every matmul at FLOPs / the best throughput the calibration reached for that op.
  6. Plus a fixed cost per launch: the mean gap between kernels on the timeline.

The rule is the same for every flag and was fixed before the new flags (epilogue, attention)
were measured. It sees bytes, FLOPs and launches only: index arithmetic, registers, block
size and library algorithm choice are invisible to it, so it predicts no change for the
flags that only change those (view_index, register_carry, row_block), unless a kernel
changes and moves to the average bandwidth.
"""

from __future__ import annotations

import hashlib
import math
import statistics
from dataclasses import dataclass, field

from fusion_lab.compiler import codegen
from fusion_lab.compiler.fusion import BUFFER_OPS, Step, _base
from fusion_lab.compiler.ir import Node

SECTOR_ELEMS = 8          # 32 B sector / 4 B float


# ---------------------------------------------------------------------------
# Static description of a plan
# ---------------------------------------------------------------------------

@dataclass
class StepInfo:
    index: int
    name: str
    kind: str                      # pointwise | row | attention | mm | bmm
    signature: str
    bytes: float = 0.0             # model bytes (with the sector penalty)
    flops: float = 0.0
    coalesced: bool = True
    op_class: str = ""             # library: "mm" | "bmm"; attention: "attention"


def _library_signature(n: Node) -> str:
    ops = []
    for i in n.inputs:
        b = _base(i)
        ops.append((tuple(i.shape), i.attrs.get("strides") if i.op == "view" else None, b.op))
    return f"{n.op}|{n.shape}|{ops}|bias={bool(n.attrs.get('bias'))}|act={n.attrs.get('act')}"


def _mm_shape_key(n: Node) -> str:
    """Same matmul regardless of epilogue: op, output shape, inner dim."""
    k = n.inputs[0].shape[-1]
    return f"{n.op}|{n.shape}|k={k}"


def _flops(n: Node) -> float:
    if n.op in ("mm", "bmm"):
        return 2.0 * math.prod(n.shape) * n.inputs[0].shape[-1]
    if n.op == "attention":
        a = n.attrs
        tiles = a["T"] // codegen.ATTN_TILE
        frac = (tiles + 1) / (2 * tiles) if a["causal"] else 1.0
        return 4.0 * a["B"] * a["H"] * a["T"] * a["T"] * a["D"] * frac
    return 0.0


def _view_delta(v: Node, delta: int) -> int:
    """Step in v's input (flat logical index) for a step of `delta` in v's flat index."""
    if delta == 0:
        return 0
    cs, acc = [], 1
    for d in reversed(v.shape):
        cs.append(acc)
        acc *= d
    cs = cs[::-1]
    # The outermost dim whose contiguous stride divides delta and is not larger than it.
    for d, (c, size) in enumerate(zip(cs, v.shape)):
        if size > 1 and c <= delta and delta % c == 0:
            return abs(v.attrs["strides"][d] * (delta // c))
    return delta


def _accesses(step: Step, materialized: set[int]):
    """{(buffer id, path id): (buffer, distinct elements, thread step)} per distinct load of a
    generated step. The thread step is the address distance, in elements, between the loads
    of two consecutive threads; distinct elements are capped by every view on the path
    (broadcasts read their source once)."""
    own = {r.id for r in step.roots}
    out = {}
    seen = set()
    stack = []
    for r in list(step.roots) + list(step.reduces):
        for i in r.inputs:
            stack.append((i, 1, math.inf, ()))
    while stack:
        n, delta, elems, path = stack.pop()
        key = (n.id, delta, path)
        if key in seen:
            continue
        seen.add(key)
        if n.op == "scalar":
            continue
        if n.id not in own and (n.op in BUFFER_OPS or n.id in materialized):
            k = (n.id, path)
            out[k] = (n, min(elems, n.numel), delta)
            continue
        if n.op == "view":
            nz = math.prod(d for d, st in zip(n.shape, n.attrs["strides"]) if st != 0)
            stack.append((n.inputs[0], _view_delta(n, delta), min(elems, nz), path + (n.id,)))
        elif n.op == "gather":
            w, ids = n.inputs
            stack.append((w, 1 if delta else 0, elems, path))
            stack.append((ids, 0, elems, path + ("ids",)))
        elif n.op == "reduce":
            stack.append((n.inputs[0], 1, elems, path))
        else:
            stack.extend((i, delta, elems, path) for i in n.inputs)
    return out


def describe(steps: list[Step], materialized: set[int], by_id: dict[int, Node], opts) -> list[StepInfo]:
    infos = []
    for i, s in enumerate(steps):
        if s.kind in ("mm", "bmm"):
            n = s.roots[0]
            infos.append(StepInfo(i, s.name, s.kind, _library_signature(n), flops=_flops(n), op_class=n.op))
            continue
        k = codegen.generate(s, materialized, by_id, opts)
        sig = hashlib.sha1((k["source"] + str(k["grid"]) + str(k["block"])).encode()).hexdigest()[:16]
        info = StepInfo(i, s.name, s.kind, sig)
        if s.kind == "attention":
            n = s.roots[0]
            info.flops = _flops(n)
            info.op_class = "attention"
            a = n.attrs
            info.bytes = 4.0 * (4 * a["B"] * a["H"] * a["T"] * a["D"])     # q, k, v read once, out written
        else:
            total = 0.0
            for b, elems, d in _accesses(s, materialized).values():
                factor = 1 if d <= 1 else min(SECTOR_ELEMS, d)
                info.coalesced &= factor == 1
                total += elems * b.dtype.itemsize * factor
            total += sum(r.numel * r.dtype.itemsize for r in s.roots)
            info.bytes = total
        infos.append(info)
    return infos


def static_plan(module, example_inputs, opts, graph=None) -> list[StepInfo]:
    from fusion_lab import compiler
    g, steps, materialized, _ = compiler.plan(module, example_inputs, opts, graph=graph)
    return describe(steps, materialized, {n.id: n for n in g.nodes}, opts)


# ---------------------------------------------------------------------------
# Calibration and prediction
# ---------------------------------------------------------------------------

@dataclass
class Calibration:
    """Measured per-step GPU times (µs) of one configuration, and the constants derived."""
    steps: list[StepInfo]
    time_us: list[float]           # per step, sum of its kernels
    kernels: list[int]             # per step, number of kernels
    tunableop: bool
    launch_us: float
    bw: float = 0.0                # model bytes per µs
    by_sig: dict = field(default_factory=dict)
    mm_by_shape: dict = field(default_factory=dict)
    rate_median: dict = field(default_factory=dict)
    rate_best: dict = field(default_factory=dict)
    attn_rate: float = 0.0

    def __post_init__(self):
        for s, t in zip(self.steps, self.time_us):
            self.by_sig.setdefault(s.signature, t)
        gen = [(s, t) for s, t in zip(self.steps, self.time_us) if s.kind in ("pointwise", "row")]
        coal = [(s, t) for s, t in gen if s.coalesced] or gen
        self.bw = sum(s.bytes for s, _ in coal) / sum(t for _, t in coal)
        rates: dict[str, list[float]] = {}
        nodes_t = {}
        for s, t in zip(self.steps, self.time_us):
            if s.kind in ("mm", "bmm"):
                rates.setdefault(s.op_class, []).append(s.flops / t)
                key = s.signature.split("|bias")[0]
                nodes_t.setdefault(key, t)
        self.mm_by_shape = nodes_t
        self.rate_median = {k: statistics.median(v) for k, v in rates.items()}
        self.rate_best = {k: max(v) for k, v in rates.items()}
        att = [(s, t) for s, t in zip(self.steps, self.time_us) if s.kind == "attention"]
        if att:
            self.attn_rate = statistics.median(s.flops / t for s, t in att)
        else:
            self.attn_rate = self.rate_median.get("bmm") or self.rate_median["mm"]

    def step_cost(self, s: StepInfo, tunableop: bool) -> tuple[float, str]:
        """(µs, how) for one step of a target plan."""
        if s.kind in ("mm", "bmm"):
            key = s.signature.split("|bias")[0]
            if s.signature in self.by_sig:
                t, how = self.by_sig[s.signature], "measured"
            elif key in self.mm_by_shape:
                t, how = self.mm_by_shape[key], "same shape (epilogue free)"
            else:
                t, how = s.flops / self.rate_median.get(s.op_class, self.rate_median["mm"]), "median rate"
            if tunableop and not self.tunableop:
                t = min(t, s.flops / self.rate_best.get(s.op_class, self.rate_best["mm"]))
                how += ", capped at best rate"
            return t, how
        if s.signature in self.by_sig:
            return self.by_sig[s.signature], "measured"
        if s.kind == "attention":
            return max(s.bytes / self.bw, s.flops / self.attn_rate), "attention model"
        return s.bytes / self.bw, "bytes / BW"

    def predict(self, steps: list[StepInfo], tunableop: bool) -> dict:
        per = [self.step_cost(s, tunableop) for s in steps]
        busy = sum(t for t, _ in per)
        launches = len(steps)
        return {"busy_us": busy, "launch_us": launches * self.launch_us, "total_us": busy + launches * self.launch_us,
                "steps": [{"name": s.name, "kind": s.kind, "us": t, "how": how} for s, (t, how) in zip(steps, per)]}

    def constants(self) -> dict:
        return {"bw_GBps": self.bw * 1e6 / 1e9, "launch_us": self.launch_us,
                "rate_median_TFLOPs": {k: v * 1e6 / 1e12 for k, v in self.rate_median.items()},
                "rate_best_TFLOPs": {k: v * 1e6 / 1e12 for k, v in self.rate_best.items()},
                "attention_rate_TFLOPs": self.attn_rate * 1e6 / 1e12, "tunableop": self.tunableop}


def steps_from_ncu(rows: list[dict], n_steps: int) -> tuple[list[float], list[int]]:
    """Per-step time and kernel count from ncu rows of one call with a marker kernel before
    every step (Executable.marker)."""
    times, counts, cur = [], [], None
    for r in rows:
        if "spin_kernel" in r["kernel"]:
            times.append(0.0)
            counts.append(0)
            cur = len(times) - 1
        elif cur is not None:
            times[cur] += float(r["time_us"])
            counts[cur] += 1
    if len(times) != n_steps:
        raise ValueError(f"ncu: {len(times)} marked steps, plan has {n_steps}")
    return times, counts

