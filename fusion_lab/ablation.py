"""Stage 6: the ablation design and its analysis (no torch here; used by the scripts and the report).

Toggles: the seven switches measured in every combination. `codegen` groups three compiler
flags that only change the code inside kernels (view_index, register_carry, row_block);
they are also measured one at a time (added to nothing, removed from everything).

Analysis of a table {frozenset(toggles on): time}:
  gains        single additions (to the empty set) and removals (from the full set)
  shapley      each toggle's gain averaged over all orders of enabling them
  interactions gain(A+B) - gain(A) - gain(B), from the empty set
  curves       cumulative speedup along an order of enabling toggles
"""

from __future__ import annotations

import itertools
import math
import random

TOGGLES = ["tunableop", "horizontal", "row_absorb", "transposed_copy", "codegen", "epilogue", "attention"]
GROUPS = {"codegen": ["view_index", "register_carry", "row_block"]}
SINGLES = GROUPS["codegen"]          # measured alone too


def options_spec(on) -> tuple[str, bool]:
    """(compiler options spec, tunableop) for a set of toggles or single compiler flags."""
    flags = []
    for t in sorted(set(on) - {"tunableop"}):
        flags += GROUPS.get(t, [t])
    return "none" + "".join(f",+{f}" for f in sorted(flags)), "tunableop" in on


def key(on) -> str:
    return "+".join(t for t in TOGGLES + SINGLES if t in set(on)) or "none"


def unkey(k: str) -> frozenset:
    return frozenset() if k == "none" else frozenset(k.split("+"))


def factorial() -> list[frozenset]:
    return [frozenset(t for t, b in zip(TOGGLES, bits) if b)
            for bits in itertools.product([False, True], repeat=len(TOGGLES))]


def single_configs() -> list[frozenset]:
    """Each codegen member alone, and everything with one codegen member removed."""
    full = set(TOGGLES) - {"codegen"}
    out = [frozenset({f}) for f in SINGLES]
    out += [frozenset(full | (set(SINGLES) - {f})) for f in SINGLES]
    return out


def all_configs() -> list[frozenset]:
    return factorial() + single_configs()


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def gains(t: dict, toggles=TOGGLES) -> dict:
    empty, full = t[frozenset()], t[frozenset(toggles)]
    return {x: {"add": empty - t[frozenset({x})], "remove": t[frozenset(toggles) - {x}] - full}
            for x in toggles}


def shapley(t: dict, toggles=TOGGLES) -> dict:
    n = len(toggles)
    out = {}
    for x in toggles:
        rest = [y for y in toggles if y != x]
        v = 0.0
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for s in itertools.combinations(rest, k):
                s = frozenset(s)
                v += w * (t[s] - t[s | {x}])
        out[x] = v
    return out


def interactions(t: dict, toggles=TOGGLES) -> dict:
    e = t[frozenset()]
    g = {x: e - t[frozenset({x})] for x in toggles}
    return {(a, b): (e - t[frozenset({a, b})]) - g[a] - g[b] for a, b in itertools.combinations(toggles, 2)}


def curve(t: dict, order: list[str]) -> list[float]:
    """Times after enabling the toggles of `order` one by one (starting with none)."""
    s, out = frozenset(), [t[frozenset()]]
    for x in order:
        s = s | {x}
        out.append(t[s])
    return out


def greedy(score: dict, toggles=TOGGLES) -> list[str]:
    """Order that always enables the toggle with the largest gain in `score` (a table of
    times; predicted or measured) given the toggles already on."""
    s, order = frozenset(), []
    left = list(toggles)
    while left:
        best = max(left, key=lambda x: score[s] - score[s | {x}])
        order.append(best)
        left.remove(best)
        s = s | {best}
    return order


def area(c: list[float]) -> float:
    """Mean time over the steps of a curve: lower means the gain came earlier."""
    return sum(c) / len(c)


def random_orders(n: int = 2000, seed: int = 0, toggles=TOGGLES) -> list[list[str]]:
    perms = list(itertools.permutations(toggles))
    if len(perms) <= n:
        return [list(p) for p in perms]
    return [list(p) for p in random.Random(seed).sample(perms, n)]
