"""Stage 6 ablation analysis on a synthetic timing table with known structure."""

import itertools

import pytest

from fusion_lab import ablation

TOGGLES = ["a", "b", "c"]
GAIN = {"a": 5.0, "b": 3.0, "c": 1.0}
BOTH_AB = 2.0          # extra gain when a and b are both on


def _table():
    t = {}
    for k in range(4):
        for s in itertools.combinations(TOGGLES, k):
            s = frozenset(s)
            t[s] = 100.0 - sum(GAIN[x] for x in s) - (BOTH_AB if {"a", "b"} <= s else 0.0)
    return t


def test_shapley_is_efficient_and_splits_interactions():
    sh = ablation.shapley(_table(), TOGGLES)
    assert sum(sh.values()) == pytest.approx(sum(GAIN.values()) + BOTH_AB)
    assert sh["a"] == pytest.approx(GAIN["a"] + BOTH_AB / 2)
    assert sh["c"] == pytest.approx(GAIN["c"])


def test_interactions_and_greedy_order():
    t = _table()
    inter = ablation.interactions(t, TOGGLES)
    assert inter[("a", "b")] == pytest.approx(BOTH_AB) and inter[("a", "c")] == pytest.approx(0)
    assert ablation.greedy(t, TOGGLES) == ["a", "b", "c"]
    assert ablation.curve(t, ["a", "b", "c"])[-1] == t[frozenset(TOGGLES)]


def test_config_space():
    assert len(ablation.factorial()) == 2 ** len(ablation.TOGGLES)
    spec, tunable = ablation.options_spec({"tunableop", "codegen"})
    assert tunable and spec == "none,+register_carry,+row_block,+view_index"
