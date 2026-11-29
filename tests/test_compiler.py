"""The own compiler on CPU: passes, pattern rewrites, fusion and code generation."""

import pytest
import torch

from fusion_lab import compiler
from fusion_lab.compiler import codegen, ir
from fusion_lab.compiler.options import Options

from conftest import MODELS, blocks

B, T = 2, 64          # attention fusion needs head_dim 64 and T a multiple of its 64-row tile


def _inputs(model, scope):
    torch.manual_seed(1)
    if scope == "block":
        return (torch.randn(B, T, 256),)
    return (torch.randint(0, 96, (B, T)),)


def _module(tiny, name, scope):
    m = tiny(name)
    return blocks(m)[0] if scope == "block" else m


@pytest.mark.parametrize("scope", ["block", "model"])
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("options", ["none", "all"])
def test_passes_preserve_semantics(tiny, name, scope, options):
    """The captured graph matches eager; every pass and rewrite is checked against it
    (check=True asserts inside run_passes), then fusion must cover the graph."""
    mod, x = _module(tiny, name, scope), _inputs(None, scope)
    with torch.no_grad():
        ref = mod(*x)
    torch.testing.assert_close(ir.interpret(compiler.capture(mod, x), list(x))[0], ref, atol=1e-4, rtol=1e-4)
    g, steps, materialized, stats = compiler.plan(mod, x, options, check=True)
    assert [s["pass"] for s in stats if "max_diff" in s], "no pass was checked"
    assert steps, "fusion produced no steps"


@pytest.mark.parametrize("name", MODELS)
def test_attention_is_fused(tiny, name):
    g, steps, _, _ = compiler.plan(_module(tiny, name, "block"), _inputs(None, "block"), "all")
    assert sum(s.kind == "attention" for s in steps) == 1
    assert not any(s.kind == "bmm" for s in steps), "q·kᵀ / att·v left as library calls"
    g0, steps0, _, _ = compiler.plan(_module(tiny, name, "block"), _inputs(None, "block"), "-attention")
    assert sum(s.kind == "bmm" for s in steps0) == 2


@pytest.mark.parametrize("name, act", [("gpt2", "gelu"), ("bert", None), ("smollm2", None)])
def test_matmul_epilogues(tiny, name, act):
    """Bias folds into every biased matmul; tanh-GELU (GPT-2) into the MLP up projection.
    BERT's erf-GELU is an epilogue only on the TK backend."""
    g, steps, _, _ = compiler.plan(_module(tiny, name, "block"), _inputs(None, "block"), "all")
    mms = [s.roots[0] for s in steps if s.kind == "mm"]
    acts = {n.attrs.get("act") for n in mms} - {None}
    assert acts == ({act} if act else set())
    if name != "smollm2":                      # Llama projections have no bias
        assert all(len(n.inputs) == 3 for n in mms), "a bias left outside its matmul"


@pytest.mark.parametrize("name", MODELS)
def test_fusion_reduces_kernels(tiny, name):
    mod, x = _module(tiny, name, "block"), _inputs(None, "block")
    kernels = lambda o: sum(s.kind not in ("mm", "bmm") for s in compiler.plan(mod, x, o)[1])
    lowered = compiler.capture(mod, x).counts()
    assert kernels("all") < kernels("none") < sum(v for k, v in lowered.items() if k == "pointwise")


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("options", ["none", "all"])
def test_codegen_emits_cuda_c(tiny, name, options):
    """Every generated step yields a CUDA kernel source with a launch configuration."""
    g, steps, materialized, _ = compiler.plan(_module(tiny, name, "model"), _inputs(None, "model"), options)
    by_id = {n.id: n for n in g.nodes}
    n = 0
    for s in steps:
        if s.kind in ("mm", "bmm"):
            continue
        k = codegen.generate(s, materialized, by_id, Options.parse(options))
        assert 'extern "C" __global__' in k["source"] and "KERNEL" in k["source"]
        assert k["grid"][0] > 0 and k["block"][0] > 0
        n += 1
    assert n > 0


def test_options_parse():
    assert Options.parse("all") == Options()
    o = Options.parse("none,+attention")
    assert o.enabled() == ["attention"] and Options.parse(o.spec()) == o
    with pytest.raises(ValueError):
        Options.parse("+nonsense")


@pytest.mark.parametrize("name", MODELS)
def test_thunderkittens_step_selection(tiny, name):
    """Which steps the TK backends take (bf16, T a multiple of TK's 128-row tile). Selection
    is static, so it runs without the library or a Hopper GPU."""
    import copy

    from fusion_lab.compiler.runtime import tk_select
    mod = copy.deepcopy(blocks(tiny(name))[0]).to(torch.bfloat16)
    x = (torch.randn(1, 128, 256, dtype=torch.bfloat16),)
    _, steps, _, _ = compiler.plan(mod, x, "all", backend="tk")
    full = tk_select(steps, "tk")
    attn = tk_select(steps, "tk_attn")
    assert [steps[i].kind for i in attn] == ["attention"]
    assert set(attn) < set(full) and all(steps[i].kind == "mm" for i in set(full) - set(attn))
    assert tk_select(steps, "cuda") == {}
    with pytest.raises(ValueError):
        tk_select(steps, "tk_gemm")
