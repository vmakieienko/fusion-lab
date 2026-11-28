"""Cross-model summary docs/report/<machine>/summary.md: every model side by side, with charts.

Built by scripts/3_pipeline/report.py from results/<machine>/<model>/<impl>.json. Charts go to
docs/report/<machine>/img/summary_*.png. XLA is the JAX port for GPT-2 and the unchanged
PyTorch model through torchax for the other models (P.xla_impl).
"""

from __future__ import annotations

import sys

from fusion_lab import pipeline as P
from fusion_lab.pipeline import PROFILE_SHAPE, f, table

sys.path.insert(0, str(P.SCRIPTS / "6_guided_optimization"))
import guided_report  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GRAY, INK2 = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c", "#6b6b6b"

ARCH = {
    "gpt2": ("decoder, causal", "LayerNorm (pre)", "GELU-tanh", "12 / 12", "fused qkv, biases"),
    "smollm2": ("decoder, causal, rotary", "RMSNorm (pre)", "SwiGLU (SiLU)", "9 / 3 (grouped)", "separate q, k, v; no biases"),
    "bert": ("encoder, bidirectional", "LayerNorm (post)", "GELU-erf", "12 / 12", "separate q, k, v, biases; MLM head"),
}


def _row(S, impl, cfg, scope="model", shape=PROFILE_SHAPE):
    return P.bench_row(S[impl], cfg, scope, shape) if impl in S else None


def _ms(S, impl, cfg, scope="model", shape=PROFILE_SHAPE):
    r = _row(S, impl, cfg, scope, shape)
    return r["latency_ms_median"] if r else None


def _tot(S, impl, cfg, cat, key):
    n = S.get(impl, {}).get("ncu", {}).get(cfg)
    return n["totals"][cat][key] if n else None


def contenders(model):
    """(label, impl, config) of the comparison's main columns."""
    X = P.xla_impl(model)
    return [("eager", "eager", "default"), ("eager + TunableOp", "eager", "tunableop"),
            ("Inductor", "inductor", "default"), ("Inductor + TunableOp", "inductor", "tunableop"),
            ("XLA", X, "default"),
            ("own", "own", "default"), ("own + TunableOp", "own", "tunableop")]


def _plots(all_S, img_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    out = {}
    models = list(all_S)
    series = [("Inductor + TunableOp", "inductor", "tunableop", BLUE), ("XLA", None, "default", ORANGE),
              ("own + TunableOp", "own", "tunableop", AQUA)]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=130)
    w = 0.26
    for k, (name, impl, cfg, col) in enumerate(series):
        vals = []
        for m in models:
            S = all_S[m]
            base = _ms(S, "eager", "tunableop")
            v = _ms(S, impl or P.xla_impl(m), cfg)
            vals.append(base / v if base and v else 0)
        xs = [i + (k - 1) * w for i in range(len(models))]
        bars = ax.bar(xs, vals, width=w - 0.03, color=col, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}×", ha="center", fontsize=8, color=INK2)
    ax.axhline(1, color=GRAY, linewidth=0.8)
    ax.set_xticks(range(len(models)), [m for m in models])
    ax.set_ylabel("speedup over eager + TunableOp")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    p = img_dir / "summary_speedup.png"
    fig.savefig(p)
    plt.close(fig)
    out["speedup"] = p.name

    # Stage 6: Shapley share per toggle and model
    from fusion_lab import ablation as A
    have = [m for m in models if all_S[m].get("own", {}).get("ablation") and all_S[m]["own"].get("estimate")]
    if have:
        fig, ax = plt.subplots(figsize=(8, 3.8), dpi=130)
        cols = ["#6c5ce7", YELLOW, INK2]           # models; distinct from the compiler colors
        w = 0.8 / len(have)
        for k, m in enumerate(have):
            a = guided_report.analysis(all_S[m]["own"]["estimate"], all_S[m]["own"]["ablation"])
            total = a["empty"] - a["full"]
            ys = [a["sh_m"][t] / total * 100 for t in A.TOGGLES]
            ax.barh([i + (k - (len(have) - 1) / 2) * w for i in range(len(A.TOGGLES))], ys, height=w - 0.03,
                    color=cols[k % len(cols)], label=m)
        ax.set_yticks(range(len(A.TOGGLES)), A.TOGGLES)
        ax.invert_yaxis()
        ax.axvline(0, color=GRAY, linewidth=0.8)
        ax.set_xlabel("Shapley value, % of the total gain (all off → all on), measured")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        fig.tight_layout()
        p = img_dir / "summary_shapley.png"
        fig.savefig(p)
        plt.close(fig)
        out["shapley"] = p.name
    return out


def build(slug: str, all_S: dict) -> str:
    from fusion_lab import ablation as A
    from fusion_lab import models as R

    models = list(all_S)
    machine = next(iter(next(iter(all_S.values())).values()))["machine"]
    imgs = _plots(all_S, P.REPORTS / slug / "img")
    L = [f"# All models on {machine.get('gpu', slug)}", "",
         "> Generated by `scripts/3_pipeline/report.py` from `results/" + slug + "/<model>/*.json`. "
         "Don't edit by hand. Per-model details: " + ", ".join(f"[{m}]({m}.md)" for m in models) + ". "
         "Conclusions: [docs/conclusions.md](../../conclusions.md).", "",
         f"Full model at batch × sequence = {PROFILE_SHAPE.replace('x', ' × ')}, fp32, TF32 off. "
         "XLA is the hand-written JAX port for GPT-2 and the unchanged PyTorch model through torchax for "
         "the others (Stage 5 found the two within 2.5% on GPT-2).", ""]

    L += ["## Models", "",
          table(["model", "layers", "width", "query / kv heads", "attention", "norm", "MLP", "projections"],
                [[R.get(m).label, R.get(m).n_layer, R.get(m).d_model, ARCH[m][3], ARCH[m][0], ARCH[m][1], ARCH[m][2], ARCH[m][4]]
                 for m in models], "lrrlllll"), ""]

    # Headline
    L += ["## Full-model latency", "", f"![speedup]({'img/' + imgs['speedup']})", "",
          "Median ms per call (lower is better):", ""]
    labels = [c[0] for c in contenders("smollm2")]
    rows = []
    for m in models:
        S = all_S[m]
        rows.append([m, *[f(_ms(S, i, c)) for _, i, c in contenders(m)]])
    L += [table(["model", *labels], rows), ""]
    rows = []
    for m in models:
        S = all_S[m]
        X = P.xla_impl(m)
        best_other = min(v for v in (_ms(S, "inductor", "tunableop"), _ms(S, X, "default")) if v)
        own = _ms(S, "own", "tunableop")
        rows.append([m, *[f(_row(S, i, c)["kernels"] if _row(S, i, c) else None, "d")
                          for i, c in (("eager", "default"), ("inductor", "tunableop"), (X, "default"), ("own", "tunableop"))],
                     f(100 * (own - best_other) / best_other if own and best_other else None, "+.1f")])
    L += ["Kernels per call, and the own compiler against the better of Inductor + TunableOp and XLA:", "",
          table(["model", "eager", "Inductor", "XLA", "own", "own vs best other, %"], rows), ""]

    # Shapes
    L += ["## Across shapes (full model, median ms)", ""]
    for m in models:
        S = all_S[m]
        X = P.xla_impl(m)
        cols = [("Inductor + TunableOp", "inductor", "tunableop"), ("XLA", X, "default"), ("own + TunableOp", "own", "tunableop")]
        L += [f"**{m}**", "", table(["B×T", *[c[0] for c in cols]],
                                     [[s.replace("x", "×"), *[f(_ms(S, i, c, "model", s)) for _, i, c in cols]] for s in P.SHAPES]), ""]

    # Per block
    L += [f"## One block, per-kernel profile (ncu, {PROFILE_SHAPE.replace('x', ' × ')})", "",
          "Cold-cache per-kernel sums. Generated = every kernel that is not a cuBLAS/cuBLASLt matmul.", ""]
    rows = []
    for m in models:
        S = all_S[m]
        for name, impl, cfg in (("Inductor + TunableOp", "inductor", "tunableop"), ("XLA", P.xla_impl(m), "default"),
                                ("own + TunableOp", "own", "tunableop")):
            mm, gen = _tot(S, impl, cfg, "matmul_library", "time_ms"), _tot(S, impl, cfg, "generated", "time_ms")
            rows.append([m, name, f(_tot(S, impl, cfg, "generated", "count"), "d"), f(gen), f(_tot(S, impl, cfg, "generated", "dram_MB"), ".0f"),
                         f(mm), f(100 * mm / (mm + gen) if mm and gen else None, ".0f")])
    L += [table(["model", "compiler", "generated kernels", "generated ms", "generated DRAM MB", "matmul ms", "matmul share %"],
                rows, "llrrrrr"), ""]

    # Compile
    rows = []
    for m in models:
        S = all_S[m]
        rows.append([m, *[f(_row(S, i, c)["compile_s"] if _row(S, i, c) else None, ".1f")
                          for i, c in (("inductor", "default"), (P.xla_impl(m), "default"), ("own", "default"))]])
    L += ["## Cold compile, full model (s)", "", table(["model", "Inductor", "XLA", "own"], rows), ""]

    # Accuracy
    rows = []
    for m in models:
        for impl, s in all_S[m].items():
            for r in (s.get("accuracy") or {}).get("results", []):
                rows.append([m, r["variant"], f(r["max_abs_diff"], ".1e"), f(r["argmax_agree"], ".4f")])
    L += ["## Accuracy (max |logits − Hugging Face|, batch 4 × 128)", "",
          table(["model", "variant", "max abs diff", "argmax agree"], rows, "llrr"), ""]

    # Stage 6
    have = [m for m in models if all_S[m].get("own", {}).get("ablation") and all_S[m]["own"].get("estimate")]
    if have:
        an = {m: guided_report.analysis(all_S[m]["own"]["estimate"], all_S[m]["own"]["ablation"]) for m in have}
        L += ["## Guided optimization (Stage 6) per model", ""]
        if "shapley" in imgs:
            L += [f"![Shapley]({'img/' + imgs['shapley']})", ""]
        L += ["Shapley values, ms saved (measured / predicted by the cost model):", "",
              table(["toggle", *have], [[f"`{t}`", *[f"{an[m]['sh_m'][t]:.1f} / {an[m]['sh_p'][t]:.1f}" for m in have]]
                                        for t in A.TOGGLES]), ""]
        rows = []
        for m in have:
            a = an[m]
            c = a["curves"]
            hind, pred = c["greedy, measured gains (hindsight)"], c["greedy, predicted gains"]
            ra = sorted(a["rand_area"])
            rows.append([m, f(a["empty"]), f(a["full"]), " → ".join(a["orders"]["greedy, predicted gains"][:3]),
                         " → ".join(a["orders"]["greedy, measured gains (hindsight)"][:3]),
                         f(A.area(pred)), f(A.area(hind)), f(ra[len(ra) // 2]), f(a["spread"])])
        L += ["Orders: mean time over the curve of cumulative toggles (lower = gains earlier):", "",
              table(["model", "all off ms", "all on ms", "predicted greedy, first 3", "hindsight greedy, first 3",
                     "predicted greedy mean", "hindsight mean", "random median", "noise ms"], rows, "lrrllrrrr"), ""]
    return "\n".join(L)
