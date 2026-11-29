"""The README's headline chart: full-model speed against XLA, on both GPUs.

    uv run scripts/3_pipeline/readme_chart.py

Reads results/gtx-1660-ti/ (fp32, full profile) and results/h100-80gb-hbm3-bf16/ (bf16, short
profile), full model at 4 x 512, and writes docs/img/headline.png. Each implementation in its
best configuration: TunableOp matmuls for Inductor and own on the GTX 1660 Ti, the short
profile's configuration on the H100. XLA is the JAX port for GPT-2 and torchax for the others.
"""

from __future__ import annotations

import json
import sys

from fusion_lab import pipeline as P

sys.path.insert(0, str(P.SCRIPTS / "3_pipeline"))
import report_short  # noqa: E402

# Categorical slots 1-4 of the dataviz reference palette, in fixed order.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SERIES = [("inductor", "Inductor", BLUE), ("own", "own compiler", AQUA), ("own_tk", "own + ThunderKittens", YELLOW)]
MODELS = {"gpt2": "GPT-2", "smollm2": "SmolLM2", "bert": "BERT"}
PANELS = [("gtx-1660-ti", "GTX 1660 Ti, fp32", {"inductor": "tunableop", "own": "tunableop"}),
          ("h100-80gb-hbm3-bf16", "H100, bf16", None)]
OUT = P.ROOT / "docs" / "img" / "headline.png"


def load(slug: str) -> dict:
    out = {}
    for m in MODELS:
        d = P.model_dir(slug, m)
        out[m] = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")}
    return out


def ms(S: dict, impl: str, cfg: str | None) -> float | None:
    if impl not in S:
        return None
    if cfg is None:
        return report_short.ms(S, impl)
    r = P.bench_row(S[impl], cfg, "model", P.PROFILE_SHAPE)
    return r["latency_ms_median"] if r else None


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK2, "xtick.color": INK,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(10, 3.8), dpi=150, sharey=True)
    rows = []
    for ax, (slug, title, cfgs) in zip(axes, PANELS):
        S = load(slug)
        series = [s for s in SERIES if any(s[0] in S[m] for m in MODELS)]
        w = 0.78 / len(series)
        for k, (impl, label, color) in enumerate(series):
            xs, vals = [], []
            for i, m in enumerate(MODELS):
                x = ms(S[m], P.xla_impl(m), "default" if cfgs else None)
                v = ms(S[m], impl, (cfgs or {}).get(impl, "default") if cfgs else None)
                if x and v:
                    xs.append(i + (k - (len(series) - 1) / 2) * w)
                    vals.append(x / v)
                    rows.append((title, MODELS[m], label, x, v))
            bars = ax.bar(xs, vals, width=w - 0.04, color=color, label=label, edgecolor="white", linewidth=1)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5, color=INK2)
        ax.axhline(1, color=ORANGE, linewidth=2, linestyle=(0, (4, 2)), label="XLA (= 1)")
        ax.set_xticks(range(len(MODELS)), MODELS.values())
        ax.set_title(f"{title}, full model, 4 × 512", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("speedup over XLA (higher is faster)")
    handles = {h.get_label(): h for ax in axes for h in ax.get_legend_handles_labels()[0]}
    fig.legend(handles.values(), handles.keys(), frameon=False, fontsize=8.5, ncol=len(handles),
               loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT.relative_to(P.ROOT)}")
    for r in rows:
        print(f"  {r[0]:<18} {r[1]:<8} {r[2]:<22} XLA {r[3]:7.2f} ms  {r[4]:7.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
