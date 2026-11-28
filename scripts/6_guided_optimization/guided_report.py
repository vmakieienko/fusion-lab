"""Stage 6 section of the comparison report: predicted vs measured gains, orders, Shapley values.

Used by scripts/3_pipeline/report.py (section()) with the `estimate` and `ablation` entries of
results/<machine>/<model>/own.json; writes the plots to docs/report/<machine>/img/<model>_*.png.
"""

from __future__ import annotations

import statistics
from pathlib import Path

from fusion_lab import ablation as A
from fusion_lab.pipeline import f, table

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#1f1f1f", "#6b6b6b"


def tables(est: dict, abl: dict) -> tuple[dict, dict, dict]:
    meas = {A.unkey(k): v["ms"] for k, v in abl["configs"].items()}
    pred = {n: {A.unkey(k): v for k, v in p.items()} for n, p in est["predicted_ms"].items()}
    return meas, pred["none"], pred["all"]


def analysis(est: dict, abl: dict) -> dict:
    meas, p_none, p_all = tables(est, abl)
    T = A.TOGGLES
    full = frozenset(T)
    g_m, g_pn, g_pa = A.gains(meas), A.gains(p_none), A.gains(p_all)
    sh_m, sh_p = A.shapley(meas), A.shapley(p_none)
    orders = {
        "greedy, measured gains (hindsight)": A.greedy(meas),
        "greedy, predicted gains": A.greedy(p_none),
        "alphabetical": sorted(T),
    }
    curves = {k: A.curve(meas, o) for k, o in orders.items()}
    rand = [A.curve(meas, o) for o in A.random_orders()]
    band = []
    for i in range(len(T) + 1):
        col = sorted(c[i] for c in rand)
        band.append((col[int(0.05 * (len(col) - 1))], statistics.median(col), col[int(0.95 * (len(col) - 1))]))
    rand_area = sorted(A.area(c) for c in rand)
    inter_m, inter_p = A.interactions(meas), A.interactions(p_none)
    spread = statistics.median(v["spread_ms"] for v in abl["configs"].values())
    return dict(meas=meas, p_none=p_none, p_all=p_all, g_m=g_m, g_pn=g_pn, g_pa=g_pa, sh_m=sh_m, sh_p=sh_p,
                orders=orders, curves=curves, band=band, rand_area=rand_area, inter_m=inter_m, inter_p=inter_p,
                spread=spread, empty=meas[frozenset()], full=meas[full])


def plots(a: dict, img_dir: Path, slug: str) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    out = {}

    # Cumulative curves
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    x = list(range(len(A.TOGGLES) + 1))
    lo = [b[0] for b in a["band"]]
    hi = [b[2] for b in a["band"]]
    ax.fill_between(x, lo, hi, color=GRAY, alpha=0.25, linewidth=0, label="random orders, 5–95%")
    styles = [(BLUE, "-"), (ORANGE, "-"), (AQUA, "--")]
    for (name, c), (col, ls) in zip(a["curves"].items(), styles):
        ax.plot(x, c, color=col, linestyle=ls, linewidth=2, marker="o", markersize=4, label=name)
    ax.set_xticks(x)
    ax.set_xlabel("toggles enabled")
    ax.set_ylabel("full model, ms (measured)")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    p = img_dir / f"{slug}_stage6_orders.png"
    fig.savefig(p)
    plt.close(fig)
    out["orders"] = p.name

    # Shapley: predicted vs measured
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
    T = sorted(A.TOGGLES, key=lambda t: -a["sh_m"][t])
    y = range(len(T))
    ax.barh([i - 0.2 for i in y], [a["sh_m"][t] for t in T], height=0.38, color=BLUE, label="measured")
    ax.barh([i + 0.2 for i in y], [a["sh_p"][t] for t in T], height=0.38, color=ORANGE, label="predicted")
    ax.set_yticks(list(y), T)
    ax.invert_yaxis()
    ax.axvline(0, color=GRAY, linewidth=0.8)
    ax.set_xlabel("Shapley value: ms saved, averaged over all orders")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    p = img_dir / f"{slug}_stage6_shapley.png"
    fig.savefig(p)
    plt.close(fig)
    out["shapley"] = p.name
    return out


def section(own: dict, slug: str, img_dir: Path) -> list[str]:
    est, abl = own.get("estimate"), own.get("ablation")
    if not est or not abl:
        return ["Not collected yet: trials `steps_none`, `steps_all`, `estimate`, `ablation` of `own`.", ""]
    a = analysis(est, abl)
    imgs = plots(a, img_dir, slug)
    T = A.TOGGLES
    L = [f"Own compiler, full model {abl['shape'].replace('x', ' × ')}. {len(abl['configs'])} configurations "
         f"(all 2^{len(T)} combinations of the toggles below, plus each `codegen` flag alone), "
         f"{abl['rounds']} rounds of the median of {abl['iters']} calls; median spread between rounds "
         f"{a['spread']:.2f} ms. Predictions: the cost model in `fusion_lab/estimate.py`, calibrated on one ncu "
         f"profile each of all toggles off and all on, fixed and committed before the ablation ran. "
         "See [the write-up](../../6_guided_optimization/findings.md).", ""]
    L += [f"All off: measured **{a['empty']:.1f} ms**, predicted {a['p_none'][frozenset()]:.1f}. "
          f"All on: measured **{a['full']:.1f} ms**, predicted {a['p_all'][frozenset(T)]:.1f} "
          f"(from the all-off calibration: {a['p_none'][frozenset(T)]:.1f}).", ""]

    rows = []
    for t in T:
        gm, gp, ga = a["g_m"][t], a["g_pn"][t], a["g_pa"][t]
        rows.append([f"`{t}`", f(gm["add"]), f(gp["add"]), f(gm["remove"]), f(ga["remove"]),
                     f(a["sh_m"][t]), f(a["sh_p"][t])])
    L += ["Gain in ms (positive = faster). *Add*: enabled alone, from all off (predicted from the all-off "
          "calibration). *Remove*: disabled alone, from all on (predicted from the all-on calibration). "
          "*Shapley*: averaged over every order of enabling the seven toggles (predicted: all-off calibration).", "",
          table(["toggle", "add, measured", "add, predicted", "remove, measured", "remove, predicted",
                 "Shapley, measured", "Shapley, predicted"], rows), ""]
    # codegen members
    meas, pn, pa = a["meas"], a["p_none"], a["p_all"]
    full_cg = frozenset(set(T) - {"codegen"})
    rs = []
    for m in A.SINGLES:
        add_m = meas[frozenset()] - meas[frozenset({m})]
        add_p = pn[frozenset()] - pn[frozenset({m})]
        rem_m = meas[full_cg | (set(A.SINGLES) - {m})] - meas[frozenset(T)]
        rem_p = pa[full_cg | (set(A.SINGLES) - {m})] - pa[frozenset(T)]
        rs.append([f"`{m}`", f(add_m), f(add_p), f(rem_m), f(rem_p)])
    L += ["The three flags grouped as `codegen`, one at a time:", "",
          table(["flag", "add, measured", "add, predicted", "remove, measured", "remove, predicted"], rs), ""]

    L += [f"![cumulative time along orders]({'img/' + imgs['orders']})", ""]
    rows = []
    for name, order in a["orders"].items():
        c = a["curves"][name]
        rows.append([name, " → ".join(order), f(A.area(c)), f(c[2]), f(c[3])])
    ra = a["rand_area"]
    rows.append(["random orders (median, 5–95%)", "", f"{statistics.median(ra):.2f} ({ra[int(.05 * len(ra))]:.2f}–"
                 f"{ra[int(.95 * len(ra))]:.2f})", f(a["band"][2][1]), f(a["band"][3][1])])
    L += ["Mean time over the 8 points of each curve (lower: the gain arrives earlier), and the time after the "
          "first two and three toggles:", "",
          table(["order", "toggles", "mean ms", "after 2", "after 3"], rows, "llrrr"), ""]

    L += [f"![Shapley values]({'img/' + imgs['shapley']})", ""]
    top = sorted(a["inter_m"].items(), key=lambda kv: -abs(kv[1]))[:8]
    L += ["Largest pairwise interactions, gain(A+B) − gain(A) − gain(B) from all off, ms "
          "(negative: the two overlap; positive: they help each other):", "",
          table(["pair", "measured", "predicted"],
                [[f"`{x}` + `{y}`", f(v), f(a["inter_p"][(x, y)])] for (x, y), v in top]), ""]
    c = est["constants"]
    L += ["Calibration constants:", "",
          table(["calibration", "BW GB/s", "launch µs", "mm TFLOP/s median / best", "attention TFLOP/s"],
                [[n, f(v["bw_GBps"], ".0f"), f(v["launch_us"]),
                  f"{f(v['rate_median_TFLOPs'].get('mm'))} / {f(v['rate_best_TFLOPs'].get('mm'))}",
                  f(v["attention_rate_TFLOPs"])] for n, v in c.items()]), ""]
    return L
