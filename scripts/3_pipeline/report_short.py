"""Report of a short-profile run (e.g. the rented H100): every implementation side by side.

Built by scripts/3_pipeline/report.py when results/<machine>/machine.json says profile "short"
(collect.py --profile short): per implementation only its best configuration, so the per-model
reports of the full profile don't apply. Writes docs/report/<machine>/summary.md and
docs/report/<machine>/img/short_speedup.png. Every number comes from results/<machine>/.
"""

from __future__ import annotations

import statistics

from fusion_lab import pipeline as P
from fusion_lab.pipeline import PROFILE_SHAPE, SHORT_SHAPES, f, table

GRAY, BLUE, ORANGE, ORANGE2, AQUA, PURPLE, INK2 = "#9c9c9c", "#257de0", "#f47230", "#f9a77a", "#00b894", "#6c5ce7", "#6b6b6b"
BLUE2, PURPLE2 = "#0f4a96", "#9887ef"
# A column is (implementation, configuration): an implementation can have several short-profile
# configurations (Config.short), e.g. Inductor with and without CUDA Graphs.
COLOR = {"eager": GRAY, "inductor": BLUE, "inductor:cudagraphs": BLUE2, "xla": ORANGE, "torchax": ORANGE2,
         "own": AQUA, "own_tk": PURPLE, "own_tk:tk_attention": PURPLE2}
NAME = {"eager": "eager", "inductor": "Inductor", "inductor:cudagraphs": "Inductor + CUDA Graphs",
        "xla": "XLA (JAX port)", "torchax": "XLA (torchax)", "own": "own (CUDA C)", "own_tk": "own + TK",
        "own_tk:tk_attention": "own + TK attention"}
OTHERS = ("inductor", "xla", "torchax")          # implementations that aren't the own compiler


def best(S: dict, impl: str):
    """The first (main) short-profile configuration of an implementation."""
    return next((c for c in P.CONFIGS[impl] if c.short), None)


def key(col) -> str:
    impl, c = col
    return impl if c is best(None, impl) else f"{impl}:{c.name}"


def row(S, col, scope="model", shape=PROFILE_SHAPE):
    if isinstance(col, str):
        col = (col, best(S, col))
    impl, c = col
    return P.bench_row(S[impl], c.name, scope, shape) if impl in S and c else None


def ms(S, col, scope="model", shape=PROFILE_SHAPE):
    r = row(S, col, scope, shape)
    return r["latency_ms_median"] if r else None


def order(all_S) -> list[str]:
    return [i for i in P.IMPLS if any(i in S for S in all_S.values())]


def columns(all_S) -> list[tuple]:
    """(impl, config) of every short-profile configuration measured on some model."""
    return [(i, c) for i in order(all_S) for c in P.CONFIGS[i]
            if c.short and any(row(S, (i, c), shape=sh) for S in all_S.values() for sh in SHORT_SHAPES)]


def chart(all_S, img_dir) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    cols = [c for c in columns(all_S) if c[0] != "eager"]
    models = list(all_S)
    fig, axes = plt.subplots(1, len(SHORT_SHAPES), figsize=(10 + max(0, len(cols) - 5), 3.9), dpi=130, sharey=True)
    w = 0.8 / len(cols)
    for ax, shape in zip(axes, SHORT_SHAPES):
        for k, col in enumerate(cols):
            vals = []
            for m in models:
                base, v = ms(all_S[m], "eager", shape=shape), ms(all_S[m], col, shape=shape)
                vals.append(base / v if base and v else 0)
            xs = [i + (k - (len(cols) - 1) / 2) * w for i in range(len(models))]
            bars = ax.bar(xs, vals, width=w - 0.02, color=COLOR[key(col)], label=NAME[key(col)])
            for b, v in zip(bars, vals):
                if v:
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color=INK2)
        ax.axhline(1, color=GRAY, linewidth=0.8)
        ax.set_xticks(range(len(models)), models)
        ax.set_title(f"full model, {shape.replace('x', ' × ')}", fontsize=10, color=INK2)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axes[0].set_ylabel("speedup over eager + TunableOp")
    axes[0].legend(frameon=False, fontsize=8, ncol=min(len(cols), 4), loc="upper left", bbox_to_anchor=(0, 1.3))
    fig.tight_layout()
    img_dir.mkdir(parents=True, exist_ok=True)
    p = img_dir / "short_speedup.png"
    fig.savefig(p)
    plt.close(fig)
    return p.name


def tensor_pct(n: dict) -> float | None:
    """Time-weighted tensor-core utilization of a block's matmul kernels (ncu, Hopper)."""
    ks = [k for k in n["kernels"] if k["category"] == "matmul" and k.get("tensor_pct") is not None]
    t = sum(k["time_us"] for k in ks)
    return sum(k["tensor_pct"] * k["time_us"] for k in ks) / t if t else None


def build(slug: str, all_S: dict) -> str:
    any_S = next(iter(all_S.values()))
    mach = next(iter(any_S.values()))["machine"]
    impls = order(all_S)
    cols = columns(all_S)
    commits = sorted({t.get("git", {}).get("commit", "?") for S in all_S.values() for s in S.values()
                      for t in s["trials"].values()})
    L = [f"# {mach.get('gpu', slug)}: all implementations, {mach.get('dtype', 'fp32')}", "",
         f"Short profile (`collect.py --profile short`): each implementation in its best configurations, "
         f"full model and one block at {' and '.join(s.replace('x', ' × ') for s in SHORT_SHAPES)}, one ncu block "
         f"profile and the model timeline at {PROFILE_SHAPE.replace('x', ' × ')}. Generated by "
         f"`scripts/3_pipeline/report.py` from `results/{slug}/`.", "",
         f"Machine: {mach.get('gpu')}, driver {mach.get('driver')}, {mach.get('gpu_memory')}; {mach.get('os')}; "
         + ", ".join(f"{k} {v}" for k, v in mach.get("packages", {}).items()) + f". Code: {', '.join(commits)}.", ""]

    L += ["## Configurations", "",
          table(["implementation", "configuration"],
                [[NAME[key(c)], c[1].what] for c in cols], "ll"), ""]

    # Accuracy
    rs = []
    for m, S in all_S.items():
        for i in impls:
            a = S.get(i, {}).get("accuracy")
            if not a:
                continue
            for r in a["results"]:
                bound = (a.get("bf16_factor") or 0) * (a.get("eager_bf16_err") or 0) if a.get("dtype") == "bf16" else a["tol"]
                rs.append([m, r["variant"], f(r["max_abs_diff"], ".3f"), f(bound, ".3f"), f(r["argmax_agree"], ".4f"),
                           "ok" if r["ok"] else "**FAIL**"])
    dt = mach.get("dtype", "fp32")
    L += ["## Accuracy", "",
          "Logits against Hugging Face (fp32, eager attention), batch 4 × 128. "
          + ("bf16: the bound is twice PyTorch eager's own bf16 error on the same inputs (fusion_lab/precision.py)."
             if dt == "bf16" else "fp32: bound 1e-3."), "",
          table(["model", "implementation", "max abs diff", "bound", "argmax agree", ""], rs, "llrrrl"), ""]

    # Latency
    if any(c[0] != "eager" for c in columns(all_S)):
        L += ["## Latency", "", f"![speedup over eager](img/{chart(all_S, P.REPORTS / slug / 'img')})", ""]
    elif columns(all_S):
        L += ["## Latency", "", "**No speedup chart: only PyTorch eager has latency results; the trials of every other "
              "implementation failed (see the trial logs under raw/).**", ""]
    else:
        L += ["## Latency", "", "**No latency measurements: every trial failed (see the trial logs under raw/).**", ""]
    for scope in ("model", "block"):
        rs = []
        for m, S in all_S.items():
            for shape in SHORT_SHAPES:
                vals = {key(c): ms(S, c, scope, shape) for c in cols}
                others = [v for k, v in vals.items() if v and k.split(":")[0] in OTHERS]
                cells = []
                for k in vals:
                    v = vals[k]
                    cells.append("" if v is None else (f"**{v:.2f}**" if v == min(x for x in vals.values() if x) else f"{v:.2f}"))
                own = vals.get("own")
                rel = [f(100 * (vals[k] - own) / own, "+.1f") + "%" if vals.get(k) and own else ""
                       for k in ("own_tk", "own_tk:tk_attention")]
                owns = [v for k, v in vals.items() if v and k.startswith("own")]
                rs.append([m, shape.replace("x", "×"), *cells, *rel,
                           f(100 * (min(owns) - min(others)) / min(others), "+.1f") + "%" if owns and others else ""])
        head = ["model", "shape", *[NAME[key(c)] for c in cols], "own + TK vs own", "own + TK attention vs own",
                "best own vs best other"]
        keep = [k for k in range(len(head)) if k < 2 or any(r[k] != "" for r in rs)]   # drop empty columns
        L += [f"{'Full model' if scope == 'model' else 'One block'}, median ms (bold: fastest):", "",
              table([head[k] for k in keep], [[r[k] for k in keep] for r in rs]), ""]

    # Kernels and compile time
    rs = []
    for m, S in all_S.items():
        for col in cols:
            r, r1 = row(S, col), row(S, col, shape=SHORT_SHAPES[0])
            if r:
                rs.append([m, NAME[key(col)], r["kernels"], f(r1["compile_s"] if r1 else None, ".1f"), f(r["compile_s"], ".1f")])
    L += ["## Kernels per call and compile time", "",
          f"Kernels per full-model call at {PROFILE_SHAPE.replace('x', ' × ')} (CUPTI); compile time = first call, cold caches.", "",
          table(["model", "implementation", "kernels", f"compile s, {SHORT_SHAPES[0]}", f"compile s, {PROFILE_SHAPE}"], rs), ""]

    # ncu per block
    rs = []
    for m, S in all_S.items():
        for i, c in cols:
            n = S.get(i, {}).get("ncu", {}).get(c.name)
            if not n:
                continue
            t = n["totals"]
            tc = tensor_pct(n)
            rs.append([m, NAME[key((i, c))], t["all"]["count"], f(t["matmul_library"]["time_ms"], ".3f"),
                       f(t["generated"]["time_ms"], ".3f"), f(t["all"]["time_ms"], ".3f"),
                       f(t["all"]["dram_MB"], ".0f"), f(tc, ".0f") if tc is not None else "n/a"])
    L += ["## Kernel time per block (ncu)", "",
          f"One transformer block at {PROFILE_SHAPE.replace('x', ' × ')}, every kernel profiled by Nsight Compute "
          "(serialized, so this is kernel time without launch gaps). *matmul* is every GEMM kernel (cuBLAS, Triton "
          "templates, ThunderKittens), *other* everything else, fused attention included. Tensor-core %: "
          "time-weighted tensor-pipe utilization of the matmul kernels.", "",
          table(["model", "implementation", "kernels", "matmul ms", "other ms", "total ms", "DRAM MB", "tensor-core %"], rs), ""]

    # Timeline
    rs = []
    for m, S in all_S.items():
        for i, c in cols:
            t = S.get(i, {}).get("timeline", {}).get(c.name, {}).get("model")
            if t:
                rs.append([m, NAME[key((i, c))], t["kernels_per_call"], f(t["wall_ms"]), f(t["busy_ms"]), f(t["gaps_ms"]),
                           f(t["mean_gap_us"], ".1f"), f(t["outside_ms"])])
    L += ["## Timeline, full model", "",
          f"{PROFILE_SHAPE.replace('x', ' × ')}, CUPTI, median of 10 calls: busy = kernel time, gaps = GPU idle between "
          "kernels, outside = wall time before the first and after the last kernel.", "",
          table(["model", "implementation", "kernels", "wall ms", "busy ms", "gaps ms", "mean gap µs", "outside ms"], rs), ""]

    # ThunderKittens library
    tkc = next((S["own_tk"]["tk_check"] for S in all_S.values() if S.get("own_tk", {}).get("tk_check")), None)
    if tkc:
        b = tkc.get("build", {})
        L += ["## ThunderKittens kernels against the libraries", "",
              f"`scripts/7_thunderkittens/check_tk.py`: library built with CUDA {b.get('cuda')} from ThunderKittens "
              f"`{str(b.get('thunderkittens_commit'))[:8]}`; correctness bound {tkc['rel_tol']:.4f} × max |ref|. "
              f"Checks: {'all passed' if tkc['ok'] else '**some FAILED**'}.", ""]
        rs = []
        for g in tkc["gemm"]:
            if g.get("supported") and "tk_ms" in g:
                rs.append([f"{g['M']}×{g['N']}×{g['K']}", "Bᵀ" if g["trans_b"] else "B", g["epilogue"] or "none",
                           g["block_n"], f(g["tk_ms"] * 1e3, ".1f"), f(g["cublas_ms"] * 1e3, ".1f"),
                           f(g["tk_TFLOPs"], ".0f"), f(g["cublas_ms"] / g["tk_ms"], ".2f")])
        if rs:
            med = statistics.median(float(r[-1]) for r in rs)
            L += [f"GEMM, TK vs `torch.mm` / `torch.addmm` (cuBLAS), median of 50 launches. Median speed ratio "
                  f"cuBLAS / TK: {med:.2f}.", "",
                  table(["M×N×K", "B", "epilogue", "tile N", "TK µs", "cuBLAS µs", "TK TFLOP/s", "cuBLAS / TK"], rs), ""]
        rs = [[a["case"], f"{a['B']}×{a['T']}", f(a.get("rel_err"), ".1e"), f(a.get("tk_ms", 0) * 1e3, ".1f"),
               f(a.get("sdpa_ms", 0) * 1e3, ".1f"), "ok" if a["ok"] else "**FAIL**"] for a in tkc["attention"]]
        L += ["Attention, TK vs PyTorch `scaled_dot_product_attention` (FlashAttention-2 on H100; k and v "
              "expanded for grouped heads):", "",
              table(["layout", "B×T", "rel err", "TK µs", "sdpa µs", ""], rs, "llrrrl"), ""]

    # Trials
    rs = []
    for m, S in all_S.items():
        for i in impls:
            for tid, t in S.get(i, {}).get("trials", {}).items():
                rs.append([m, i, tid, t["status"].split(" (")[0], f(t["seconds"], ".0f")])
    total = sum(float(r[-1]) for r in rs if r[-1] != "n/a")
    L += ["## Trials", "", f"{len(rs)} trials, {total / 60:.0f} min in total.", "",
          "<details><summary>All trials</summary>", "",
          table(["model", "impl", "trial", "status", "s"], rs, "llllr"), "", "</details>", ""]
    return "\n".join(L)
