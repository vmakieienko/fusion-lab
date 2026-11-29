"""Build the comparison reports docs/report/<machine>/<model>.md and summary.md.

Reads results/<machine>/<model>/<impl>.json for every model (gpt2, smollm2, bert) and its
implementations (eager, inductor, own, torchax; xla = the JAX port, GPT-2 only). By default, an
implementation whose intermediate report is missing is collected first (collect.py, which
itself resumes: only missing trials run). Every table and number in the report comes from
those files; the Stage 2 docs link to its sections.

Usage:
    uv run scripts/3_pipeline/report.py                          # collect what's missing, build
    uv run scripts/3_pipeline/report.py --collect none           # build from existing results only
    uv run scripts/3_pipeline/report.py --model bert --collect own   # re-collect own for BERT (missing trials), build
    uv run scripts/3_pipeline/report.py --collect all --force    # re-run every trial (~25 min), build
    uv run scripts/3_pipeline/report.py --quick                  # pass --quick to collect.py
    FUSION_LAB_DTYPE=bf16 uv run scripts/3_pipeline/report.py --profile short   # H100: best configurations only

A short-profile run (collect.py --profile short, recorded in machine.json) gets one report,
docs/report/<machine>/summary.md (report_short.py), instead of the per-model ones.
"""

import argparse
import json
import subprocess
import sys

from fusion_lab import pipeline as P
from fusion_lab.pipeline import PROFILE_SHAPE, f, table

sys.path.insert(0, str(P.SCRIPTS / "6_guided_optimization"))
sys.path.insert(0, str(P.SCRIPTS / "3_pipeline"))
import guided_report  # noqa: E402

ANCHORS = {}


def section(anchor: str, title: str, level: int = 2) -> list[str]:
    ANCHORS[anchor] = title
    return [f'<a id="{anchor}"></a>', "", f"{'#' * level} {title}", ""]


def pct(a, b):
    """Relative difference of a vs b, in percent."""
    return None if a is None or b is None or not b else 100 * (a - b) / b


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--machine", default=None, help="results folder name (default: slug of the GPU name)")
    parser.add_argument("--model", nargs="+", choices=P.MODELS, default=list(P.MODELS))
    parser.add_argument("--collect", nargs="+", default=["missing"],
                        help="'missing' (default), 'none', 'all', or implementation names")
    parser.add_argument("--force", action="store_true", help="with --collect: re-run every trial")
    parser.add_argument("--retry-failed", action="store_true", help="with --collect: re-run trials that failed")
    parser.add_argument("--quick", action="store_true", help="with --collect: skip slow trials")
    parser.add_argument("--profile", choices=P.PROFILES, default=None,
                        help="default: the profile in results/<machine>/machine.json, else full")
    args = parser.parse_args()

    slug = args.machine or P.machine_slug()
    if args.profile is None:
        mj = P.machine_dir(slug) / "machine.json"
        args.profile = json.loads(mj.read_text()).get("profile", "full") if mj.exists() else "full"
    failed, all_S = [], {}
    for model in args.model:
        mdir = P.model_dir(slug, model)
        impls = P.impls(model)
        sel = args.collect
        if sel == ["all"]:
            todo = impls
        elif sel == ["missing"]:
            todo = [i for i in impls if not (mdir / f"{i}.json").exists()]
        elif sel == ["none"]:
            todo = []
        else:
            bad = [i for i in sel if i not in P.IMPLS]
            if bad:
                parser.error(f"unknown implementation(s): {bad}")
            todo = [i for i in sel if i in impls]
        for impl in todo:
            cmd = [sys.executable, str(P.SCRIPTS / "3_pipeline" / "collect.py"), "--impl", impl,
                   "--model", model, "--machine", slug]
            cmd += ["--force"] if args.force else []
            cmd += ["--retry-failed"] if args.retry_failed else []
            cmd += ["--quick"] if args.quick else []
            cmd += ["--profile", args.profile]
            print(f"== collect {model} {impl}", flush=True)
            if subprocess.run(cmd, cwd=P.ROOT).returncode != 0:
                failed.append(f"{model}/{impl}")
        S = {}
        for impl in P.IMPLS:                   # every report there, also ones this GPU can't run (own_tk)
            p = mdir / f"{impl}.json"
            if p.exists():
                S[impl] = json.loads(p.read_text())
        if not S:
            print(f"no intermediate reports in {mdir}; skipped")
            continue
        all_S[model] = S
        if args.profile == "short":
            continue
        out = P.REPORTS / slug / f"{model}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        ANCHORS.clear()
        out.write_text(build(slug, S, model))
        print(f"wrote {out}")
    if all_S and args.profile == "short":
        import report_short
        out = P.REPORTS / slug / "summary.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report_short.build(slug, all_S))
        print(f"wrote {out}")
    elif all_S:
        import summary
        out = P.REPORTS / slug / "summary.md"
        out.write_text(summary.build(slug, all_S))
        print(f"wrote {out}")
    if failed:
        print(f"collect reported failed trials for: {', '.join(failed)} (see the Trials section)")
    return 1 if failed else 0


# ---------------------------------------------------------------------------

def build(slug: str, S: dict, model: str = "gpt2") -> str:
    from fusion_lab import models as model_registry
    spec = model_registry.get(model)
    X = P.xla_impl(model)                  # XLA: the JAX port for GPT-2, torchax otherwise
    LAST_MM = P.block_matmuls(model)[-1]
    machine = next(iter(S.values()))["machine"]

    def row(impl, cfg, scope="model", shape=PROFILE_SHAPE):
        return P.bench_row(S[impl], cfg, scope, shape) if impl in S else None

    def ms(impl, cfg, scope="model", shape=PROFILE_SHAPE):
        r = row(impl, cfg, scope, shape)
        return r["latency_ms_median"] if r else None

    def ncu(impl, cfg):
        return S.get(impl, {}).get("ncu", {}).get(cfg)

    def tot(impl, cfg, cat, key):
        n = ncu(impl, cfg)
        return n["totals"][cat][key] if n else None

    def matmul(impl, cfg, op):
        n = ncu(impl, cfg)
        return next((k for k in n["kernels"] if k["op"] == op), None) if n else None

    def tl(impl, cfg, scope):
        return S.get(impl, {}).get("timeline", {}).get(cfg, {}).get(scope)

    def label(impl, cfg):
        return P.config(impl, cfg).label

    L = [f"# Comparison report: {spec.label} on {machine.get('gpu', slug)}", "",
         f"Model axis: [all models side by side](summary.md). "
         + ("XLA = the hand-written JAX port (`jax.jit`); torchax runs the unchanged PyTorch model through XLA."
            if X == "xla" else "XLA = the unchanged PyTorch model through XLA via torchax (no JAX port for this model)."), "",
         "> Generated by `scripts/3_pipeline/report.py` from `results/" + slug + "/" + model + "/*.json`. "
         "Don't edit by hand: re-run the pipeline instead. Explanations are in "
         "[docs/2_fusion_analysis/](../../2_fusion_analysis/findings.md).", ""]

    # --- machine and provenance
    pk = machine.get("packages", {})
    L += section("machine", "Machine and software")
    L += [table(["", ""], [
        ["GPU", f"{machine.get('gpu')} ({machine.get('gpu_memory')}, compute capability {machine.get('compute_capability')})"],
        ["driver", machine.get("driver")], ["CPU", machine.get("cpu")],
        ["OS", machine.get("os") + (" (WSL2)" if machine.get("wsl") else "")], ["Python", machine.get("python")],
        ["packages", ", ".join(f"{k} {v}" for k, v in pk.items())],
        ["precision", "fp32 everywhere, TF32 off, `jax_default_matmul_precision=highest`"],
    ], "ll"), ""]
    trows = []
    for impl, s in S.items():
        tr = s["trials"]
        okc = sum(v["status"] == "ok" for v in tr.values())
        expected = len(P.trials(impl, model))
        commits = sorted({v.get("git", {}).get("commit", "?") + ("+dirty" if v.get("git", {}).get("dirty") else "") for v in tr.values()})
        dates = sorted(v["finished"][:10] for v in tr.values() if v.get("finished"))
        bad = [t for t, v in tr.items() if v["status"] != "ok"]
        trows.append([s["label"], f"{okc}/{expected}", ", ".join(bad) or "—", ", ".join(commits),
                      f"{dates[0]} – {dates[-1]}" if dates else "", f"[{impl}.md](../../../results/{slug}/{model}/{impl}.md)"])
    L += ["Trials per implementation (each one process; raw outputs and logs in `results/" + slug + "/" + model + "/raw/`):", "",
          table(["implementation", "ok", "failed", "code commit", "collected", "intermediate report"], trows, "lrllll"), ""]
    L += ["Reproduce:", "", "```bash",
          *[f"uv run scripts/3_pipeline/collect.py --model {model} --impl {i}" for i in P.impls(model)],
          f"uv run scripts/3_pipeline/report.py --model {model} --collect none   # this file",
          "```", ""]

    # --- key numbers
    x, i, e = ms(X, "default"), ms("inductor", "default"), ms("eager", "default")
    it = ms("inductor", "tunableop")
    mm_i, mm_x = matmul("inductor", "default", LAST_MM), matmul(X, "default", LAST_MM)
    L += section("key-numbers", f"Key numbers (full model and one block, {PROFILE_SHAPE.replace('x', ' × ')})")
    kn = [
        f"Out of the box, full model: XLA **{f(x)} ms**, Inductor **{f(i)} ms**, eager {f(e)} ms; "
        f"Inductor/XLA = {f(i / x if x and i else None)}×. Kernels per call: XLA {f(row(X, 'default')['kernels'] if row(X, 'default') else None, 'd')}, "
        f"Inductor {f(row('inductor', 'default')['kernels'] if row('inductor', 'default') else None, 'd')}.",
        f"XLA with GEMM autotuning off: {f(ms(X, 'no_autotune'))} ms. Inductor with cuBLASLt: {f(ms('inductor', 'cublaslt'))} ms; "
        f"forced autotune: {f(ms('inductor', 'autotune'))} ms ({f(ms('inductor', 'autotune_cublaslt'))} ms with cuBLASLt).",
        f"Equal autotuned matmuls (Inductor + TunableOp vs XLA): **{f(it)} vs {f(x)} ms** ({f(pct(it, x), '+.1f')}%). "
        f"One block: {f(ms('inductor', 'tunableop', 'block'))} vs {f(ms(X, 'default', 'block'))} ms.",
        f"Per block (ncu), Inductor + TunableOp vs XLA: matmul library time {f(tot('inductor', 'tunableop', 'matmul_library', 'time_ms'), '.2f')} vs "
        f"{f(tot(X, 'default', 'matmul_library', 'time_ms'), '.2f')} ms; generated kernels "
        f"{f(tot('inductor', 'tunableop', 'generated', 'count'), 'd')} vs {f(tot(X, 'default', 'generated', 'count'), 'd')}, "
        f"{f(tot('inductor', 'tunableop', 'generated', 'time_ms'), '.2f')} vs {f(tot(X, 'default', 'generated', 'time_ms'), '.2f')} ms "
        f"({f(pct(tot('inductor', 'tunableop', 'generated', 'time_ms'), tot(X, 'default', 'generated', 'time_ms')), '+.0f')}%), "
        f"{f(tot('inductor', 'tunableop', 'generated', 'dram_MB'), '.0f')} vs {f(tot(X, 'default', 'generated', 'dram_MB'), '.0f')} MB DRAM "
        f"({f(pct(tot('inductor', 'tunableop', 'generated', 'dram_MB'), tot(X, 'default', 'generated', 'dram_MB')), '+.0f')}%).",
    ]
    if mm_i and mm_x:
        kn.append(f"Last matmul of the block ({LAST_MM}): Inductor default `{short(mm_i['kernel'])}` reads {mm_i['read_MB']:.0f} MB in "
                  f"{mm_i['time_us'] / 1e3:.2f} ms; XLA `{short(mm_x['kernel'])}` reads {mm_x['read_MB']:.0f} MB in {mm_x['time_us'] / 1e3:.2f} ms.")
    tx, ti = tl(X, "default", "model"), tl("inductor", "tunableop", "model")
    if tx and ti:
        kn.append(f"Timeline, full model: mean gap between kernels XLA {tx['mean_gap_us']:.1f} µs vs Inductor {ti['mean_gap_us']:.1f} µs; "
                  f"time outside kernels per call XLA {tx['outside_ms']:.2f} ms vs Inductor {ti['outside_ms']:.2f} ms.")
    o = S.get("xla", {}).get("jax_overhead")
    if o and "bfc" in o["settings"]:
        rows = o["settings"]["bfc"]["rows"]
        small = [r["hold_median_ms"] for r in rows if r["size_mb"] <= 2]
        big = [r["hold_median_ms"] for r in rows if r["size_mb"] >= 8]
        if small and big:
            rng = lambda v: f"{min(v):.2f}" if f"{min(v):.2f}" == f"{max(v):.2f}" else f"{min(v):.2f}–{max(v):.2f}"
            kn.append(f"JAX per-call cost of `x + 1`: {rng(small)} ms for outputs ≤ 2 MB, "
                      f"{rng(big)} ms for ≥ 8 MB (the step lies in between; see the table).")
    if row("own", "default"):
        ot = ms("own", "tunableop")
        kn.append(f"Own compiler (Stages 4 and 6: all optimizations, incl. fused attention and matmul epilogues), full model: **{f(ms('own', 'default'))} ms** default, **{f(ot)} ms** with TunableOp "
                  f"({f(pct(ot, x), '+.1f')}% vs XLA, {f(pct(ot, it), '+.1f')}% vs Inductor + TunableOp); "
                  f"kernels per call {f(row('own', 'default')['kernels'], 'd')}. Per block (ncu, TunableOp): generated kernels "
                  f"{f(tot('own', 'tunableop', 'generated', 'count'), 'd')}, {f(tot('own', 'tunableop', 'generated', 'time_ms'), '.2f')} ms, "
                  f"{f(tot('own', 'tunableop', 'generated', 'dram_MB'), '.0f')} MB DRAM.")
    cx, ci, ca = (row(*a) for a in ((X, "default"), ("inductor", "default"), ("inductor", "autotune")))
    if row("torchax", "default") and row("xla", "default"):
        tr, xr = row("torchax", "default"), row("xla", "default")
        tb, xb = row("torchax", "default", "block"), row("xla", "default", "block")
        kn.append(f"Unchanged PyTorch model through XLA (torchax, Stage 5) vs the JAX port, full model: "
                  f"**{f(tr['latency_ms_median'])} vs {f(xr and xr['latency_ms_median'])} ms** "
                  f"({f(pct(tr['latency_ms_median'], xr and xr['latency_ms_median']), '+.1f')}%), kernels per call {tr['kernels']} vs "
                  f"{xr and xr['kernels']}; one block {f(tb and tb['latency_ms_median'])} vs {f(xb and xb['latency_ms_median'])} ms. "
                  f"Per block (ncu): generated kernels {f(tot('torchax', 'default', 'generated', 'count'), 'd')} vs "
                  f"{f(tot('xla', 'default', 'generated', 'count'), 'd')}, {f(tot('torchax', 'default', 'generated', 'time_ms'), '.2f')} vs "
                  f"{f(tot('xla', 'default', 'generated', 'time_ms'), '.2f')} ms, {f(tot('torchax', 'default', 'generated', 'dram_MB'), '.0f')} vs "
                  f"{f(tot('xla', 'default', 'generated', 'dram_MB'), '.0f')} MB DRAM; matmul library "
                  f"{f(tot('torchax', 'default', 'matmul_library', 'time_ms'), '.2f')} vs {f(tot('xla', 'default', 'matmul_library', 'time_ms'), '.2f')} ms.")
    co = row("own", "default")
    kn.append(f"Cold compile, full model: XLA {f(cx and cx['compile_s'], '.1f')} s, Inductor {f(ci and ci['compile_s'], '.1f')} s, "
              f"Inductor forced autotune {f(ca and ca['compile_s'], '.0f')} s"
              + (f", own compiler {f(co['compile_s'], '.1f')} s." if co else "."))
    L += [f"- {k}" for k in kn] + [""]

    # --- accuracy
    L += section("accuracy", "Accuracy")
    acc = [(s["label"], r) for s in S.values() if s["accuracy"] for r in s["accuracy"]["results"]]
    if acc:
        a0 = next(s["accuracy"] for s in S.values() if s["accuracy"])
        L += [f"Max |logits − Hugging Face| for the full model at batch {a0['batch']} × seq {a0['seq']} "
              f"(tolerance {a0['tol']:g}); argmax agreement over all positions.", "",
              table(["variant", "max abs diff", "argmax agree", "within tolerance"],
                    [[r["variant"], f(r["max_abs_diff"], ".2e"), f(r["argmax_agree"], ".4f"), "yes" if r["ok"] else "**no**"]
                     for _, r in acc]), ""]

    # --- baseline
    L += section("baseline", "Baseline: default configurations, all shapes")
    L += ["Median of 100 synchronized calls after 25 warm-up calls. Compile = wall time of the first call "
          "with Inductor's caches disabled. Kernels counted with CUPTI (memcpy/memset excluded).", ""]
    rows = []
    for scope in ("block", "model"):
        for shape in P.SHAPES:
            for impl in P.impls(model):
                r = row(impl, "default", scope, shape)
                if r:
                    rows.append([scope, shape.replace("x", "×"), label(impl, "default"), f(r["compile_s"]),
                                 f(r["latency_ms_median"]), f(r["latency_ms_p90"]), f(r["tokens_per_s"], ".0f"), r["kernels"]])
    L += [table(["scope", "B×T", "implementation", "compile s", "median ms", "p90 ms", "tokens/s", "kernels"], rows, "lllrrrrr"), ""]

    # --- configurations at the profile shape
    for scope in ("model", "block"):
        anchor = f"configs-{scope}"
        L += section(anchor, f"All configurations, {'full model' if scope == 'model' else 'one block'}, {PROFILE_SHAPE.replace('x', ' × ')}")
        rs = []
        for impl, s in S.items():
            for c in P.CONFIGS[impl]:
                r = row(impl, c.name, scope)
                if r:
                    rs.append((r["latency_ms_median"], c, r))
        rs.sort(key=lambda t: -t[0])
        if scope == "model" and rs:
            top = max(v for v, _, _ in rs)
            L += ["```mermaid", "xychart-beta",
                  f'    title "Full model, {PROFILE_SHAPE}: median latency (ms, lower is better)"',
                  "    x-axis [" + ", ".join(f'"{c.label}"' for _, c, _ in rs) + "]",
                  f'    y-axis "ms" 0 --> {int(top * 1.08) + 1}',
                  "    bar [" + ", ".join(f"{v:.1f}" for v, _, _ in rs) + "]", "```", ""]
        L += [table(["configuration", "median ms", "p90 ms", "compile s", "kernels", "what changes"],
                    [[c.label, f(v), f(r["latency_ms_p90"]), f(r["compile_s"], ".1f"), r["kernels"], c.what] for v, c, r in rs],
                    "lrrrrl"), ""]

    L += section("configs-shapes", "Configurations across shapes (median ms)")
    for scope in ("model", "block"):
        cols = [(impl, c) for impl in S for c in P.CONFIGS[impl] if c.bench == "all"]
        L += [f"**{'Full model' if scope == 'model' else 'One block'}**", "",
              table(["B×T", *[c.label for _, c in cols]],
                    [[shape.replace("x", "×"), *[f(ms(impl, c.name, scope, shape)) for impl, c in cols]] for shape in P.SHAPES]), ""]

    # --- ncu
    L += section("kernel-profile", f"Per-kernel profile, one block, {PROFILE_SHAPE.replace('x', ' × ')}")
    L += ["Nsight Compute replays each kernel in isolation with caches flushed (cold-cache numbers; "
          "their sum exceeds the steady-state latency). \"Matmul library\" = cuBLAS/cuBLASLt kernels "
          "including cuBLASLt's extra epilogue launches; \"generated\" = every other kernel.", ""]
    rs = []
    for impl, s in S.items():
        for cname, n in s["ncu"].items():
            t = n["totals"]
            br = row(impl, cname, "block")
            rs.append([label(impl, cname), f(t["matmul_library"]["time_ms"], ".2f"), t["matmul_library"]["count"],
                       t["generated"]["count"], f(t["generated"]["time_ms"], ".2f"), f(t["generated"]["dram_MB"], ".0f"),
                       f(t["all"]["time_ms"], ".2f"), f(t["all"]["dram_MB"], ".0f"), f(br and br["latency_ms_median"])])
    L += [table(["configuration", "matmul ms", "matmul kernels", "generated kernels", "generated ms", "generated DRAM MB",
                 "kernel sum ms", "total DRAM MB", "wall ms (bench)"], rs), ""]

    L += section("matmuls", f"Matmuls one by one, one block, {PROFILE_SHAPE.replace('x', ' × ')}", 3)
    profiled = [(impl, c) for impl, s in S.items() for c in s["ncu"]]
    found = {k["op"] for i, c in profiled for k in ncu(i, c)["kernels"] if k["category"] == "matmul"}
    mm_rows = P.block_matmuls(model) + sorted((o for o in found if o.startswith("matmul ")), key=lambda o: int(o.split()[1]))
    L += ["Time (ms) / DRAM read (MB) of each matmul kernel, epilogue launches excluded. Matmuls are named by "
          "launch position where that order is known (eager, own compiler, and every GPT-2 implementation); "
          "elsewhere they appear as `matmul k` in launch order.", "",
          table(["matmul", *[label(i, c) for i, c in profiled]],
                [[op, *[(lambda k: f"{k['time_us'] / 1e3:.2f} / {k['read_MB']:.0f}" if k else "")(matmul(i, c, op))
                        for i, c in profiled]] for op in mm_rows]), ""]
    L += ["Kernel chosen for each matmul:", "",
          table(["matmul", *[label(i, c) for i, c in profiled]],
                [[op, *[(lambda k: f"`{short(k['kernel'])}`" if k else "")(matmul(i, c, op)) for i, c in profiled]]
                 for op in mm_rows], "l" * (len(profiled) + 1)), ""]

    # --- kernel map
    L += section("kernel-map", "Kernel map: what each compiler launches for one block")
    km = [(impl, key, ks) for impl, s in S.items() for key, ks in s["kernel_map"].items()]
    L += ["Compiler-level launches from XLA's optimized HLO, Inductor's generated code and the own compiler's step plan "
          "(`dump_kernels.py`); cuBLASLt epilogue launches and copies don't appear here.", "",
          table(["compiler", "block shape", "kernels", "of which matmul calls"],
                [[S[impl]["label"], key.removeprefix("block_").replace("x", "×"), len(ks),
                  sum(("matmul" in k["kind"].lower() or "extern" in k["name"] or "library" in k["kind"]) for k in ks)]
                 for impl, key, ks in km]), ""]
    for impl, key, ks in km:
        L += [f"<details><summary>{S[impl]['label']}, block {key.removeprefix('block_')}: {len(ks)} kernels</summary>", "",
              P.kernel_map_table(impl, ks), "", "</details>", ""]

    # --- timeline
    L += section("timeline", f"Timeline per call, {PROFILE_SHAPE.replace('x', ' × ')}")
    L += ["CUPTI activity records (torch.profiler), median of 10 synchronized calls. busy = sum of kernel times; "
          "gaps = GPU idle between the first and last kernel; outside = wall time not covered by kernels "
          "(dispatch before, synchronization after).", ""]
    rs = []
    for scope in ("block", "model"):
        for impl, s in S.items():
            for cname, d in s["timeline"].items():
                if scope in d:
                    t = d[scope]
                    rs.append([scope, label(impl, cname), t["kernels_per_call"], f(t["wall_ms"]), f(t["busy_ms"]),
                               f(t["gaps_ms"]), f(t["mean_gap_us"], ".1f"), f(t["outside_ms"])])
    L += [table(["scope", "configuration", "kernels", "wall ms", "busy ms", "gaps ms", "mean gap µs", "outside ms"], rs, "llrrrrrr"), ""]

    # --- Stage 6
    if "own" in S:
        L += section("guided", "Guided optimization: predicted vs measured gains (Stage 6)")
        L += guided_report.section(S["own"], model, P.REPORTS / slug / "img")

    # --- jax overhead
    if o:
        L += section("jax-overhead", "JAX per-call overhead")
        L += [P.overhead_table(o), ""]
        L += ["Settings: " + "; ".join(f"`{k}`: " + ", ".join(f"{a}={b}" for a, b in v["env"].items())
                                       for k, v in o["settings"].items()) + ".", ""]
    return "\n".join(L)


def short(kernel: str) -> str:
    """'void magma_sgemmEx_kernel<float, ...>(int, ...)' -> 'magma_sgemmEx_kernel'."""
    k = kernel.removeprefix("void ")
    return k.split("<")[0].split("(")[0]


if __name__ == "__main__":
    sys.exit(main())
