"""Measure every ablation configuration of the own compiler (fusion_lab/ablation.py).

For each round, two child processes run: matmuls through PyTorch's default library, and
through cuBLASLt with TunableOp (the `tunableop` toggle needs its own process). The order of
the two children alternates between rounds and each child runs its configurations in a fresh
random order, so slow drift of the GPU clock spreads over all configurations instead of
biasing some. Per configuration and round: compile (from one captured graph), warm up, then
the median of --iters synchronized calls; the kernel count in the first round.

Usage:
    uv run scripts/6_guided_optimization/ablation.py --out results/adhoc/ablation.json
    uv run scripts/6_guided_optimization/ablation.py --rounds 1 --iters 10 --out /tmp/a.json   # quick
"""

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def child(args) -> None:
    import torch

    from fusion_lab import ablation, compiler
    from fusion_lab.bench import configure_torch_blas, count_kernels
    from fusion_lab import models as model_registry
    from fusion_lab import precision

    tunable = args.blas == "tunableop"
    if tunable:
        configure_torch_blas("cublaslt", 8)
    torch.backends.cuda.matmul.allow_tf32 = False
    batch, seq = (int(v) for v in args.shape.split("x"))
    spec = model_registry.get(args.model)
    model = spec.load()
    module = model if args.scope == "model" else spec.block(model)
    x = precision.torch_input(spec.inputs(args.scope, batch, seq))
    graph = compiler.capture(module, (x,))
    configs = [c for c in ablation.all_configs() if ("tunableop" in c) == tunable]
    random.Random(args.seed).shuffle(configs)
    with open(args.child_out, "w") as f, torch.no_grad():
        for on in configs:
            spec, _ = ablation.options_spec(on)
            t0 = time.perf_counter()
            c = compiler.compile(module, (x,), options=spec, graph=graph)
            compile_s = time.perf_counter() - t0

            def run():
                c(x)
                torch.cuda.synchronize()
            for _ in range(args.warmup):
                run()
            ts = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                run()
                ts.append((time.perf_counter() - t0) * 1e3)
            rec = {"config": ablation.key(on), "round": args.round, "median_ms": statistics.median(ts),
                   "min_ms": min(ts), "compile_s": compile_s, "steps": len(c.executable.steps)}
            if args.round == 0:
                rec["kernels"] = count_kernels(run)[0]
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  {rec['config']:<70} {rec['median_ms']:8.2f} ms", flush=True)
            del c
            torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", help="gpt2 | smollm2 | bert")
    parser.add_argument("--scope", choices=["block", "model"], default="model")
    parser.add_argument("--shape", default="4x512")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--blas", choices=["default", "tunableop"], default="default", help=argparse.SUPPRESS)
    parser.add_argument("--round", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--child-out", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args)
        return 0

    from fusion_lab import ablation

    records = []
    t_start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        for r in range(args.rounds):
            for blas in (["default", "tunableop"] if r % 2 == 0 else ["tunableop", "default"]):
                part = os.path.join(tmp, f"{r}_{blas}.jsonl")
                print(f"round {r}, {blas}", flush=True)
                cmd = [sys.executable, __file__, "--child", "--blas", blas, "--round", str(r), "--seed", str(r),
                       "--model", args.model, "--scope", args.scope, "--shape", args.shape, "--warmup", str(args.warmup),
                       "--iters", str(args.iters), "--child-out", part, "--out", str(args.out)]
                proc = subprocess.run(cmd)
                if proc.returncode != 0:
                    print(f"child failed: round {r} {blas}", file=sys.stderr)
                    return 1
                records += [json.loads(l) for l in open(part)]
    table = {}
    for rec in records:
        e = table.setdefault(rec["config"], {"medians_ms": []})
        e["medians_ms"].append(rec["median_ms"])
        for k in ("kernels", "steps"):
            if k in rec:
                e[k] = rec[k]
        e.setdefault("compile_s", []).append(rec["compile_s"])
    for e in table.values():
        e["ms"] = statistics.median(e["medians_ms"])
        e["spread_ms"] = max(e["medians_ms"]) - min(e["medians_ms"])
        e["compile_s"] = statistics.median(e["compile_s"])
    out = {"model": args.model, "scope": args.scope, "shape": args.shape, "rounds": args.rounds, "iters": args.iters,
           "toggles": ablation.TOGGLES, "groups": ablation.GROUPS, "wall_s": time.perf_counter() - t_start,
           "configs": table}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"{len(table)} configurations, {out['wall_s'] / 60:.1f} min; wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
