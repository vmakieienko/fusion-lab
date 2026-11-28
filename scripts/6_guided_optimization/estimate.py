"""Predict the GPU time of every ablation configuration with the cost model (fusion_lab/estimate.py).

Two calibrations: the configuration with every toggle off (predictions of additions) and
the one with every toggle on (predictions of removals). For each, the plan of every
configuration in fusion_lab.ablation is compiled statically (nothing runs) and priced.

Usage:
    uv run scripts/6_guided_optimization/estimate.py --calib-none none.csv --calib-all all.csv \
        --timeline results/gtx-1660-ti/gpt2/raw/own/timeline_default_model.json --out estimate.json
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calib-none", type=Path, required=True, help="profile_steps.py CSV, options none, default BLAS")
    parser.add_argument("--calib-all", type=Path, required=True, help="profile_steps.py CSV, options all, TunableOp")
    parser.add_argument("--timeline", type=Path, required=True, help="timeline.py JSON of own_compile (launch cost)")
    parser.add_argument("--model", default="gpt2", help="gpt2 | smollm2 | bert")
    parser.add_argument("--scope", choices=["block", "model"], default="model")
    parser.add_argument("--shape", default="4x512")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    batch, seq = (int(v) for v in args.shape.split("x"))

    import torch

    from fusion_lab import ablation, compiler
    from fusion_lab import estimate as E
    from fusion_lab import models as model_registry
    from fusion_lab import precision

    spec = model_registry.get(args.model)
    model = spec.load()
    module = model if args.scope == "model" else spec.block(model)
    x = precision.torch_input(spec.inputs(args.scope, batch, seq))
    graph = compiler.capture(module, (x,))
    tl = json.loads(args.timeline.read_text())["results"]["own_compile"]
    launch_us = tl["mean_gap_us"]

    plans = {}

    def plan(on):
        k = ablation.key(on)
        if k not in plans:
            spec, _ = ablation.options_spec(on)
            plans[k] = E.static_plan(module, (x,), compiler.Options.parse(spec), graph=graph)
        return plans[k]

    calibs = {}
    for name, path, on in (("none", args.calib_none, frozenset()),
                           ("all", args.calib_all, frozenset(ablation.TOGGLES))):
        rows = list(csv.DictReader(path.open()))
        steps = plan(on)
        times, counts = E.steps_from_ncu(rows, len(steps))
        calibs[name] = E.Calibration(steps, times, counts, tunableop="tunableop" in on, launch_us=launch_us)

    t0 = time.perf_counter()
    configs = ablation.all_configs()
    out = {"model": args.model, "scope": args.scope, "shape": args.shape, "launch_us": launch_us,
           "constants": {n: c.constants() for n, c in calibs.items()},
           "calibration_measured_us": {n: sum(c.time_us) for n, c in calibs.items()},
           "predicted_ms": {n: {} for n in calibs}, "steps": {n: {} for n in calibs}}
    detail = {ablation.key(c) for c in [frozenset(), frozenset(ablation.TOGGLES)]
              + [frozenset({t}) for t in ablation.TOGGLES]
              + [frozenset(ablation.TOGGLES) - {t} for t in ablation.TOGGLES]}
    for i, on in enumerate(configs):
        steps = plan(on)
        k = ablation.key(on)
        for n, c in calibs.items():
            p = c.predict(steps, "tunableop" in on)
            out["predicted_ms"][n][k] = p["total_us"] / 1e3
            if k in detail:
                out["steps"][n][k] = p["steps"]
        if i % 16 == 0:
            print(f"[{i + 1}/{len(configs)}] {k}: none-calib {out['predicted_ms']['none'][k]:.2f} ms, "
                  f"all-calib {out['predicted_ms']['all'][k]:.2f} ms", flush=True)
    out["estimate_s"] = time.perf_counter() - t0
    for n, c in calibs.items():
        print(f"calibration {n}: measured busy {sum(c.time_us) / 1e3:.2f} ms; constants {c.constants()}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
