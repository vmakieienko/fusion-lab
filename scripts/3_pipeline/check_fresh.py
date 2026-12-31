"""Check that a rented-GPU run measured every trial itself (scripts/remote/gcp_h100.sh run, after the collects).

    python3 scripts/3_pipeline/check_fresh.py results/<machine> --models gpt2 bert --impls eager own [--commit C]

For each model and implementation, raw/<impl>/run.json (written by collect.py --same-commit) must exist, name the
commit of this checkout (or --commit) with no uncommitted changes, and give every trial it covered a status
recorded by that commit in trials.json: a trial skipped as "done" from results of another commit (the committed
results of an earlier session, H100 session 2) fails the check. Standard library only. Exit 1 on any problem.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def problems(machine_dir: Path, models: list[str], impls: list[str], commit: str) -> tuple[list[str], int]:
    bad, n = [], 0
    for m in models:
        for i in impls:
            raw = machine_dir / m / "raw" / i
            if not (raw / "trials.json").exists() and not (raw / "run.json").exists():
                continue                          # not measured for this model (e.g. xla is GPT-2 only)
            try:
                run = json.loads((raw / "run.json").read_text())
                trials = json.loads((raw / "trials.json").read_text())
            except (OSError, ValueError) as e:
                bad.append(f"{m}/{i}: {e}")
                continue
            if run.get("commit") != commit or run.get("dirty"):
                bad.append(f"{m}/{i}: run.json of commit {run.get('commit')} (dirty {run.get('dirty')}), this is {commit}")
                continue
            for t in run.get("trials", {}):
                g = (trials.get(t) or {}).get("git") or {}
                n += 1
                if g.get("commit") != commit or g.get("dirty"):
                    bad.append(f"{m}/{i}/{t}: recorded by {g.get('commit')} (dirty {g.get('dirty')}), not {commit}")
            bad += [f"{m}/{i}/{t}: no result of this commit" for t in run.get("stale", [])]
    return bad, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("machine_dir", type=Path)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--impls", nargs="+", required=True)
    ap.add_argument("--commit", default=None, help="default: git rev-parse --short HEAD")
    a = ap.parse_args()
    commit = a.commit or subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                        check=True).stdout.strip()
    bad, n = problems(a.machine_dir, a.models, a.impls, commit)
    for b in bad:
        print(f"check_fresh: {b}")
    if not n and not bad:
        bad = ["no run.json found: nothing was measured"]
        print(f"check_fresh: {bad[0]}")
    print(f"check_fresh: {n} trials of {commit} checked, {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
