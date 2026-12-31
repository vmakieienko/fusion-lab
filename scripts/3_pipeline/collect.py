"""Run every check and measurement for one implementation and write its intermediate report.

Implementations: eager (PyTorch eager), inductor (torch.compile), xla (jax.jit, the JAX port,
GPT-2 only), own (the Stage 4 compiler), torchax (the unchanged PyTorch model through XLA).
Models: gpt2, smollm2, bert (--model, default gpt2). See docs/3_pipeline/pipeline.md. For each of its configurations (see fusion_lab/pipeline.py: CONFIGS) this
runs, each in its own process:

  accuracy           logits vs Hugging Face                    1_baseline/check_compilers.py
  bench_<config>     compile time, latency, kernels, all shapes 1_baseline/bench.py
  ncu_<config>       per-kernel time and DRAM traffic, 1 block  2_fusion_analysis/profile_kernels.py
  timeline_<config>  busy / gaps / overhead per call            2_fusion_analysis/timeline.py
  kernels_block_*    kernel -> model op map (compilers only)    2_fusion_analysis/dump_kernels.py
  jax_overhead       JAX per-call cost sweep (xla only)          2_fusion_analysis/jax_overhead.py

Outputs, under results/<machine>/<model>/ (machine = slug of the GPU name):

  raw/<impl>/<trial>.{json,csv}   raw output of each trial; raw/<impl>/logs/<trial>.log
  raw/<impl>/trials.json          status, duration and finish time of every trial
  <impl>.json, <impl>.md          intermediate report (machine-readable / readable)
  ../machine.json                 GPU, driver, OS, package versions

Profiles (--profile): full (default, everything above) or short: per implementation only its
best configuration at batch 1 x 128 and 4 x 512, accuracy, one ncu block profile and the model
timeline (for rented GPUs; see fusion_lab/pipeline.py). Precision: FUSION_LAB_DTYPE=bf16 measures
in bfloat16 into results/<machine>-bf16/.

Resumable: a trial that ran to completion earlier (its output exists and raw/<impl>/trials.json
records it) is skipped, unless --force or named in --only. A trial that failed earlier is
skipped too (re-running rarely changes a real failure), unless --retry-failed. A trial that
never finished (interrupted, e.g. a Spot preemption) always runs again.
A failed trial is recorded and the rest continue; the exit status is 1 if any failed.
--same-commit (rented GPUs, scripts/remote/gcp_h100.sh run): an earlier trial counts (done or failed) only if
the same commit ran it with no uncommitted changes, so results shipped with the code (the committed results of
an earlier session) are measured again, while a resume of this commit skips what it finished. The run then
writes raw/<impl>/run.json (commit, profile, the status of every trial it covered; check_fresh.py reads it).
Every trial runs in its own process group with a timeout (FUSION_LAB_TRIAL_TIMEOUT seconds, default 7200): a
hung trial is killed with all its children and recorded as failed.

Usage:
    uv run scripts/3_pipeline/collect.py --impl xla
    uv run scripts/3_pipeline/collect.py --impl inductor --quick          # skip forced autotuning (~8 min)
    uv run scripts/3_pipeline/collect.py --impl inductor --only 'ncu_*'   # re-run matching trials
    uv run scripts/3_pipeline/collect.py --impl own_tk --retry-failed     # after a fix: re-run what failed
    uv run scripts/3_pipeline/collect.py --impl eager --summarize-only    # rebuild the report only
    uv run scripts/3_pipeline/collect.py --list                           # print the trials
    FUSION_LAB_DTYPE=bf16 uv run scripts/3_pipeline/collect.py --impl own_tk --model smollm2 --profile short
"""

import argparse
import fnmatch
import json
import os
import shutil
import signal
import subprocess
import sys
import time

from fusion_lab import pipeline as P
from fusion_lab import precision


TRIAL_TIMEOUT = float(os.environ.get("FUSION_LAB_TRIAL_TIMEOUT", 7200))


def run_logged(cmd: list[str], log, env: dict, timeout: float) -> int | str:
    """cmd in its own process group, output to the open file log; its exit status, or "timeout" (group killed)."""
    proc = subprocess.Popen(cmd, cwd=P.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return proc.wait(timeout=timeout)
    except BaseException as e:          # the timeout, or Ctrl-C / SIGTERM of collect.py: no orphans left behind
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        if isinstance(e, subprocess.TimeoutExpired):
            return "timeout"
        raise


def run_trial(t: P.Trial, raw, log_dir) -> tuple[str, float]:
    log = log_dir / f"{t.id}.log"
    cmd = t.command(raw)
    env = {**os.environ, **P.trial_env(t)}
    t0 = time.perf_counter()
    with log.open("w") as f:
        f.write(f"$ {' '.join(cmd)}\n# XLA_FLAGS={env['XLA_FLAGS']!r}\n\n")
        f.flush()
        rc = run_logged(cmd, f, env, TRIAL_TIMEOUT)
    seconds = time.perf_counter() - t0
    if rc == "timeout":
        return f"failed (timeout after {TRIAL_TIMEOUT:.0f} s, see raw/.../logs/{t.id}.log)", seconds
    ok = rc == 0 and (raw / t.output).exists()
    if t.autotune_log:
        (raw / f"{t.id}_autotune.txt").write_text(P.autotune_tables(log.read_text()))
    return ("ok" if ok else f"failed (exit {rc}, see raw/.../logs/{t.id}.log)"), seconds


def counts(prev: dict | None, head: dict | None) -> bool:
    """An earlier trial record counts (as done or as failed) - always, or with --same-commit (head given) only if
    the same clean commit ran it."""
    if not prev or not prev.get("status"):
        return False
    if head is None:
        return True
    g = prev.get("git") or {}
    return bool(head["commit"]) and g.get("commit") == head["commit"] and not g.get("dirty") and not head["dirty"]


def _terminate(signum, frame):
    raise SystemExit(128 + signum)      # run_logged then kills the running trial's process group


def main() -> int:
    signal.signal(signal.SIGTERM, _terminate)   # `timeout` and the remote step runner stop us with SIGTERM
    signal.signal(signal.SIGHUP, _terminate)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--impl", choices=P.IMPLS)
    parser.add_argument("--model", choices=P.MODELS, default="gpt2")
    parser.add_argument("--machine", default=None, help="results folder name (default: slug of the GPU name)")
    parser.add_argument("--only", nargs="+", default=None, metavar="GLOB",
                        help="run only trials matching these globs (re-runs them even if done)")
    parser.add_argument("--force", action="store_true", help="re-run every trial, also those that passed")
    parser.add_argument("--retry-failed", action="store_true", help="re-run trials that failed earlier")
    parser.add_argument("--same-commit", action="store_true",
                        help="earlier trials count only if this clean commit ran them (rented GPUs)")
    parser.add_argument("--quick", action="store_true", help="skip slow trials (forced Inductor autotuning, the Stage 6 ablation)")
    parser.add_argument("--summarize-only", action="store_true", help="only rebuild <impl>.json/.md from raw outputs")
    parser.add_argument("--profile", choices=P.PROFILES, default="full",
                        help="full: every configuration and analysis; short: best configurations only")
    parser.add_argument("--list", action="store_true", help="print the trials and exit")
    args = parser.parse_args()

    if args.list:
        for impl in ([args.impl] if args.impl else P.impls(args.model)):
            for t in P.trials(impl, args.model, args.profile):
                print(f"{impl:<9} {t.id:<28} {'(slow) ' if t.slow else ''}{t.script} {' '.join(t.args)}"
                      + (f"  XLA_FLAGS={t.xla_flags}" if t.xla_flags else ""))
        return 0
    if not args.impl:
        parser.error("--impl is required")
    if args.impl not in P.impls(args.model):
        parser.error(f"{args.impl} is not measured for {args.model}: {', '.join(P.impls(args.model))}")

    slug = args.machine or P.machine_slug()
    mdir = P.model_dir(slug, args.model)
    raw = mdir / "raw" / args.impl
    log_dir = raw / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (P.machine_dir(slug) / "machine.json").write_text(json.dumps(
        {"slug": slug, "dtype": precision.NAME, "profile": args.profile, **P.machine_info()}, indent=2))

    status_file = raw / "trials.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    failed = []
    head = P.git_state() if args.same_commit else None
    covered = []
    if not args.summarize_only:
        shutil.rmtree(P.CACHE_DIR, ignore_errors=True)   # compiler scratch files from earlier runs
        todo = P.trials(args.impl, args.model, args.profile)
        for i, t in enumerate(todo, 1):
            selected = args.only is None or any(fnmatch.fnmatch(t.id, g) for g in args.only)
            if not selected:
                continue
            if t.slow and args.quick:
                print(f"[{i}/{len(todo)}] {t.id}: skipped (--quick)")
                continue
            covered.append(t.id)
            prev = status.get(t.id, {}).get("status") if counts(status.get(t.id), head) else None
            if prev and not args.force and args.only is None:
                if prev == "ok" and (raw / t.output).exists():
                    print(f"[{i}/{len(todo)}] {t.id}: done earlier, skipped")
                    continue
                if prev != "ok" and not args.retry_failed:
                    print(f"[{i}/{len(todo)}] {t.id}: failed earlier, skipped (--retry-failed to re-run)")
                    failed.append(t.id)
                    continue
            print(f"[{i}/{len(todo)}] {t.id} ...", end=" ", flush=True)
            (raw / t.output).unlink(missing_ok=True)
            result, seconds = run_trial(t, raw, log_dir)
            print(f"{result} ({seconds:.0f} s)", flush=True)
            status[t.id] = {"status": result, "seconds": round(seconds, 1), "finished": P.now(),
                            "git": P.git_state(), "command": " ".join(t.command(raw)).replace(str(P.ROOT) + "/", ""),
                            "xla_flags": t.xla_flags}
            if result != "ok":
                failed.append(t.id)
            status_file.write_text(json.dumps(status, indent=2))

    if head is not None and not args.summarize_only:
        stale = [i for i in covered if not counts(status.get(i), head)]
        (raw / "run.json").write_text(json.dumps(
            {"commit": head["commit"], "dirty": head["dirty"], "profile": args.profile, "finished": P.now(),
             "trials": {i: status.get(i, {}).get("status") for i in covered}, "stale": stale}, indent=2))
        if stale:
            print(f"ERROR: trials without a result of this commit: {', '.join(stale)}")
            failed += [i for i in stale if i not in failed]
    summary = P.summarize(args.impl, mdir, args.model)
    (mdir / f"{args.impl}.json").write_text(json.dumps(summary, indent=2))
    (mdir / f"{args.impl}.md").write_text(P.impl_markdown(summary))
    print(f"wrote {mdir / args.impl}.json and .md")
    if failed:
        print(f"failed trials: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
