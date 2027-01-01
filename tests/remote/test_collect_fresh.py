"""collect.py --same-commit and check_fresh.py: a rented-GPU run measures every trial itself (H100 session 2
skipped every trial as "done" from the committed results of session 1)."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


collect = load("collect", "scripts/3_pipeline/collect.py")
fresh = load("check_fresh", "scripts/3_pipeline/check_fresh.py")
HEAD = {"commit": "abc1234", "dirty": False}


def rec(commit, status="ok", dirty=False):
    return {"status": status, "git": {"commit": commit, "dirty": dirty}}


def test_same_commit_only_counts_this_clean_commit():
    assert collect.counts(rec("abc1234"), HEAD)
    assert not collect.counts(rec("0ld0ld0"), HEAD)                # committed results of an earlier session
    assert not collect.counts(rec("abc1234", dirty=True), HEAD)
    assert not collect.counts(rec("abc1234"), {"commit": "abc1234", "dirty": True})
    assert not collect.counts(None, HEAD)
    assert collect.counts(rec("0ld0ld0"), None)                    # local default: resume across commits
    assert collect.counts(rec("abc1234", "failed (exit 1)"), HEAD)  # a failure of this commit stays skipped


def write(raw, trials, run):
    raw.mkdir(parents=True)
    (raw / "trials.json").write_text(json.dumps(trials))
    if run is not None:
        (raw / "run.json").write_text(json.dumps(run))


def test_check_fresh_catches_a_stale_trial(tmp_path):
    m = tmp_path / "m"
    write(m / "gpt2/raw/eager", {"accuracy": rec("abc1234"), "bench_x": rec("0ld0ld0")},
          {"commit": "abc1234", "dirty": False, "trials": {"accuracy": "ok", "bench_x": "ok"}, "stale": []})
    bad, n = fresh.problems(m, ["gpt2"], ["eager"], "abc1234")
    assert n == 2 and len(bad) == 1 and "bench_x" in bad[0]


def test_check_fresh_needs_run_json_of_this_commit(tmp_path):
    m = tmp_path / "m"
    write(m / "gpt2/raw/eager", {"accuracy": rec("0ld0ld0")}, None)
    assert fresh.problems(m, ["gpt2"], ["eager"], "abc1234")[0]
    write(m / "gpt2/raw/own", {"accuracy": rec("abc1234")},
          {"commit": "0ld0ld0", "dirty": False, "trials": {"accuracy": "ok"}})
    bad, _ = fresh.problems(m, ["gpt2"], ["own"], "abc1234")
    assert bad and "run.json of commit 0ld0ld0" in bad[0]


def test_check_fresh_passes_a_fresh_run(tmp_path):
    m = tmp_path / "m"
    write(m / "gpt2/raw/eager", {"accuracy": rec("abc1234"), "bench_x": rec("abc1234", "failed (exit 1)")},
          {"commit": "abc1234", "dirty": False, "trials": {"accuracy": "ok", "bench_x": "failed"}, "stale": []})
    assert fresh.problems(m, ["gpt2"], ["eager", "xla"], "abc1234") == ([], 2)


def test_trial_timeout_kills_the_process_group(tmp_path):
    import time
    log = (tmp_path / "log").open("w")
    t0 = time.time()
    rc = collect.run_logged(["bash", "-c", "sleep 30 & sleep 30; wait"], log, {"PATH": "/usr/bin:/bin"}, 1)
    assert rc == "timeout" and time.time() - t0 < 10


def test_summary_ignores_outputs_of_trials_that_are_not_ok(tmp_path):
    """An output left from an earlier run of a trial that failed this time is not a result."""
    P = collect.P
    mdir = tmp_path / "m" / "gpt2"
    raw = mdir / "raw" / "eager"
    raw.mkdir(parents=True)
    acc = {"batch": 1, "seq": 8, "tol": 1e-3, "results": []}
    (raw / "accuracy.json").write_text(json.dumps(acc))
    (raw / "trials.json").write_text(json.dumps({"accuracy": {"status": "failed (exit 1)"}}))
    assert P.summarize("eager", mdir)["accuracy"] is None
    (raw / "trials.json").write_text(json.dumps({"accuracy": {"status": "ok"}}))
    assert P.summarize("eager", mdir)["accuracy"] == acc
