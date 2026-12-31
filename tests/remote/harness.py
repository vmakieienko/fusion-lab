"""Run the remote-session shell scripts against stubbed gcloud/ssh/... in a throwaway git repository.

The scripts under test are copied from this checkout (or from $SCRIPTS_SRC, e.g. an older commit unpacked with
`git archive`, to show a test fails on the old behaviour) into a fresh repository with one commit, so the
clean-tree and stamp logic sees exactly what it would see in a real checkout.
"""
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STUB = HERE / "stub.py"


def git(cwd, *a):
    return subprocess.run(["git", "-C", str(cwd), *a], capture_output=True, text=True, check=True).stdout.strip()


def make_repo(dst: Path, files: list[str], src: Path | None = None) -> Path:
    src = Path(os.environ.get("SCRIPTS_SRC", src or REPO))
    dst.mkdir(parents=True)
    for f in files:
        p = src / f
        if not p.exists():
            continue
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        if p.is_dir():
            shutil.copytree(p, dst / f)
        else:
            shutil.copy2(p, dst / f)
    (dst / ".gitignore").write_text(".remote-gcp*\nbuild/\n")
    for c in (["init", "-q", "-b", "main"], ["add", "-A"],
              ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "test"]):
        git(dst, *c)
    return dst


class Stubs:
    """STUB_BIN with wrappers for the given command names; rules and calls in STUB_DIR."""

    def __init__(self, root: Path, names=("gcloud",)):
        self.dir = root / "stub"
        self.bin = root / "stubbin"
        self.dir.mkdir(parents=True)
        self.bin.mkdir(parents=True)
        self.rules = []
        for n in names:
            self.add_bin(n)

    def add_bin(self, n):
        w = self.bin / n
        w.write_text(f'#!/bin/sh\nSTUB_NAME={n} exec python3 {STUB} "$@"\n')
        w.chmod(0o755)

    def set(self, rules):
        self.rules = rules
        (self.dir / "rules.json").write_text(json.dumps(rules))

    def calls(self, name=None, match=None):
        f = self.dir / "calls.jsonl"
        out = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
        import re
        return [c for c in out if (name is None or c["name"] == name) and (match is None or re.search(match, c["line"], re.S))]

    def env(self, extra=None):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("REHEARSAL_", "STUB_"))}
        for k in ("ZONE", "TARGET", "VM_NAME", "FRESH", "MODELS", "IMPLS", "PAID_REPOS", "SKIP_REHEARSAL", "CPU_ONLY",
                  "KIT", "FUSION", "MAX_RUN", "IMAGE_SOURCE", "REGIONS"):
            e.pop(k, None)
        e.update(PATH=f"{self.bin}:{os.environ['PATH']}", STUB_DIR=str(self.dir))
        e.update(extra or {})
        return e


def run(cmd, env, timeout=120, cwd=None):
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    return p.returncode, p.stdout, p.stderr, time.time() - t0


def start(cmd, env, cwd=None):
    return subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True, cwd=cwd)


def interrupt(p, sig=signal.SIGINT, timeout=60):
    os.killpg(p.pid, sig)
    out, err = p.communicate(timeout=timeout)
    return p.returncode, out, err


def wait_for(pred, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.2)
    return False
