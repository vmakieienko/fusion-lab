#!/usr/bin/env python3
"""A rule-driven stand-in for a command (gcloud, ssh, nvidia-smi, ...) in the shell-script tests.

Installed as STUB_BIN/<name> (a wrapper that runs this file with STUB_NAME=<name>). Every call is appended to
$STUB_DIR/calls.jsonl as {"name", "args", "line"}. The answer comes from the first rule in $STUB_DIR/rules.json
whose "name" (default: any) and "match" (regex searched in the space-joined arguments, backslashes removed) fit, and that is still
active:
  "after":  regex: only once an earlier call (any name) matched it
  "times":  only the first N times this rule fired
Answer fields: "out" (stdout), "err" (stderr), "rc" (exit status, default 0), "sleep" (seconds, before answering),
"stdin": true (read and discard stdin), "sh": a shell command run first with the stub's arguments as "$@" (e.g.
to create the file a `get` would fetch). No rule: exit 0, no output.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

d = Path(os.environ["STUB_DIR"])
name = os.environ.get("STUB_NAME", Path(sys.argv[0]).name)
# matched without backslashes: commands arrive quoted by printf %q (spaces as "\ ")
line = " ".join(sys.argv[1:]).replace("\\", "")
calls = d / "calls.jsonl"
prev = [json.loads(x) for x in calls.read_text().splitlines()] if calls.exists() else []
with calls.open("a") as f:
    f.write(json.dumps({"name": name, "args": sys.argv[1:], "line": line}) + "\n")
fired_file = d / "fired.json"
fired = json.loads(fired_file.read_text()) if fired_file.exists() else {}
rules = json.loads((d / "rules.json").read_text()) if (d / "rules.json").exists() else []
for i, r in enumerate(rules):
    if r.get("name", name) != name or not re.search(r.get("match", ""), line, re.S):
        continue
    if "after" in r and not any(re.search(r["after"], p["line"], re.S) for p in prev):
        continue
    if "times" in r and fired.get(str(i), 0) >= r["times"]:
        continue
    fired[str(i)] = fired.get(str(i), 0) + 1
    fired_file.write_text(json.dumps(fired))
    if r.get("stdin"):
        sys.stdin.read()
    if r.get("sh"):
        import subprocess
        subprocess.run(["sh", "-c", r["sh"], name, *sys.argv[1:]], check=False)
    if r.get("sleep"):
        time.sleep(r["sleep"])
    sys.stdout.write(r.get("out", ""))
    sys.stderr.write(r.get("err", ""))
    sys.exit(r.get("rc", 0))
sys.exit(0)
