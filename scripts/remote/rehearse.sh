#!/usr/bin/env bash
# Rehearse a rented-GPU session locally and for free before paying for one: the same driver, the same
# shipping, setup, runs and fetching, against a container that stands in for the VM
# (scripts/remote/docker_vm.sh) on the local GPU. A paid `gcp_h100.sh up` refuses to start until a
# rehearsal passed for the code it ships and the image it boots.
#
#   scripts/remote/rehearse.sh        rehearse fusion-lab's `gcp_h100.sh all` (bf16, a short run)
#   scripts/remote/rehearse.sh key    print the stamp name a pass writes
#
# It runs on a fresh clone of the committed HEAD in $REHEARSAL_SCRATCH (git-ignored state such as
# .remote-gcp, results of an earlier rehearsal and the local results/<machine> are not there), so the
# checkout here is not touched. FRESH=1, so the committed results of this machine must not be reused.
# Passing means: every step of the driver exited 0, the pipeline wrote trials for this commit, and
# the container is gone afterwards.
#
# Settings: MODELS (default gpt2), IMPLS (default "eager own"), DTYPE (default bf16, as on the H100).
# The uv package cache is kept between rehearsals (downloads only; every install still runs from
# scratch in the container). The micromamba package cache (the CUDA toolchain of
# volta-proved-kernels) is NOT mounted unless REHEARSAL_MAMBA_CACHE=1: the CUDA install must be
# rehearsed through the real downloads, as on the VM (session 3's install failed there after a
# rehearsal that had every package cached).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SCRATCH=${REHEARSAL_SCRATCH:-$HOME/tools/scratch/rehearsal}
REHEARSAL_DIR=${REHEARSAL_DIR:-$HOME/.cache/fusion-lab-rehearsal}
log() { printf '\033[1m[rehearse]\033[0m %s\n' "$*" >&2; }
die() { log "FAILED: $*"; exit 1; }

image_name() { "$ROOT/scripts/remote/gcp_h100.sh" image | cut -d' ' -f2; }
key() { "$ROOT/scripts/remote/gcp_h100.sh" rehearsal-key "$(image_name)"; }

# docker run arguments shared by every rehearsal: download caches, mounted where the VM keeps them
cache_args() {
    mkdir -p "$SCRATCH/cache/uv"
    echo -n "-v $SCRATCH/cache/uv:/home/$USER/.cache/uv"
    if [[ ${REHEARSAL_MAMBA_CACHE:-0} == 1 ]]; then
        mkdir -p "$SCRATCH/cache/mamba-pkgs"
        echo -n " -v $SCRATCH/cache/mamba-pkgs:/home/$USER/tools/mamba/pkgs"
    fi
    echo
}

clone() {  # clone REPO DEST: a fresh clone of REPO's committed HEAD
    rm -rf "$2"
    git clone -q "$1" "$2"
    git -C "$2" -c advice.detachedHead=false checkout -q --detach "$(git -C "$1" rev-parse HEAD)"
}

# check_trials CLONE SLUG: the pipeline wrote ok trials for the clone's commit
check_trials() {
    python3 - "$1" "$2" <<'PY'
import json, subprocess, sys
from pathlib import Path
clone, slug = Path(sys.argv[1]), sys.argv[2]
head = subprocess.check_output(["git", "-C", clone, "rev-parse", "HEAD"], text=True).strip()
files = list((clone / "results" / slug).rglob("trials.json"))
if not files:
    sys.exit(f"no results/{slug}/**/trials.json came back")
ok = bad = 0
for f in files:
    data = json.loads(f.read_text())
    for t in (data.values() if isinstance(data, dict) else data):
        if not isinstance(t, dict):
            continue
        commit = str((t.get("git") or {}).get("commit", ""))
        if t.get("status") == "ok" and commit and head.startswith(commit):
            ok += 1
        else:
            bad += 1
print(f"trials: {ok} ok for {head[:7]}, {bad} other, in {len(files)} files")
sys.exit(0 if ok else "no ok trial for this commit")
PY
}

stamp() {  # stamp KEY: record a passed rehearsal
    mkdir -p "$REHEARSAL_DIR"
    date -Is > "$REHEARSAL_DIR/$1.ok"
    log "passed: $REHEARSAL_DIR/$1.ok"
}

main() {
    local k clone=$SCRATCH/fusion-lab
    k=$(key)
    log "rehearsing $k"
    clone "$ROOT" "$clone"
    local slug=gtx-1660-ti
    [[ ${DTYPE:-bf16} == bf16 ]] && slug+=-bf16
    rm -rf "$clone/results/$slug" "$clone/docs/report/$slug"    # as if no results were here yet
    TARGET=docker VM_NAME=fusion-lab-rehearsal FRESH=1 DTYPE=${DTYPE:-bf16} \
        MODELS=${MODELS:-gpt2} IMPLS=${IMPLS:-eager own} DOCKER_RUN_ARGS="$(cache_args)" \
        "$clone/scripts/remote/gcp_h100.sh" all || die "gcp_h100.sh all exited $?"
    check_trials "$clone" "$slug" || die "results"
    docker inspect fusion-lab-rehearsal >/dev/null 2>&1 && die "the container was not removed"
    stamp "$k"
}

# Sourced by other repositories' rehearsals for clone, cache_args, stamp, check_trials.
[[ ${BASH_SOURCE[0]} != "$0" ]] && return 0
case ${1:-run} in
    run) main ;;
    key) key ;;
    *) sed -n '2,10p' "$0"; exit 2 ;;
esac
