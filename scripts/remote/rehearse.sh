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
# .remote-gcp and results of an earlier rehearsal are not there), so the checkout here is not touched. The
# committed results of this machine stay in the clone, exactly as a paid run ships the committed results of an
# earlier H100 session: the run must measure every trial again (collect.py --same-commit), and check_fresh.py
# proves it did. Passing means: every step of the driver exited 0, every trial of the run was recorded by this
# commit (none skipped as done from older results), at least one passed, and the container is gone afterwards.
# No stamp with REHEARSAL_MAMBA_CACHE=1 (a cached rehearsal does not prove the downloads).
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

# check_trials CLONE SLUG MODELS IMPLS: every trial of MODELS x IMPLS was measured by the clone's commit
# (check_fresh.py: none skipped as done from older results) and at least one passed
check_trials() {
    # shellcheck disable=SC2086  # MODELS, IMPLS: word lists
    (cd "$1" && python3 scripts/3_pipeline/check_fresh.py "results/$2" --models $3 --impls $4) || return 1
    python3 - "$1" "$2" <<'PY'
import json, subprocess, sys
from pathlib import Path
clone, slug = Path(sys.argv[1]), sys.argv[2]
head = subprocess.check_output(["git", "-C", clone, "rev-parse", "--short", "HEAD"], text=True).strip()
ok = sum(1 for f in (clone / "results" / slug).rglob("run.json")
         for t, st in json.loads(f.read_text())["trials"].items() if st == "ok")
print(f"trials: {ok} ok for {head}")
sys.exit(0 if ok else "no ok trial for this commit")
PY
}

stamp() {  # stamp KEY: record a passed rehearsal
    [[ ${REHEARSAL_MAMBA_CACHE:-0} == 1 ]] && { log "passed, but REHEARSAL_MAMBA_CACHE=1: no stamp (the downloads were not rehearsed)"; return 0; }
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
    local models=${MODELS:-gpt2} impls=${IMPLS:-eager own} rc=0
    TARGET=docker VM_NAME=fusion-lab-rehearsal DTYPE=${DTYPE:-bf16} \
        MODELS=$models IMPLS=$impls DOCKER_RUN_ARGS="$(cache_args)" \
        "$clone/scripts/remote/gcp_h100.sh" all || rc=$?
    ((rc == 0)) || die "gcp_h100.sh all exited $rc"
    check_trials "$clone" "$slug" "$models" "$impls" || die "results"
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
