#!/usr/bin/env bash
# Run the pipeline on a rented H100: a Google Cloud Flex-start or Spot VM (a3-highgpu-1g, 1x H100 80GB).
#
#   scripts/remote/gcp_h100.sh [all]   create VM, set up, run the pipeline, fetch results, delete VM
#   scripts/remote/gcp_h100.sh up      create the VM and set it up (driver check, uv, ncu access)
#   scripts/remote/gcp_h100.sh run     ship the committed code, run the pipeline step by step,
#                                      fetching results after every step
#   scripts/remote/gcp_h100.sh exec -- CMD...   ship the code and run one command in the repo
#   scripts/remote/gcp_h100.sh fetch   copy results/<machine>/ and docs/report/<machine>/ back
#   scripts/remote/gcp_h100.sh ssh     open a shell on the VM
#   scripts/remote/gcp_h100.sh down    delete the VM
#   scripts/remote/gcp_h100.sh status  show the VM, if any
#   scripts/remote/gcp_h100.sh prices  hourly list prices per zone (scripts/remote/gcp_prices.py)
#
# What gets shipped: the committed HEAD (as a git bundle, so the pipeline records the commit),
# the local results/<machine>/ folder, if there is one, and the prebuilt ThunderKittens library
# build/tk/ (scripts/7_thunderkittens/build_tk.py cross-compiles it for sm_90a without an H100).
# On the VM, `build_tk.py --ensure` keeps that build if it loads there (glibc, driver) and
# otherwise rebuilds it with the VM's nvcc (~1 min). Uncommitted changes are NOT shipped.
#
# What a run measures: PROFILE=short (default) runs, per model and implementation, only the best
# configuration (all optimizations, TunableOp for PyTorch's matmuls) at 1x128 and 4x512, accuracy,
# one ncu block profile and the model timeline; DTYPE=bf16 (default) on tensor cores. Inductor,
# XLA and TunableOp can't be precompiled here: they autotune on the GPU they run on, and the
# compile times are part of the measurement (cold caches).
# Shipping existing results makes runs resumable: collect.py skips finished trials, so after a
# Spot preemption just run the script again (failed trials stay skipped unless RETRY_FAILED=1).
#
# Safety against forgotten VMs: the VM is created with a maximum run duration (MAX_RUN) after
# which Google deletes it, and `all` deletes it on exit, also on error or Ctrl-C.
#
# Prerequisites (local): gcloud installed and logged in (`gcloud auth login`), a default project
# (`gcloud config set project <id>`), quota PREEMPTIBLE_NVIDIA_H100_GPUS >= 1 in one of REGIONS
# and GPUS_ALL_REGIONS >= 1.
#
# Settings, as environment variables:
#   REGIONS        regions to try, in order. Default: every zone under PRICE_REGIONS, cheapest Spot
#                  price first (needs the Cloud Billing API, see gcp_prices.py); if prices are not
#                  available: europe-north1 europe-west8 europe-west4 europe-west1
#   PRICE_REGIONS  region prefix for the price-ordered default (default: europe-)
#   ZONE           use exactly this zone, skip the search
#   PROVISIONING   flex (default) | spot. flex: Flex-start (Dynamic Workload Scheduler), cheaper
#                  than Spot here and not preempted; the request waits up to FLEX_WAIT (default
#                  30m) for capacity. Both use the PREEMPTIBLE_NVIDIA_H100_GPUS quota.
#   VM_NAME        VM name (default: fusion-lab-h100)
#   MAX_RUN        maximum lifetime before Google deletes the VM (default: 4h)
#   DISK_GB        boot disk size (default: 200)
#   IMAGE_FAMILY   image family in IMAGE_PROJECT (default: newest Deep Learning VM
#                  "common-cu12x-ubuntu-2x04..." family with the NVIDIA driver and CUDA toolkit)
#   IMAGE_PROJECT  default: deeplearning-platform-release
#   MODELS         models for `run` (default: all models of the pipeline)
#   PROFILE        short (default) | full: collect.py --profile (full: every configuration, hours)
#   DTYPE          bf16 (default) | fp32: FUSION_LAB_DTYPE; results go to results/<gpu>[-bf16]/
#   QUICK=1        pass --quick to collect.py (skip forced Inductor autotuning; full profile)
#   FRESH=1        ignore the committed results/<machine> on the VM: a new run from scratch. Move the
#                  local results/<machine> aside first; on a resume it holds the run's partial results.
#   RETRY_FAILED=1 pass --retry-failed to collect.py: re-run trials that failed in an earlier run
#                  (by default they are skipped; interrupted trials always run again)

set -euo pipefail
shopt -s inherit_errexit

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
REGIONS_GIVEN=${REGIONS:+1}
REGIONS=${REGIONS:-"europe-north1 europe-west8 europe-west4 europe-west1"}
PRICE_REGIONS=${PRICE_REGIONS:-europe-}
VM_NAME=${VM_NAME:-fusion-lab-h100}
MAX_RUN=${MAX_RUN:-4h}
DISK_GB=${DISK_GB:-200}
IMAGE_PROJECT=${IMAGE_PROJECT:-deeplearning-platform-release}
MACHINE_TYPE=a3-highgpu-1g
STATE="$ROOT/.remote-gcp"          # remembers the zone of the current VM (git-ignored)
REMOTE_DIR=fusion-lab
PROVISIONING=${PROVISIONING:-flex}
FLEX_WAIT=${FLEX_WAIT:-30m}
PROFILE=${PROFILE:-short}
DTYPE=${DTYPE:-bf16}

log() { printf '\033[1m[gcp_h100]\033[0m %s\n' "$*" >&2; }
die() { log "error: $*"; exit 1; }

zone() {
    [[ -n ${ZONE:-} ]] && { echo "$ZONE"; return; }
    [[ -f $STATE ]] && { cat "$STATE"; return; }
    die "no VM known; run '$0 up' first (or set ZONE)"
}

rssh() {  # rssh CMD: run CMD on the VM in a login shell
    gcloud compute ssh "$VM_NAME" --zone "$(zone)" --quiet \
        --ssh-flag=-oServerAliveInterval=30 --ssh-flag=-oServerAliveCountMax=10 \
        --command "bash -lc $(printf '%q' "export PATH=\$HOME/.local/bin:/usr/local/cuda/bin:\$PATH; $1")"
}

wait_ssh() {
    log "waiting for SSH"
    for _ in $(seq 60); do
        rssh true >/dev/null 2>&1 && return 0
        sleep 10
    done
    die "VM not reachable over SSH after 10 minutes"
}

image_family() {
    [[ -n ${IMAGE_FAMILY:-} ]] && { echo "$IMAGE_FAMILY"; return; }
    local fam
    # Ubuntu 24.04 first: a ThunderKittens library built on a newer host needs its glibc (2.38+).
    for os_re in 2404 2204; do
        fam=$(gcloud compute images list --project "$IMAGE_PROJECT" --no-standard-images \
                --filter="family~^common-cu1[2-9][0-9]+-ubuntu-$os_re" \
                --sort-by=~creationTimestamp --limit=1 --format="value(family)")
        [[ -n $fam ]] && break
    done
    [[ -n $fam ]] || die "no Deep Learning VM image family found; set IMAGE_FAMILY"
    echo "$fam"
}

cmd_up() {
    local project fam zones z
    project=$(gcloud config get-value project 2>/dev/null)
    [[ -n $project ]] || die "no default project: gcloud config set project <id>"
    fam=$(image_family)
    local prov
    case $PROVISIONING in
        spot) prov=(--provisioning-model SPOT --instance-termination-action DELETE) ;;
        flex) prov=(--provisioning-model FLEX_START --instance-termination-action DELETE
                    --reservation-affinity none --request-valid-for-duration "$FLEX_WAIT") ;;
        *) die "PROVISIONING must be flex or spot" ;;
    esac
    log "project $project, image $IMAGE_PROJECT/$fam, $PROVISIONING, max run $MAX_RUN"

    if [[ -n ${ZONE:-} ]]; then
        zones=$ZONE
    elif [[ -z $REGIONS_GIVEN ]] && zones=$(python3 "$ROOT/scripts/remote/gcp_prices.py" \
            --machine-type "$MACHINE_TYPE" --regions "$PRICE_REGIONS" --zones 2>/dev/null) && [[ -n $zones ]]; then
        log "zones, cheapest Spot first: $(echo $zones) (details: $0 prices --regions $PRICE_REGIONS)"
    else
        [[ -n $REGIONS_GIVEN ]] || log "no prices available (Cloud Billing API?), using REGIONS order"
        zones=""
        for r in $REGIONS; do
            zones+=" $(gcloud compute machine-types list --filter="name=$MACHINE_TYPE AND zone~^$r-" \
                        --format="value(zone)" | tr '\n' ' ')"
        done
    fi
    [[ -n ${zones// /} ]] || die "$MACHINE_TYPE is not offered in: $REGIONS"

    local created=""
    for z in $zones; do
        log "trying $z"
        if gcloud compute instances create "$VM_NAME" --zone "$z" \
            --machine-type "$MACHINE_TYPE" \
            "${prov[@]}" \
            --max-run-duration "$MAX_RUN" \
            --maintenance-policy TERMINATE \
            --image-family "$fam" --image-project "$IMAGE_PROJECT" \
            --boot-disk-size "${DISK_GB}GB" --boot-disk-type pd-balanced \
            --network-interface=network=default,nic-type=GVNIC \
            --metadata install-nvidia-driver=True \
            --labels purpose=fusion-lab; then
            echo "$z" >"$STATE"
            created=$z
            break
        fi
        log "no capacity or no quota in $z"
        # A Flex-start request can outlive gcloud's wait and still be granted later: withdraw it,
        # or it would become a second, untracked VM.
        gcloud compute instances delete "$VM_NAME" --zone "$z" --quiet >/dev/null 2>&1 || true
    done
    [[ -n $created ]] || die "could not create the VM in any zone"
    log "created $VM_NAME in $created"

    wait_ssh
    setup
}

setup() {
    log "setting up the VM"
    # The Deep Learning VM may still be installing the driver on first boot.
    rssh 'for i in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done; nvidia-smi'
    rssh 'command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh'
    # gcc and Python's headers: Triton (Inductor) compiles a small C module against Python.h.
    rssh 'command -v gcc >/dev/null && [ -f /usr/include/python3.12/Python.h ] ||
          (sudo apt-get update -q && sudo DEBIAN_FRONTEND=noninteractive apt-get install -yq build-essential python3-dev)'

    # Nsight Compute needs the GPU performance counters, which the driver restricts to root by
    # default. Open them to all users; this needs a driver reload, or a reboot if that fails.
    if ! rssh 'grep -q "RmProfilingAdminOnly: 0" /proc/driver/nvidia/params'; then
        log "opening GPU performance counters to non-root users"
        rssh 'echo "options nvidia NVreg_RestrictProfilingToAdminUsers=0" | sudo tee /etc/modprobe.d/nvidia-profiling.conf >/dev/null'
        if ! rssh 'sudo systemctl stop nvidia-persistenced 2>/dev/null; sudo modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia && sudo modprobe nvidia && sudo modprobe nvidia_uvm'; then
            log "driver reload failed, rebooting"
            rssh 'sudo reboot' || true
            sleep 30
            wait_ssh
        fi
        rssh 'grep -q "RmProfilingAdminOnly: 0" /proc/driver/nvidia/params' \
            || log "warning: performance counters still restricted; ncu_* trials will fail"
    fi
    rssh 'ncu=$(command -v ncu || ls /usr/local/cuda/bin/ncu 2>/dev/null || true);
          [[ -n $ncu ]] && echo "ncu: $ncu" || echo "warning: ncu not found; ncu_* trials will fail";
          nvcc --version 2>/dev/null | tail -1 || echo "warning: nvcc not found"'
}

machine_slug() {  # slug of the remote GPU, as the pipeline computes it
    local slug
    slug=$(rssh "cd $REMOTE_DIR && FUSION_LAB_DTYPE=$DTYPE uv run --quiet python -c 'from fusion_lab import pipeline as P; print(P.machine_slug())'" | tail -1)
    [[ $slug =~ ^[a-z0-9-]+$ ]] || die "could not determine the remote machine name (got '$slug')"
    echo "$slug"
}

ship() {
    [[ -z $(git -C "$ROOT" status --porcelain -- fusion_lab scripts pyproject.toml uv.lock) ]] \
        || log "warning: uncommitted changes in fusion_lab/, scripts/ or the lock file are not shipped"
    local tmp; tmp=$(mktemp -d)
    local branch; branch=$(git -C "$ROOT" branch --show-current)
    git -C "$ROOT" bundle create "$tmp/repo.bundle" HEAD ${branch:+"$branch"} >/dev/null 2>&1 \
        || die "git bundle failed (a shallow clone? run: git fetch --unshallow)"
    log "shipping $(git -C "$ROOT" rev-parse --short HEAD) and local results"
    gcloud compute scp --zone "$(zone)" --quiet "$tmp/repo.bundle" "$VM_NAME:repo.bundle"
    rm -rf "$tmp"
    rssh "set -e; rm -rf $REMOTE_DIR.new; git clone -q repo.bundle $REMOTE_DIR.new;
          if [ -d $REMOTE_DIR/results ]; then cp -a $REMOTE_DIR/results/. $REMOTE_DIR.new/results/; fi;
          rm -rf $REMOTE_DIR; mv $REMOTE_DIR.new $REMOTE_DIR;
          cd $REMOTE_DIR && uv sync --quiet"
    # The prebuilt ThunderKittens library, if any; the VM keeps it if it loads there, else rebuilds.
    if [[ -f $ROOT/build/tk/libfl_tk_sm90a.so ]]; then
        log "shipping build/tk ($(python3 -c "import json; print(json.load(open('$ROOT/build/tk/build.json'))['nvcc'])" 2>/dev/null))"
        tar -C "$ROOT" -czf - build/tk \
            | gcloud compute ssh "$VM_NAME" --zone "$(zone)" --quiet --command "tar -C $REMOTE_DIR -xzf -"
    fi
    rssh "$(remote_env) cd $REMOTE_DIR && uv run scripts/7_thunderkittens/build_tk.py --ensure" >&2 \
        || log "warning: no usable ThunderKittens library; own_tk trials will fail"
    # Results collected here before (e.g. before a preemption) go back, so finished trials are skipped.
    local slug; slug=$(machine_slug)
    # FRESH=1: drop the committed results/<machine> from the VM's copy, so only results shipped from
    # here count (none on a fresh start; a preempted run's partial results on a resume).
    if [[ ${FRESH:-0} == 1 ]]; then
        log "FRESH=1: committed results/$slug removed on the VM"
        rssh "rm -rf $REMOTE_DIR/results/$slug $REMOTE_DIR/docs/report/$slug"
    fi
    if [[ -d $ROOT/results/$slug ]]; then
        tar -C "$ROOT" -czf - "results/$slug" \
            | gcloud compute ssh "$VM_NAME" --zone "$(zone)" --quiet --command "tar -C $REMOTE_DIR -xzf -"
    fi
    echo "$slug"
}

cmd_fetch() {
    local slug=${1:-}
    [[ -n $slug ]] || slug=$(machine_slug)
    [[ $slug =~ ^[a-z0-9-]+$ ]] || die "bad machine name '$slug'"
    log "fetching results/$slug and docs/report/$slug"
    gcloud compute ssh "$VM_NAME" --zone "$(zone)" --quiet \
        --command "cd $REMOTE_DIR && d=\$(ls -d results/$slug docs/report/$slug 2>/dev/null); tar -czf - \${d:--T /dev/null}" \
        | tar -C "$ROOT" -xzf -
}

remote_env() {  # environment for pipeline commands on the VM
    echo "export FUSION_LAB_DTYPE=$DTYPE;"' export PATH=$PATH:/usr/local/cuda/bin; export NCU=$(command -v ncu || true); [ -n "$NCU" ] || unset NCU;'
}

cmd_run() {
    local slug models quick=() failed=0
    slug=$(ship | tail -1)
    [[ -n $slug ]] || die "shipping the code failed"
    [[ ${QUICK:-0} == 1 ]] && quick=(--quick)
    quick+=(--profile "$PROFILE")
    [[ ${RETRY_FAILED:-0} == 1 ]] && quick+=(--retry-failed)
    # Fail fast on the kernels nothing else has run yet: correctness of every TK GEMM and attention layout.
    log "ThunderKittens preflight (check_tk.py --no-bench)"
    rssh "$(remote_env) cd $REMOTE_DIR && uv run scripts/7_thunderkittens/check_tk.py --no-bench" \
        || log "warning: ThunderKittens check failed; own_tk results will be marked failed"
    models=${MODELS:-$(rssh "cd $REMOTE_DIR && uv run --quiet python -c 'from fusion_lab import pipeline as P; print(*P.MODELS)'" | tail -1)}
    log "machine $slug, models: $models"
    for model in $models; do
        local impls
        impls=$(rssh "cd $REMOTE_DIR && uv run --quiet python -c 'from fusion_lab import pipeline as P; print(*P.impls(\"$model\"))'" | tail -1)
        for impl in $impls; do
            log "collect: $model / $impl ($PROFILE, $DTYPE)"
            rssh "$(remote_env) cd $REMOTE_DIR && uv run scripts/3_pipeline/collect.py --model $model --impl $impl ${quick[*]}" \
                || { failed=1; log "some $model/$impl trials failed (recorded in trials.json)"; }
            cmd_fetch "$slug"
        done
    done
    log "report"
    rssh "$(remote_env) cd $REMOTE_DIR && uv run scripts/3_pipeline/report.py --collect none" || failed=1
    cmd_fetch "$slug"
    log "done: results/$slug, docs/report/$slug"
    return $failed
}

cmd_exec() {
    [[ $# -gt 0 ]] || die "usage: $0 exec -- CMD..."
    local slug; slug=$(ship | tail -1)
    [[ -n $slug ]] || die "shipping the code failed"
    rssh "$(remote_env) cd $REMOTE_DIR && $*"
    cmd_fetch "$slug"
}

cmd_down() {
    [[ -n ${ZONE:-} || -f $STATE ]] || { log "no VM to delete"; return 0; }
    local z; z=$(zone)
    log "deleting $VM_NAME in $z"
    gcloud compute instances delete "$VM_NAME" --zone "$z" --quiet || true
    rm -f "$STATE"
}

cmd_status() {
    gcloud compute instances list --filter="name=$VM_NAME" \
        --format="table(name,zone.basename(),status,scheduling.provisioningModel,creationTimestamp)"
}

cmd_all() {
    trap 'log "cleaning up"; cmd_down' EXIT
    cmd_up
    cmd_run
}

case ${1:-all} in
    all) cmd_all ;;
    up) cmd_up ;;
    setup) setup ;;
    run) cmd_run ;;
    exec) shift; [[ ${1:-} == -- ]] && shift; cmd_exec "$@" ;;
    fetch) cmd_fetch ;;
    ssh) gcloud compute ssh "$VM_NAME" --zone "$(zone)" ;;
    down) cmd_down ;;
    status) cmd_status ;;
    prices) shift; python3 "$ROOT/scripts/remote/gcp_prices.py" --machine-type "$MACHINE_TYPE" "$@" ;;
    *) die "unknown command '$1' (all, up, setup, run, exec, fetch, ssh, down, status, prices)" ;;
esac
