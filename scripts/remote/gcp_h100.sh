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
#   scripts/remote/gcp_h100.sh reset   hard-reset the VM (GPU dead and nvidia-smi -r did not help), wait
#                                      for SSH, set it up again; files on the disk stay
#   scripts/remote/gcp_h100.sh cpucheck   CPU-only cloud check, see below
#   scripts/remote/gcp_h100.sh status  show the VM, if any
#   scripts/remote/gcp_h100.sh prices  hourly list prices per zone (scripts/remote/gcp_prices.py)
#   scripts/remote/gcp_h100.sh image   the Deep Learning VM image `up` would boot (family and name)
#   scripts/remote/gcp_h100.sh sh CMD | put DIR FILE... | get FILE DIR | alive
#                                      the transport other drivers use (volta-proved-kernels)
#
# TARGET=docker: the same commands against a local container made from that exact image
# (scripts/remote/docker_vm.sh), on the local GPU and for free. A paid `up` (TARGET=gcp) refuses to
# start until such a rehearsal passed for the code it ships (scripts/remote/rehearse.sh), AND a
# cpucheck passed for the same code and the exact image.
#
# cpucheck: everything that needs no GPU, on the real cloud image, for cents: a small CPU-only Spot VM
# (CPU_MACHINE_TYPE, default e2-standard-4; VM fusion-lab-cpucheck) from the exact image `up` would
# boot, the same setup, then the downloads and builds (fusion-lab: shipping and `uv sync`, imports; a
# driver repository passes CPUCHECK_DRIVER, a command run with the VM up, e.g. volta-proved-kernels'
# CUDA install and builds). Logs come back to build/cpucheck/, the VM is deleted (also on error), and a
# pass writes the second stamp. The docker rehearsal cannot catch what differs on the real image (its
# preinstalled packages, unattended upgrades, network downloads); this does, without paying for a GPU.
#
# VM setup (`setup`, also after `reset`), in this order (scripts/remote/vm_guest.sh, which `up` also
# passes as the startup-script so it runs at boot before anything else):
#   1. stop and mask unattended-upgrades, apt-daily(-upgrade).timer and packagekit; wait until no
#      apt/dpkg holds the lock; `apt-mark hold` the driver, CUDA and kernel packages (logged). Session 3
#      lost its GPU to a background upgrade (CUDA_ERROR_UNKNOWN in every process, see vm_guest.sh).
#   2. apt packages (build-essential python3-dev bzip2 libzstd-dev): a failure stops the setup.
#   3. GPU: wait for the driver, open the performance counters for ncu (not with CPU_ONLY=1).
#   4. a system snapshot into ~/sys/setup (vm_guest.sh sysinfo); `fetch` brings ~/sys to build/vm_sys/.
#
# GPU health during `run`: before each collect a probe opens the GPU in a new process; on failure,
# vm_guest.sh recover (retry, GPU reset) and, if the GPU stays dead, exit 4 (EXIT_GPU_DEAD): the caller
# resets the VM (`reset`) and runs again (finished trials are skipped; RETRY_FAILED=1 re-runs the ones
# the dead GPU failed). Before any trial, a preflight: PyTorch in fusion-lab's venv must open the GPU,
# else exit 3 (EXIT_PREFLIGHT), instead of hours of trials that all fail.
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
#   IMPLS          implementations for `run` (default: all of each model)
#   TARGET         gcp (default) | docker
#   SKIP_REHEARSAL=1  start a paid VM without a passed rehearsal and cpucheck (not recommended)
#   CPU_ONLY=1     `up`/`setup`/`ssh`/... act on the CPU-only cpucheck VM (set by cpucheck itself)
#   CPU_MACHINE_TYPE, CPU_ZONES   machine type and zones of the cpucheck VM (default e2-standard-4;
#                  us-central1-a us-central1-b us-central1-c us-central1-f)
#   CPUCHECK_DRIVER   command run by cpucheck with the VM up and set up (default: fusion-lab's own checks)
#   RETRY_FAILED=1 pass --retry-failed to collect.py: re-run trials that failed in an earlier run
#                  (by default they are skipped; interrupted trials always run again)

set -euo pipefail
shopt -s inherit_errexit

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
REGIONS_GIVEN=${REGIONS:+1}
REGIONS=${REGIONS:-"europe-north1 europe-west8 europe-west4 europe-west1"}
PRICE_REGIONS=${PRICE_REGIONS:-europe-}
[[ ${1:-} == cpucheck ]] && export CPU_ONLY=1
CPU_ONLY=${CPU_ONLY:-0}
if [[ $CPU_ONLY == 1 ]]; then
    VM_NAME=${VM_NAME:-fusion-lab-cpucheck}
    MAX_RUN=${MAX_RUN:-2h}
    DISK_GB=${DISK_GB:-150}
    MACHINE_TYPE=${CPU_MACHINE_TYPE:-e2-standard-4}
    STATE="$ROOT/.remote-gcp-cpu"
else
    VM_NAME=${VM_NAME:-fusion-lab-h100}
    MAX_RUN=${MAX_RUN:-4h}
    DISK_GB=${DISK_GB:-200}
    MACHINE_TYPE=a3-highgpu-1g
    STATE="$ROOT/.remote-gcp"      # remembers the zone of the current VM (git-ignored)
fi
IMAGE_PROJECT=${IMAGE_PROJECT:-deeplearning-platform-release}
EXIT_PREFLIGHT=3                   # exit status of `run`: the GPU or PyTorch on it does not work at all
EXIT_GPU_DEAD=4                    # exit status of `run`: the GPU died and could not be recovered
APT_PACKAGES="build-essential python3-dev bzip2 libzstd-dev"
REMOTE_DIR=fusion-lab
PROVISIONING=${PROVISIONING:-flex}
TARGET=${TARGET:-gcp}
[[ $TARGET == gcp || $TARGET == docker ]] || { echo "TARGET must be gcp or docker" >&2; exit 1; }
REHEARSAL_DIR=${REHEARSAL_DIR:-$HOME/.cache/fusion-lab-rehearsal}   # stamps of passed rehearsals
FLEX_WAIT=${FLEX_WAIT:-30m}
PROFILE=${PROFILE:-short}
DTYPE=${DTYPE:-bf16}

log() { printf '\033[1m[gcp_h100]\033[0m %s\n' "$*" >&2; }
die() { log "error: $*"; exit 1; }
fail() { local rc=$1; shift; log "error: $*"; exit "$rc"; }

zone() {
    [[ $TARGET == docker ]] && { echo docker; return; }
    [[ -n ${ZONE:-} ]] && { echo "$ZONE"; return; }
    [[ -f $STATE ]] && { cat "$STATE"; return; }
    die "no VM known; run '$0 up' first (or set ZONE)"
}

# Transport. vm_sh CMD runs CMD on the VM as `ssh host CMD` does (the user's shell, stdin passed
# through); vm_put DIR FILE... copies local files into DIR (relative to the VM home); vm_get FILE DIR
# copies one file back. TARGET=docker does the same with `docker exec` as the same user.
vm_sh() {
    if [[ $TARGET == docker ]]; then
        docker exec -i -u "$USER" -w "/home/$USER" -e HOME="/home/$USER" -e USER="$USER" "$VM_NAME" bash -c "$1"
    else
        gcloud compute ssh "$VM_NAME" --zone "$(zone)" --quiet \
            --ssh-flag=-oServerAliveInterval=30 --ssh-flag=-oServerAliveCountMax=10 --command "$1"
    fi
}
vm_put() {
    local dir=$1 f; shift
    if [[ $TARGET == docker ]]; then
        for f in "$@"; do
            tar -C "$(dirname "$f")" -cf - "$(basename "$f")" | vm_sh "mkdir -p $dir && tar -C $dir -xf -"
        done
    else
        gcloud compute scp --zone "$(zone)" --quiet "$@" "$VM_NAME:$dir/"
    fi
}
vm_get() {
    if [[ $TARGET == docker ]]; then
        vm_sh "cat $1" > "$2/$(basename "$1")"
    else
        gcloud compute scp --zone "$(zone)" --quiet "$VM_NAME:$1" "$2/"
    fi
}
vm_alive() {  # the VM exists and runs
    if [[ $TARGET == docker ]]; then
        [[ $(docker inspect -f '{{.State.Running}}' "$VM_NAME" 2>/dev/null) == true ]]
    else
        gcloud compute instances describe "$VM_NAME" --zone "$(zone)" --format='value(status)' 2>/dev/null | grep -q RUNNING
    fi
}

rssh() {  # rssh CMD: run CMD on the VM in a login shell
    vm_sh "bash -lc $(printf '%q' "export PATH=\$HOME/.local/bin:/usr/local/cuda/bin:\$PATH; $1")"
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

image_name() {  # the image the family points to now; images are rebuilt every few weeks
    gcloud compute images describe-from-family "$1" --project "$IMAGE_PROJECT" --format='value(name)'
}

# A paid VM starts only after a rehearsal in the docker copy of the same image passed for the code
# shipped: REHEARSAL_KEY (set by the driver that ships; default this repository's HEAD) plus the image.
rehearsal_key() {
    echo "${REHEARSAL_KEY:-fl-$(git -C "$ROOT" rev-parse --short=12 HEAD)}_$1"
}
# Both are needed: KEY.ok (docker rehearsal: the whole session on the local GPU) and KEY.cpu.ok
# (cpucheck: setup, downloads and builds on the real image in the cloud).
require_rehearsal() {
    [[ ${SKIP_REHEARSAL:-0} == 1 ]] && { log "warning: SKIP_REHEARSAL=1, no rehearsal checked"; return; }
    local key; key=$(rehearsal_key "$1")
    [[ -f $REHEARSAL_DIR/$key.ok ]] || die "no passed rehearsal for $key: run scripts/remote/rehearse.sh first (or SKIP_REHEARSAL=1)"
    [[ -f $REHEARSAL_DIR/$key.cpu.ok ]] || die "no passed cpucheck for $key: run '$0 cpucheck' first (or SKIP_REHEARSAL=1)"
    log "rehearsal and cpucheck passed: $key"
}

docker_up() {
    local img; img=$("$ROOT/scripts/remote/docker_vm.sh" image)
    docker rm -f "$VM_NAME" >/dev/null 2>&1 || true
    log "starting container $VM_NAME from $img"
    # DOCKER_RUN_ARGS: extra `docker run` arguments, e.g. cache mounts (rehearse.sh)
    # shellcheck disable=SC2086
    docker run -d --init --gpus all --name "$VM_NAME" ${DOCKER_RUN_ARGS:-} "$img" sleep infinity >/dev/null
    wait_ssh
    setup
}

cmd_up() {
    [[ $TARGET == docker ]] && { docker_up; return; }
    local project fam zones z
    project=$(gcloud config get-value project 2>/dev/null)
    [[ -n $project ]] || die "no default project: gcloud config set project <id>"
    fam=$(image_family)
    local prov gpu_args=()
    case $PROVISIONING in
        spot) prov=(--provisioning-model SPOT --instance-termination-action DELETE) ;;
        flex) prov=(--provisioning-model FLEX_START --instance-termination-action DELETE
                    --reservation-affinity none --request-valid-for-duration "$FLEX_WAIT") ;;
        *) die "PROVISIONING must be flex or spot" ;;
    esac
    local img; img=$(image_name "$fam")
    if [[ $CPU_ONLY == 1 ]]; then
        # no GPU, no driver install; Spot: a few cents an hour, deleted on preemption
        prov=(--provisioning-model SPOT --instance-termination-action DELETE)
        PROVISIONING=spot
    else
        require_rehearsal "$img"
        gpu_args=(--maintenance-policy TERMINATE --metadata install-nvidia-driver=True)
    fi
    log "project $project, image $IMAGE_PROJECT/$fam ($img), $MACHINE_TYPE, $PROVISIONING, max run $MAX_RUN"

    if [[ -n ${ZONE:-} ]]; then
        zones=$ZONE
    elif [[ $CPU_ONLY == 1 ]]; then
        zones=${CPU_ZONES:-"us-central1-a us-central1-b us-central1-c us-central1-f"}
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
            "${prov[@]}" "${gpu_args[@]}" \
            --max-run-duration "$MAX_RUN" \
            --image "$img" --image-project "$IMAGE_PROJECT" \
            --boot-disk-size "${DISK_GB}GB" --boot-disk-type pd-balanced \
            --network-interface=network=default,nic-type=GVNIC \
            --metadata-from-file startup-script="$ROOT/scripts/remote/vm_guest.sh" \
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
    # 1. no automatic upgrades, apt lock free, driver packages held (also done at boot by the startup-script)
    vm_sh "mkdir -p bin" && vm_put bin "$ROOT/scripts/remote/vm_guest.sh" || die "copying vm_guest.sh failed"
    rssh 'chmod +x ~/bin/vm_guest.sh && sudo LOCK_WAIT=900 bash ~/bin/vm_guest.sh prepare' \
        || die "VM preparation failed (automatic upgrades, apt lock, package holds): see above"
    # 2. packages; gcc and Python's headers: Triton (Inductor) compiles a small C module against Python.h;
    #    bzip2 (micromamba, NVBit) and libzstd-dev (Accel-Sim's trace post-processor) for volta-proved-kernels
    rssh "dpkg -s $APT_PACKAGES >/dev/null 2>&1 || {
          sudo apt-get -o DPkg::Lock::Timeout=600 update -q &&
          sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -yq $APT_PACKAGES; }
          dpkg -s $APT_PACKAGES >/dev/null" || die "apt-get install $APT_PACKAGES failed"
    rssh 'command -v uv >/dev/null || curl -LfsS https://astral.sh/uv/install.sh | sh' || die "uv install failed"
    rssh 'uv --version' || die "uv not on PATH"
    if [[ $CPU_ONLY == 1 ]]; then
        log "CPU_ONLY: no GPU setup"
        rssh '~/bin/vm_guest.sh sysinfo setup' >&2 || true
        return
    fi
    # 3. The Deep Learning VM may still be installing the driver on first boot.
    rssh 'for i in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done; nvidia-smi' \
        || die "nvidia-smi fails on the VM"

    # Nsight Compute needs the GPU performance counters, which the driver restricts to root by
    # default. Open them to all users; this needs a driver reload, or a reboot if that fails.
    if [[ $TARGET == docker ]]; then
        log "docker: performance counters follow the host driver"
    elif ! rssh 'grep -q "RmProfilingAdminOnly: 0" /proc/driver/nvidia/params'; then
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
    # 4. snapshot of the prepared machine (driver, packages, held packages) for later comparison
    rssh '~/bin/vm_guest.sh sysinfo setup' >&2 || true
    rssh '~/bin/vm_guest.sh probe' || die "GPU probe fails right after setup"
}

# gpu_ok LABEL: the GPU works in a new process, or vm_guest.sh recover brought it back
gpu_ok() {
    rssh '~/bin/vm_guest.sh probe' >&2 && return 0
    rssh "~/bin/vm_guest.sh recover $(printf '%q' "$1")" >&2
}

cmd_reset() {
    if [[ $TARGET == docker ]]; then
        log "docker: restarting container $VM_NAME (stands in for a VM reset)"
        docker restart "$VM_NAME" >/dev/null
        vm_sh 'rm -f ~/.vm_guest_fake_dead'
    else
        log "resetting $VM_NAME in $(zone) (hard reset; the disk stays)"
        gcloud compute instances reset "$VM_NAME" --zone "$(zone)" --quiet
    fi
    sleep 20
    wait_ssh
    setup
}

machine_slug() {  # slug of the remote GPU, as the pipeline computes it
    local slug
    slug=$(rssh "cd $REMOTE_DIR && FUSION_LAB_DTYPE=$DTYPE uv run --quiet python -c 'from fusion_lab import pipeline as P; print(P.machine_slug())'" | tail -1)
    [[ $slug =~ ^[a-z0-9-]+$ ]] || die "could not determine the remote machine name (got '$slug')"
    # unknown-gpu: PyTorch on the VM sees no GPU (session 3 wrote a whole run of failed trials there)
    [[ $slug == unknown-gpu* ]] && fail $EXIT_PREFLIGHT "PyTorch on the VM sees no GPU (machine name '$slug')"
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
    vm_put . "$tmp/repo.bundle"
    rm -rf "$tmp"
    rssh "set -e; rm -rf $REMOTE_DIR.new; git clone -q repo.bundle $REMOTE_DIR.new;
          if [ -d $REMOTE_DIR/results ]; then cp -a $REMOTE_DIR/results/. $REMOTE_DIR.new/results/; fi;
          rm -rf $REMOTE_DIR; mv $REMOTE_DIR.new $REMOTE_DIR;
          cd $REMOTE_DIR && uv sync --quiet"
    # The prebuilt ThunderKittens library, if any; the VM keeps it if it loads there, else rebuilds.
    if [[ -f $ROOT/build/tk/libfl_tk_sm90a.so ]]; then
        log "shipping build/tk ($(python3 -c "import json; print(json.load(open('$ROOT/build/tk/build.json'))['nvcc'])" 2>/dev/null))"
        tar -C "$ROOT" -czf - build/tk \
            | vm_sh "tar -C $REMOTE_DIR -xzf -"
    fi
    rssh "$(remote_env) cd $REMOTE_DIR && uv run scripts/7_thunderkittens/build_tk.py --ensure" >&2 \
        || log "warning: no usable ThunderKittens library; own_tk trials will fail"
    [[ $CPU_ONLY == 1 ]] && { echo cpu; return; }      # cpucheck: no GPU, no machine name, no results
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
            | vm_sh "tar -C $REMOTE_DIR -xzf -"
    fi
    echo "$slug"
}

cmd_fetch() {
    local slug=${1:-}
    [[ -n $slug ]] || slug=$(machine_slug)
    [[ $slug =~ ^[a-z0-9-]+$ ]] || die "bad machine name '$slug'"
    log "fetching results/$slug and docs/report/$slug"
    vm_sh "cd $REMOTE_DIR && d=\$(ls -d results/$slug docs/report/$slug 2>/dev/null); tar -czf - \${d:--T /dev/null}" \
        | tar -C "$ROOT" -xzf -
    fetch_sys
}

fetch_sys() {  # the VM's system snapshots (~/sys, vm_guest.sh sysinfo) into build/vm_sys/
    mkdir -p "$ROOT/build/vm_sys"
    vm_sh 'cd ~ && if [ -d sys ]; then tar -czf - sys; else tar -czf - -T /dev/null; fi' 2>/dev/null \
        | tar -C "$ROOT/build/vm_sys" --strip-components=1 -xzf - 2>/dev/null || true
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
    # Preflight: the GPU works and PyTorch opens it, else every trial would fail (session 3: ~25 min of
    # "CUDA unknown error" trials, and a ThunderKittens warning that hid it).
    gpu_ok preflight-fusion || { fetch_sys; fail $EXIT_GPU_DEAD "GPU dead before the pipeline"; }
    rssh "cd $REMOTE_DIR && uv run --quiet python -c 'import torch; torch.cuda.init(); print(\"torch\", torch.__version__, \"on\", torch.cuda.get_device_name())'" >&2 \
        || { rssh '~/bin/vm_guest.sh sysinfo preflight-torch' >&2; fetch_sys; fail $EXIT_PREFLIGHT "PyTorch cannot open the GPU"; }
    # Fail fast on the kernels nothing else has run yet: correctness of every TK GEMM and attention layout.
    # A failure here only affects own_tk (the GPU itself was checked above).
    log "ThunderKittens preflight (check_tk.py --no-bench)"
    rssh "$(remote_env) cd $REMOTE_DIR && uv run scripts/7_thunderkittens/check_tk.py --no-bench" \
        || log "warning: ThunderKittens check failed; own_tk results will be marked failed"
    models=${MODELS:-$(rssh "cd $REMOTE_DIR && uv run --quiet python -c 'from fusion_lab import pipeline as P; print(*P.MODELS)'" | tail -1)}
    log "machine $slug, models: $models"
    for model in $models; do
        local impls
        impls=${IMPLS:-$(rssh "cd $REMOTE_DIR && uv run --quiet python -c 'from fusion_lab import pipeline as P; print(*P.impls(\"$model\"))'" | tail -1)}
        for impl in $impls; do
            gpu_ok "before-$model-$impl" || { cmd_fetch "$slug"; fail $EXIT_GPU_DEAD "GPU dead before $model/$impl"; }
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
    if [[ $TARGET == docker ]]; then
        log "removing container $VM_NAME"
        docker rm -f "$VM_NAME" >/dev/null 2>&1 || true
        return 0
    fi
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

# cpucheck: a CPU-only VM from the exact image, setup + downloads + builds, logs home, VM deleted,
# stamp KEY.cpu.ok on success (see the header).
cmd_cpucheck() {
    [[ $TARGET == gcp ]] || die "cpucheck runs on Google Cloud (TARGET=gcp)"
    local fam img key
    fam=$(image_family); img=$(image_name "$fam"); key=$(rehearsal_key "$img")
    log "cpucheck $key on $MACHINE_TYPE ($VM_NAME)"
    trap 'log "cleaning up"; fetch_cpucheck_logs; cmd_down' EXIT
    cmd_up
    if [[ -n ${CPUCHECK_DRIVER:-} ]]; then
        log "cpucheck driver: $CPUCHECK_DRIVER"
        bash -c "$CPUCHECK_DRIVER" || die "cpucheck driver failed ($CPUCHECK_DRIVER)"
    else
        ship >/dev/null
        rssh "cd $REMOTE_DIR && uv run --quiet python -c 'import torch, jax, fusion_lab; print(\"torch\", torch.__version__, \"jax\", jax.__version__)'" \
            || die "fusion-lab's venv does not import"
    fi
    mkdir -p "$REHEARSAL_DIR"
    date -Is > "$REHEARSAL_DIR/$key.cpu.ok"
    log "cpucheck passed: $REHEARSAL_DIR/$key.cpu.ok"
}

fetch_cpucheck_logs() {
    vm_alive || return 0
    local d=$ROOT/build/cpucheck
    rm -rf "$d"; mkdir -p "$d"
    vm_sh 'sudo cat /var/log/vm_guest.log 2>/dev/null' > "$d/startup_vm_guest.log" 2>/dev/null || true
    vm_sh 'sudo journalctl -u google-startup-scripts --no-pager 2>/dev/null | tail -200' > "$d/startup_journal.log" 2>/dev/null || true
    vm_sh 'cd ~ && if [ -d sys ]; then tar -czf - sys; else tar -czf - -T /dev/null; fi' 2>/dev/null \
        | tar -C "$d" -xzf - 2>/dev/null || true
    log "cpucheck logs in $d"
}

case ${1:-all} in
    all) cmd_all ;;
    up) cmd_up ;;
    setup) setup ;;
    run) cmd_run ;;
    exec) shift; [[ ${1:-} == -- ]] && shift; cmd_exec "$@" ;;
    fetch) cmd_fetch ;;
    ssh) if [[ $TARGET == docker ]]; then docker exec -it -u "$USER" -w "/home/$USER" "$VM_NAME" bash -l
         else gcloud compute ssh "$VM_NAME" --zone "$(zone)"; fi ;;
    image) fam=$(image_family); echo "$fam $(image_name "$fam")" ;;
    rehearsal-key) rehearsal_key "$2" ;;
    sh) vm_sh "$2" ;;
    put) shift; vm_put "$@" ;;
    get) vm_get "$2" "$3" ;;
    alive) vm_alive ;;
    down) cmd_down ;;
    reset) cmd_reset ;;
    cpucheck) cmd_cpucheck ;;
    status) cmd_status ;;
    prices) shift; python3 "$ROOT/scripts/remote/gcp_prices.py" --machine-type "$MACHINE_TYPE" "$@" ;;
    *) die "unknown command '$1' (all, up, setup, run, exec, fetch, ssh, down, reset, cpucheck, status, prices)" ;;
esac
