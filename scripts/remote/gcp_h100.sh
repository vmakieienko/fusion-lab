#!/usr/bin/env bash
# shellcheck disable=SC2016,SC2088  # strings run on the VM: their $ and ~ expand there
# Run the pipeline on a rented H100: a Google Cloud Flex-start or Spot VM (a3-highgpu-1g, 1x H100 80GB).
#
#   scripts/remote/gcp_h100.sh [all]   create VM, set up, run the pipeline, fetch results, delete VM
#   scripts/remote/gcp_h100.sh up      create the VM and set it up (driver check, uv, ncu access)
#   scripts/remote/gcp_h100.sh run     ship the committed code, run the pipeline step by step,
#                                      fetching results after every step
#   scripts/remote/gcp_h100.sh exec -- CMD...   ship the code and run one command in the repo
#   scripts/remote/gcp_h100.sh fetch   copy results/<machine>/ and docs/report/<machine>/ back
#   scripts/remote/gcp_h100.sh ssh     open a shell on the VM
#   scripts/remote/gcp_h100.sh down    delete the VM (the zone from STATE, ZONE, or found by name) and confirm it is gone
#   scripts/remote/gcp_h100.sh reset   hard-reset the VM (GPU dead and nvidia-smi -r did not help), wait
#                                      for SSH, set it up again; files on the disk stay
#   scripts/remote/gcp_h100.sh cpucheck   CPU-only cloud check, see below
#   scripts/remote/gcp_h100.sh status  show the VM, if any
#   scripts/remote/gcp_h100.sh prices  hourly list prices per zone (scripts/remote/gcp_prices.py)
#   scripts/remote/gcp_h100.sh image   the image `up` would boot (family and name; our newest baked one)
#   scripts/remote/gcp_h100.sh image bake   bake that image on a CPU-only Spot VM, see below (run it through
#                                      volta-proved-kernels' scripts/h100_session.sh image, which adds its toolchains)
#   scripts/remote/gcp_h100.sh image base [NAME]   the Deep Learning VM family an image was made from
#   scripts/remote/gcp_h100.sh sh CMD | put DIR FILE... | get FILE DIR | alive
#                                      the transport other drivers use (volta-proved-kernels)
#
# The image: by default our own (family fusion-lab-h100 in this project), so the paid GPU VM installs nothing.
# `image bake` makes it from the newest Deep Learning VM image (its GCP guest software, gVNIC driver, CUDA 12.9
# in /usr/local/cuda) on a CPU-only Spot VM (BAKE_MACHINE_TYPE, default e2-standard-4; VM fusion-lab-bake),
# every step under bash -x with its log in build/image/<image>/ (fetched also on failure), in this order
# (scripts/remote/vm_bake.sh):
#   1. automatic upgrades off for good: unattended-upgrades purged, apt timers and packagekit masked;
#   2. the image's NVIDIA 580 driver purged, driver NVIDIA_DRIVER (620.70.10, CUDA 13.5's) installed: Ubuntu's
#      620-server packages with the open kernel modules prebuilt for the pinned gcp kernel KERNEL_PIN, which comes
#      along (vm_bake.sh says why); reboot into it, the old kernel purged, driver/CUDA/kernel packages held;
#      persistence mode on at boot, GPU performance counters open to all users (ncu); nvidia-fabricmanager comes
#      with the driver as on the Deep Learning VM image (a 1-GPU a3-highgpu-1g has no NVSwitch: it exits there,
#      harmless; an NVSwitch system would need it, of the same version: it is pinned with the driver);
#   3. the session's apt packages, uv UV_VERSION, fusion-lab's venv (into the uv cache), then BAKE_DRIVER (set by
#      volta-proved-kernels: its CUDA env of env/cuda.txt, micromamba, NVBit tracer, venv; the env's full
#      explicit lock next to the manifest, its hash in it);
#   4. the manifest /etc/fusion-lab-image.txt (driver, kernel, nvcc, ncu, torch, jax, NVBit, the commits that
#      built it), imagecheck (vm_guest.sh: module, libraries and packages all of the pinned driver, kernel,
#      holds, nvcc builds an sm_90a kernel, ncu runs), a reboot and imagecheck again;
#   5. the shipped code and our logs removed, the VM stopped, the image made (fusion-lab-h100-<date>-<commits>),
#      the VM and any leftover disk deleted (also on failure, by a trap). Cost: cents for the VM, about
#      $0.05 per GB-month for the image.
# Code is never baked: it is shipped at session time as before. The bake refuses uncommitted changes (its
# manifest names the commits). Rebake after any change of a pin: env/cuda.txt or MICROMAMBA_VERSION
# (volta-proved-kernels), NVIDIA_DRIVER, KERNEL_PIN, UV_VERSION or APT_PACKAGES here, NVBit or Accel-Sim in its
# h100_kit.sh; imagecheck and
# its vm_cuda.sh fail the session before any GPU work when the image does not match them.
# IMAGE_SOURCE=dlvm boots the Deep Learning VM image instead and sets it up at every boot, as before.
#
# TARGET=docker: the same commands against a local container standing in for the image
# (scripts/remote/docker_vm.sh), on the local GPU and for free. For our image the container is baked at every
# `up` by the same steps (without the driver: the host's), then setup takes the baked path. A paid `up` (TARGET=gcp) refuses to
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
#   2. our image: nothing installed; vm_guest.sh imagecheck (see above; on a GPU also nvidia-smi's driver ==
#      NVIDIA_DRIVER): a mismatch stops the setup. The Deep Learning VM: apt packages (build-essential
#      python3-dev bzip2 libzstd-dev) and uv; a failure stops the setup.
#   3. GPU: wait for the driver, open the performance counters for ncu (not with CPU_ONLY=1).
#   4. a system snapshot into ~/sys/setup (vm_guest.sh sysinfo); `fetch` brings ~/sys to build/vm_sys/.
#
# GPU health during `run`: a probe opens the GPU in a new process first (before anything asks PyTorch) and after
# each collect; on failure, vm_guest.sh recover (retry, GPU reset) and, if the GPU stays dead, exit 4
# (EXIT_GPU_DEAD): the caller resets the VM (`reset`) and runs again (finished trials are skipped; RETRY_FAILED=1
# re-runs the ones the dead GPU failed). Then a preflight: PyTorch in fusion-lab's venv must open the GPU, and the
# pipeline's ncu (on our image the CUDA env's pinned Nsight Compute, the manifest's ncu_path, never the image's
# /usr/local/cuda one) must profile a PyTorch kernel and report a number; else exit 3 (EXIT_PREFLIGHT), instead of
# hours of trials that all fail.
#
# Exit status (the contract with volta-proved-kernels' h100_session.sh; see EXIT_* below): 0 ok; 1 some trials
# failed, or refused before any VM existed; 2 the VM is gone or unreachable; 3 the VM is there but broken (setup,
# imagecheck, shipping, fetching, preflight: needs a fix, not another VM); 4 GPU dead; 5 `up` found no capacity.
# `up` deletes a VM it created but could not set up (also on Ctrl-C; KEEP_FAILED_VM=1 keeps it), records the zone
# before each create (a pending Flex-start request is found and withdrawn too), refuses to create while a VM of
# this name exists anywhere, and `down` removes STATE only once the VM is confirmed gone.
# Bounded waits: every ssh/scp gives up connecting after SSH_CONNECT_TIMEOUT (20 s) and on 60 s of silence, every
# VM command after VM_SH_TIMEOUT (900 s unless the step sets more), SSH after boot within WAIT_SSH_SECS (600),
# each collect within COLLECT_TIMEOUT (3 h, on the VM: its process group killed, under a step lock so a step whose
# connection dropped is never run next to the next one), each trial within FUSION_LAB_TRIAL_TIMEOUT (collect.py).
#
# What gets shipped: the committed HEAD (as a git bundle, so the pipeline records the commit),
# the local results/<machine>/ folder, if there is one (not with FRESH=1), and the prebuilt ThunderKittens library
# build/tk/ (scripts/7_thunderkittens/build_tk.py cross-compiles it for sm_90a without an H100).
# On the VM, `build_tk.py --ensure` keeps that build if it loads there (glibc, driver) and
# otherwise rebuilds it with the VM's nvcc (~1 min). Uncommitted changes are NOT shipped.
#
# What a run measures: PROFILE=short (default) runs, per model and implementation, only the best
# configuration (all optimizations, TunableOp for PyTorch's matmuls) at 1x128 and 4x512, accuracy,
# one ncu block profile and the model timeline; DTYPE=bf16 (default) on tensor cores. Inductor,
# XLA and TunableOp can't be precompiled here: they autotune on the GPU they run on, and the
# compile times are part of the measurement (cold caches).
# Shipping existing results makes runs resumable: collect.py --same-commit skips the trials THIS commit finished,
# so after a Spot preemption just run the script again (failed trials stay skipped unless RETRY_FAILED=1). Trials
# of any other commit, such as the committed results of an earlier session (H100 session 2 skipped every trial
# that way), are measured again, and after the run check_fresh.py fails it if any trial of it was not.
#
# Safety against forgotten VMs: the VM is created with a maximum run duration (MAX_RUN) after
# which Google deletes it, and `all` deletes it on exit, also on error or Ctrl-C. The VM's service account gets
# the compute-rw scope, so volta-proved-kernels' idle watchdog can delete the VM from inside (cpucheck proves the
# permission: vm_guest.sh selftest).
# A paid `up` also refuses: uncommitted changes in this repository or any in PAID_REPOS (the stamps name commits,
# and the driver scripts run from the working tree), and any REHEARSAL_* setting but REHEARSAL_DIR/KEY.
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
#   IMAGE_SOURCE   baked (default: our newest image of family BAKED_FAMILY, default fusion-lab-h100, in this
#                  project) | dlvm (the Deep Learning VM image, set up at every boot)
#   IMAGE_FAMILY   the Deep Learning VM family (IMAGE_SOURCE=dlvm, and the base of `image bake`; default: the
#                  newest "common-cu1xx-ubuntu-2x04..." family with the NVIDIA driver and CUDA toolkit)
#   IMAGE_PROJECT  where the image lives (default: this project for baked, deeplearning-platform-release for dlvm)
#   BAKE_MACHINE_TYPE, BAKE_ZONES, BAKE_DISK_GB, BAKE_STORAGE   the bake VM (default e2-standard-4, CPU_ZONES,
#                  100 GB = the image's disk size) and where the image is stored (default us)
#   BAKE_DRIVER    command `image bake` runs with the VM up, after fusion-lab's part (volta-proved-kernels sets it)
#   MODELS         models for `run` (default: all models of the pipeline)
#   PROFILE        short (default) | full: collect.py --profile (full: every configuration, hours)
#   DTYPE          bf16 (default) | fp32: FUSION_LAB_DTYPE; results go to results/<gpu>[-bf16]/
#   QUICK=1        pass --quick to collect.py (skip forced Inductor autotuning; full profile)
#   FRESH=1        a run from nothing: results/<machine> removed on the VM, the local one not shipped (not needed
#                  to re-measure committed results: --same-commit does that; FRESH=1 also drops a partial run)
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
[[ ${1:-} == image && ${2:-} == bake ]] && export CPU_ONLY=1 BAKING=1
CPU_ONLY=${CPU_ONLY:-0}
BAKING=${BAKING:-0}
if [[ $BAKING == 1 ]]; then
    VM_NAME=${BAKE_VM:-fusion-lab-bake}
    MAX_RUN=${BAKE_MAX_RUN:-3h}
    DISK_GB=${BAKE_DISK_GB:-100}      # the image's size: GPU VMs (DISK_GB 200) and cpucheck VMs (150) need >= this
    MACHINE_TYPE=${BAKE_MACHINE_TYPE:-${CPU_MACHINE_TYPE:-e2-standard-4}}
    STATE="$ROOT/.remote-gcp-bake"
elif [[ $CPU_ONLY == 1 ]]; then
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
# The image: our own, baked from the Deep Learning VM image with everything a session needs (`image bake`), or
# (IMAGE_SOURCE=dlvm) the Deep Learning VM image itself, set up at every boot as before.
IMAGE_SOURCE=${IMAGE_SOURCE:-baked}
[[ $IMAGE_SOURCE == baked || $IMAGE_SOURCE == dlvm ]] || { echo "IMAGE_SOURCE must be baked or dlvm" >&2; exit 1; }
BAKED_FAMILY=${BAKED_FAMILY:-fusion-lab-h100}
DLVM_PROJECT=deeplearning-platform-release
NVIDIA_DRIVER=620.70.10            # the driver baked into the image: CUDA 13.5's (change it, then rebake)
KERNEL_PIN=7.0.0-1022-gcp          # the gcp kernel baked with it: Ubuntu's prebuilt open module of NVIDIA_DRIVER (rebake)
UV_VERSION=0.14.0                  # uv in the image (and on the Deep Learning VM path); change it, then rebake
MANIFEST=/etc/fusion-lab-image.txt # what the image holds (vm_bake.sh manifest), checked at every setup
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
# Exit status of every command, the contract with the drivers (volta-proved-kernels' h100_session.sh):
#   0 ok; 1 `run`: some trials failed (and only that: any other error once a VM exists, a die or an errexit
#   abort included, becomes 3, or 2 if the VM is gone), or a usage/refusal error before any VM existed, or `up`
#   failed for a reason that is not capacity (quota, permission, image, flags: retrying cannot help);
#   2 (EXIT_LOST) the VM is gone (preempted, deleted) or unreachable; 3 (EXIT_SETUP = EXIT_PREFLIGHT) the VM is
#   there but broken: setup, imagecheck, shipping, PyTorch or ncu cannot work (a fix is needed, not another VM);
#   4 (EXIT_GPU_DEAD) the GPU died and could not be recovered (reset the VM); 5 (EXIT_NO_CAPACITY) `up` got no
#   VM in any zone because the zones had no capacity (nothing exists, try again later). `retry` loops only on 2, 5.
EXIT_LOST=2 EXIT_SETUP=3 EXIT_NO_CAPACITY=5
VM_HELD=0 TRIALS_FAILED=0   # a VM exists for this command; `run` returns 1 because trials failed (on_exit)
# fail_vm RC MSG: exit RC if the VM is still there, else EXIT_LOST (a failed ssh/scp to a VM that is gone)
fail_vm() { local rc=$1; shift; if vm_alive; then fail "$rc" "$*"; else fail $EXIT_LOST "VM gone: $*"; fi; }
sdie() { fail_vm $EXIT_SETUP "$@"; }

zone() {
    [[ $TARGET == docker ]] && { echo docker; return; }
    [[ -n ${ZONE:-} ]] && { echo "$ZONE"; return; }
    [[ -f $STATE ]] && { cat "$STATE"; return; }
    die "no VM known; run '$0 up' first (or set ZONE)"
}

# Transport. vm_sh CMD runs CMD on the VM as `ssh host CMD` does (the user's shell, stdin passed
# through); vm_put DIR FILE... copies local files into DIR (relative to the VM home); vm_get FILE DIR
# copies one file back. TARGET=docker does the same with `docker exec` as the same user.
# Every call is bounded: ssh gives up connecting after SSH_CONNECT_TIMEOUT (20 s) and on a connection silent for
# 60 s, and the whole call after VM_SH_TIMEOUT seconds (default 900; long steps set it). A call that timed out or
# could not connect exits 255 (ssh's own code for that), whatever the remote command does.
SSH_CONNECT_TIMEOUT=${SSH_CONNECT_TIMEOUT:-20}
SSH_FLAGS=(--ssh-flag=-oConnectTimeout="$SSH_CONNECT_TIMEOUT" --ssh-flag=-oServerAliveInterval=15 --ssh-flag=-oServerAliveCountMax=4)
SCP_FLAGS=(--scp-flag=-oConnectTimeout="$SSH_CONNECT_TIMEOUT" --scp-flag=-oServerAliveInterval=15 --scp-flag=-oServerAliveCountMax=4)
# bounded CMD...: CMD under VM_SH_TIMEOUT (its whole process group killed); a timeout returns 255. `timeout` runs
# in its own process group, which Ctrl-C does not reach, and bash defers traps while a foreground command runs: so
# it runs in the background (stdin kept) and is waited for, and INT/TERM kill its group and then this shell (the
# EXIT trap cleans up). Measured: Ctrl-C ends a 60 s gcloud call at once.
bounded() {
    local t=${VM_SH_TIMEOUT:-900} start=$SECONDS rc=0 pid
    # BOUNDED_ERR=FILE: the command's stderr goes there (only the command's: this shell's messages, also those of a
    # signal trap, stay on stderr)
    local err=${BOUNDED_ERR:-}
    if [[ -t 0 ]]; then    # a terminal: a background process group reading it would stop (SIGTTIN)
        if [[ -n $err ]]; then timeout -k 10 "$t" "$@" </dev/null 2>>"$err" & else timeout -k 10 "$t" "$@" </dev/null & fi
    else
        if [[ -n $err ]]; then timeout -k 10 "$t" "$@" <&0 2>>"$err" & else timeout -k 10 "$t" "$@" <&0 & fi
    fi
    pid=$!
    if ((CLEANING)); then
        wait "$pid" || rc=$?       # the cleanup (EXIT trap): signals stay ignored
    else
        # shellcheck disable=SC2064
        trap "kill -TERM -- -$pid 2>/dev/null; on_signal INT" INT
        # shellcheck disable=SC2064
        trap "kill -TERM -- -$pid 2>/dev/null; on_signal TERM" TERM
        wait "$pid" || rc=$?
        trap 'on_signal INT' INT; trap 'on_signal TERM' TERM
    fi
    if ((rc == 124 || rc == 137)) && ((SECONDS - start >= t)); then
        log "no answer from the VM within ${t}s: $(printf '%q ' "$@" | cut -c1-160)"
        return 255
    fi
    return $rc
}
vm_sh() {
    if [[ $TARGET == docker ]]; then
        bounded docker exec -i -u "$USER" -w "/home/$USER" -e HOME="/home/$USER" -e USER="$USER" "$VM_NAME" bash -c "$1"
    else
        bounded gcloud compute ssh "$VM_NAME" --zone "$(zone)" --quiet "${SSH_FLAGS[@]}" --command "$1"
    fi
}
vm_put() {
    local dir=$1 f; shift
    if [[ $TARGET == docker ]]; then
        for f in "$@"; do
            tar -C "$(dirname "$f")" -cf - "$(basename "$f")" | vm_sh "mkdir -p $dir && tar -C $dir -xf -" || return
        done
    else
        bounded gcloud compute scp --zone "$(zone)" --quiet "${SCP_FLAGS[@]}" "$@" "$VM_NAME:$dir/"
    fi
}
vm_get() {
    if [[ $TARGET == docker ]]; then
        vm_sh "cat $1" > "$2/$(basename "$1")"
    else
        bounded gcloud compute scp --zone "$(zone)" --quiet "${SCP_FLAGS[@]}" "$VM_NAME:$1" "$2/"
    fi
}
vm_status() {  # vm_status ZONE: the VM's status there (RUNNING, TERMINATED, ...), GONE if it does not exist, ERROR
    local out
    if [[ $TARGET == docker ]]; then
        out=$(docker inspect -f '{{.State.Status}}' "$VM_NAME" 2>/dev/null) && { echo "${out^^}"; return; }
        echo GONE; return
    fi
    local err
    # stdout and stderr apart: a gcloud warning on stderr is not the status (session 4 read one as "VM gone")
    err=$(mktemp)
    if out=$(timeout 120 gcloud compute instances describe "$VM_NAME" --zone "$1" --format='value(status)' 2>"$err"); then
        out=$(grep -E '^[A-Z_]+$' <<<"$out" | tail -1)
        rm -f "$err"
        echo "${out:-UNKNOWN}"
    elif out="$out $(cat "$err")"; rm -f "$err"; grep -qiE 'was not found|notFound|HTTPError 404' <<<"$out"; then
        echo GONE
    else
        echo ERROR
    fi
}
vm_alive() {  # the VM exists and runs (an unanswered query counts as alive: never call a VM lost on a hiccup)
    local st; st=$(vm_status "$(zone)")
    [[ $st == RUNNING || $st == ERROR ]]
}

rssh() {  # rssh CMD: run CMD on the VM in a login shell
    vm_sh "bash -lc $(printf '%q' "export PATH=\$HOME/.local/bin:/usr/local/cuda/bin:\$PATH; $1")"
}

# remote_step NAME SECONDS CMD: a long step on the VM (a collect, the report). On the VM it runs under the step lock
# ~/.vm_step.lock (a step whose ssh connection dropped still holds it: the next waits instead of running next to
# it) and `timeout` (its whole process group is killed after SECONDS); ~/.vm_activity is touched before and after
# (volta-proved-kernels' idle watchdog). Returns the command's status; 124/137 timed out; 255 the connection.
remote_step() {
    local name=$1 t=$2 rc=0
    VM_SH_TIMEOUT=$((2 * t + 300)) rssh "touch ~/.vm_activity; flock -w $t ~/.vm_step.lock timeout -k 30 $t bash -c $(printf '%q' "$3"); rc=\$?; touch ~/.vm_activity; exit \$rc" || rc=$?
    ((rc == 124 || rc == 137)) && log "$name: timed out after ${t}s (process group killed)"
    return $rc
}

wait_ssh() {  # SSH answers within WAIT_SSH_SECS (default 600); the VM gone: EXIT_LOST; never answering: EXIT_SETUP
    local deadline=$((SECONDS + ${WAIT_SSH_SECS:-600}))
    log "waiting for SSH"
    while ((SECONDS < deadline)); do
        VM_SH_TIMEOUT=${SSH_ATTEMPT_TIMEOUT:-60} rssh true >/dev/null 2>&1 && return 0
        [[ $(vm_status "$(zone)") == GONE ]] && fail $EXIT_LOST "VM gone while waiting for SSH"
        sleep "${WAIT_SSH_POLL:-10}"
    done
    fail_vm $EXIT_SETUP "VM not reachable over SSH after ${WAIT_SSH_SECS:-600} s"
}

dlvm_family() {  # the newest Deep Learning VM family (IMAGE_FAMILY overrides): the base of our image
    [[ -n ${IMAGE_FAMILY:-} ]] && { echo "$IMAGE_FAMILY"; return; }
    local fam
    # Ubuntu 24.04 first: a ThunderKittens library built on a newer host needs its glibc (2.38+).
    for os_re in 2404 2204; do
        fam=$(gcloud compute images list --project "$DLVM_PROJECT" --no-standard-images \
                --filter="family~^common-cu1[2-9][0-9]+-ubuntu-$os_re" \
                --sort-by=~creationTimestamp --limit=1 --format="value(family)")
        [[ -n $fam ]] && break
    done
    [[ -n $fam ]] || die "no Deep Learning VM image family found; set IMAGE_FAMILY"
    echo "$fam"
}

image_family() {  # the family `up` boots
    if [[ $IMAGE_SOURCE == baked ]]; then echo "$BAKED_FAMILY"; else dlvm_family; fi
}

image_project() {
    [[ -n ${IMAGE_PROJECT:-} ]] && { echo "$IMAGE_PROJECT"; return; }
    if [[ $IMAGE_SOURCE == baked ]]; then gcloud config get-value project 2>/dev/null; else echo "$DLVM_PROJECT"; fi
}

image_name() {  # the image the family points to now (the newest baked one; DLVM images are rebuilt every few weeks)
    local n
    n=$(gcloud compute images describe-from-family "$1" --project "$(image_project)" --format='value(name)' 2>/dev/null) || true
    [[ -n $n ]] || die "no image in family $1 (project $(image_project)): bake one (volta-proved-kernels: scripts/h100_session.sh image), or IMAGE_SOURCE=dlvm"
    echo "$n"
}

image_base() {  # image_base NAME: the Deep Learning VM family NAME was made from (the rehearsal's stand-in follows it)
    if [[ $IMAGE_SOURCE == baked ]]; then
        gcloud compute images describe "$1" --project "$(image_project)" --format='value(labels.base-family)'
    else
        image_family
    fi
}

# A paid VM starts only after a rehearsal in the docker copy of the same image passed for the code
# shipped: REHEARSAL_KEY (set by the driver that ships; default this repository's HEAD) plus the image.
rehearsal_key() {
    local own r c
    own=fl-$(git -C "$ROOT" rev-parse --short=12 HEAD)
    if [[ -n ${REHEARSAL_KEY:-} ]]; then
        # a key set from outside (volta-proved-kernels: vpk-<commit>-fl-<commit>) must name exactly what runs
        [[ $REHEARSAL_KEY == *"$own"* ]] || die "REHEARSAL_KEY $REHEARSAL_KEY does not name this commit ($own)"
        for r in ${PAID_REPOS:+${PAID_REPOS//:/ }}; do
            c=$(git -C "$r" rev-parse --short=12 HEAD) || die "cannot read the commit of $r"
            [[ $REHEARSAL_KEY == *"$c"* ]] || die "REHEARSAL_KEY $REHEARSAL_KEY does not name $r's commit $c"
        done
    fi
    echo "${REHEARSAL_KEY:-$own}_$1"
}
# Both are needed: KEY.ok (docker rehearsal: the whole session on the local GPU) and KEY.cpu.ok
# (cpucheck: setup, downloads and builds on the real image in the cloud).
# require_clean WHAT: this repository and every one in PAID_REPOS (colon-separated; volta-proved-kernels adds itself)
# have no uncommitted or untracked changes: the stamps name commits, so what runs must be exactly those commits
# (the driver scripts run from the working tree). Pipeline outputs (results/, docs/report/) are left out.
require_clean() {
    local r d
    for r in "$ROOT" ${PAID_REPOS:+${PAID_REPOS//:/ }}; do
        d=$(git -C "$r" status --porcelain -- . ':(exclude)results' ':(exclude)docs/report' 2>&1) \
            || die "$1: cannot read the git state of $r"
        [[ -z $d ]] || die "$1: uncommitted changes in $r (the stamps would not cover what runs): $(head -5 <<<"$d" | tr '\n' ' ')"
    done
}
# no_rehearsal_settings: REHEARSAL_* settings (fault injection, caches) never reach a paid run
no_rehearsal_settings() {
    local v; v=$(compgen -e | grep -E '^REHEARSAL_' | grep -vxE 'REHEARSAL_(DIR|KEY)' || true)
    [[ -z $v ]] || die "rehearsal settings in the environment of a paid run: $(tr '\n' ' ' <<<"$v")(unset them)"
}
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
    VM_HELD=1
    wait_ssh
    if [[ $IMAGE_SOURCE == baked ]]; then
        # the stand-in for our image: the same bake (no driver: the host's), then setup takes the baked path
        local name; name=$(image_name "$BAKED_FAMILY")
        log "docker: baking the stand-in for $name in the container"
        BAKE_LOG_DIR=$ROOT/build/image/docker-$name
        rm -rf "${BAKE_LOG_DIR:?}"; mkdir -p "$BAKE_LOG_DIR"
        export BAKE_LOG_DIR
        bake_steps none "image=$name" "stand_in=docker $img" \
            || { fetch_bake_logs; die "docker: bake failed (logs in $BAKE_LOG_DIR)"; }
        fetch_bake_logs
        bake_run finalize 'bash ~/bin/vm_bake.sh finalize' || die "docker: finalize failed"
    fi
    setup
}

# One EXIT trap for every command: `up` deletes a VM it created but could not finish setting up (also on Ctrl-C,
# also a Flex-start request still pending: its zone is recorded before the create); `all` and cpucheck delete it
# in any case (DOWN_ON_EXIT=1, after EXIT_HOOK, e.g. fetching logs). A deletion that cannot be confirmed is
# reported loudly and the exit status is not 0.
UP_IN_PROGRESS=0 DOWN_ON_EXIT=0 EXIT_HOOK="" INTERRUPTED=0 CLEANING=0
on_exit() {
    local rc=$?
    # a second Ctrl-C/TERM must not abort the deletion half way (it did: one delete call, STATE left, no message)
    trap '' INT TERM HUP
    CLEANING=1
    trap - EXIT
    ((INTERRUPTED && rc == 0)) && rc=130
    # exit 1 means "trials failed" once a VM exists; a die or an errexit abort is a broken VM (or a lost one)
    if ((rc == 1 && VM_HELD && !TRIALS_FAILED)); then
        if vm_alive; then rc=$EXIT_SETUP; else rc=$EXIT_LOST; fi
        log "failed with a VM there: exit $rc"
    fi
    if ((DOWN_ON_EXIT)) || { ((UP_IN_PROGRESS)) && ((rc != 0)) && [[ ${KEEP_FAILED_VM:-0} != 1 ]]; }; then
        ((UP_IN_PROGRESS && !DOWN_ON_EXIT)) && log "up failed (exit $rc): deleting the VM it created"
        [[ -n $EXIT_HOOK ]] && { $EXIT_HOOK || true; }
        log "cleaning up"
        if ! cmd_down; then
            log "ERROR: COULD NOT CONFIRM THAT $VM_NAME IS DELETED: check 'gcloud compute instances list' NOW"
            ((rc)) || rc=1
        fi
    fi
    exit $rc
}
trap on_exit EXIT
on_signal() { ((CLEANING)) && return 0; INTERRUPTED=1; log "interrupted ($1)"; exit 130; }    # then the EXIT trap
trap 'on_signal INT' INT; trap 'on_signal TERM' TERM; trap 'on_signal HUP' HUP

cmd_up() {
    if [[ $TARGET == docker ]]; then UP_IN_PROGRESS=1; docker_up; UP_IN_PROGRESS=0; return; fi
    local project fam zones proj img
    project=$(gcloud config get-value project 2>/dev/null)
    [[ -n $project ]] || die "no default project: gcloud config set project <id>"
    fam=$(image_family); proj=$(image_project); img=$(image_name "$fam")
    local prov extra=()
    case $PROVISIONING in
        spot) prov=(--provisioning-model SPOT --instance-termination-action DELETE) ;;
        flex) prov=(--provisioning-model FLEX_START --instance-termination-action DELETE
                    --reservation-affinity none --request-valid-for-duration "$FLEX_WAIT") ;;
        *) die "PROVISIONING must be flex or spot" ;;
    esac
    if [[ $CPU_ONLY == 1 ]]; then
        # no GPU, no driver install; Spot: a few cents an hour, deleted on preemption
        prov=(--provisioning-model SPOT --instance-termination-action DELETE)
        PROVISIONING=spot
    else
        no_rehearsal_settings
        require_clean "a paid VM"
        require_rehearsal "$img"
        extra=(--maintenance-policy TERMINATE)
        # the Deep Learning VM installs its driver at first boot if asked; our image has its own (and must keep it)
        [[ $IMAGE_SOURCE == dlvm ]] && extra+=(--metadata install-nvidia-driver=True)
    fi
    log "project $project, image $proj/$fam ($img), $MACHINE_TYPE, $PROVISIONING, max run $MAX_RUN"

    if [[ -n ${ZONE:-} ]]; then
        zones=$ZONE
    elif [[ $CPU_ONLY == 1 ]]; then
        zones=${CPU_ZONES:-"us-central1-a us-central1-b us-central1-c us-central1-f"}
    elif [[ -z $REGIONS_GIVEN ]] && zones=$(python3 "$ROOT/scripts/remote/gcp_prices.py" \
            --machine-type "$MACHINE_TYPE" --regions "$PRICE_REGIONS" --zones 2>/dev/null) && [[ -n $zones ]]; then
        log "zones, cheapest Spot first: $(tr '\n' ' ' <<<"$zones")(details: $0 prices --regions $PRICE_REGIONS)"
    else
        [[ -n $REGIONS_GIVEN ]] || log "no prices available (Cloud Billing API?), using REGIONS order"
        zones=""
        for r in $REGIONS; do
            zones+=" $(gcloud compute machine-types list --filter="name=$MACHINE_TYPE AND zone~^$r-" \
                        --format="value(zone)" | tr '\n' ' ')"
        done
    fi
    [[ -n ${zones// /} ]] || die "$MACHINE_TYPE is not offered in: $REGIONS"
    # the VM's service account may delete the VM itself (volta-proved-kernels' idle watchdog; cpucheck proves it)
    UP_IN_PROGRESS=1
    create_vm "$img" "$proj" "$zones" "${prov[@]}" "${extra[@]}" --scopes=default,compute-rw
    wait_ssh
    setup
    UP_IN_PROGRESS=0
}

# no_vm_left: refuse to create a VM while one of this name exists anywhere or STATE remembers one (a leaked VM
# would hold the only GPU of the GPUS_ALL_REGIONS quota, and every create would look like "no capacity")
no_vm_left() {
    local z
    [[ ! -f $STATE ]] || die "$STATE remembers a VM in $(cat "$STATE"): '$0 down' first"
    z=$(find_vm_zones) || die "cannot list the project's instances (gcloud)"
    [[ -z $z ]] || die "a VM named $VM_NAME already exists in $(tr '\n' ' ' <<<"$z"): '$0 down' first"
}
find_vm_zones() { timeout 120 gcloud compute instances list --filter="name=$VM_NAME" --format='value(zone.basename())'; }

# delete_vm ZONE: delete VM_NAME there (also a pending Flex-start request) and its disk; 0 only once the VM is
# confirmed gone. DELETE_TRIES (5) attempts.
delete_vm() {
    local z=$1 i st
    for ((i = 1; i <= ${DELETE_TRIES:-5}; i++)); do
        timeout 900 gcloud compute instances delete "$VM_NAME" --zone "$z" --quiet >/dev/null 2>&1 || true
        st=$(vm_status "$z")
        if [[ $st == GONE ]]; then
            # the boot disk goes with the VM; one that never booted may leave it behind
            timeout 300 gcloud compute disks delete "$VM_NAME" --zone "$z" --quiet >/dev/null 2>&1 || true
            return 0
        fi
        log "$VM_NAME in $z not deleted yet ($st), attempt $i"
        sleep "${DELETE_RETRY_SLEEP:-15}"
    done
    return 1
}

# create_vm IMAGE PROJECT "ZONES" ARGS...: create VM_NAME in the first zone that has capacity. The zone is written
# to STATE before each create, so an interrupted create (or a Flex-start request granted after gcloud gave up) is
# still found by `down`; a failed zone's request is withdrawn and confirmed gone before the next zone is tried.
# No zone: exit EXIT_NO_CAPACITY.
# Only a zone without capacity (stockout, resource pool exhausted, a Flex-start request not granted in time) counts
# as "no capacity": quota, permission, a missing image or a bad flag would fail the same way for 12 hours of retry.
CAPACITY_RE='ZONE_RESOURCE_POOL_EXHAUSTED|STOCKOUT|does not have enough resources|resource pool exhausted|not enough resources available|request.*(could not be|was not) (fulfilled|satisfied)|FLEX_START.*(unavailable|not available)|resources (are|is) (currently )?(not available|unavailable)'
create_vm() {
    local img=$1 proj=$2 zones=$3 z created="" errf rc capacity=0 other=""; shift 3
    no_vm_left
    errf=$(mktemp)
    for z in $zones; do
        log "trying $z"
        echo "$z" >"$STATE"
        rc=0
        # no Secure Boot: modules are Ubuntu-signed today, but a self-built one must still load
        : >"$errf"
        VM_SH_TIMEOUT=5400 BOUNDED_ERR=$errf bounded gcloud compute instances create "$VM_NAME" --zone "$z" \
            --machine-type "$MACHINE_TYPE" \
            "$@" \
            --max-run-duration "$MAX_RUN" \
            --image "$img" --image-project "$proj" \
            --boot-disk-size "${DISK_GB}GB" --boot-disk-type pd-balanced \
            --no-shielded-secure-boot \
            --network-interface=network=default,nic-type=GVNIC \
            --metadata-from-file startup-script="$ROOT/scripts/remote/vm_guest.sh" \
            --labels purpose=fusion-lab || rc=$?
        cat "$errf" >&2
        if ((rc == 0)); then
            created=$z
            VM_HELD=1
            break
        fi
        if ((rc == 255)) || grep -qiE "$CAPACITY_RE" "$errf"; then
            capacity=1; log "no capacity in $z"
        else
            other+="$z: $(grep -iE 'error|quota|denied|not found|invalid' "$errf" | head -2 | tr '\n' ' ')"$'\n'
            log "create failed in $z, not for capacity (exit $rc)"
        fi
        # A Flex-start request can outlive gcloud's wait and still be granted later: withdraw it,
        # or it would become a second, untracked VM.
        delete_vm "$z" || die "the request in $z could not be confirmed withdrawn: not trying another zone ($STATE kept; '$0 down')"
        rm -f "$STATE"
    done
    rm -f "$errf"
    if [[ -z $created ]]; then
        # some zone lacked capacity: worth another try later; every zone failed otherwise: needs a fix
        ((capacity)) && fail $EXIT_NO_CAPACITY "could not create the VM in any zone (no capacity)"
        fail 1 "could not create the VM, not for capacity (quota? permission? image? a leaked VM holding the quota?):"$'\n'"$other"
    fi
    log "created $VM_NAME in $created"
}

setup() {  # every failure: EXIT_SETUP (the VM is broken: a fix is needed), or EXIT_LOST if the VM is gone
    log "setting up the VM"
    # 1. no automatic upgrades, apt lock free, driver packages held (also done at boot by the startup-script)
    { vm_sh "mkdir -p bin" && vm_put bin "$ROOT/scripts/remote/vm_guest.sh"; } || sdie "copying vm_guest.sh failed"
    VM_SH_TIMEOUT=1500 rssh 'chmod +x ~/bin/vm_guest.sh && sudo LOCK_WAIT=900 bash ~/bin/vm_guest.sh prepare' \
        || sdie "VM preparation failed (automatic upgrades, apt lock, package holds): see above"
    # A baked image (its manifest is there) installs nothing: imagecheck below proves it holds what the pins say
    local baked=0
    if rssh "test -s $MANIFEST"; then
        baked=1
        log "baked image $(rssh "sed -n 's/^image=//p' $MANIFEST"): no installs, checking it against the pins"
    elif [[ $IMAGE_SOURCE == baked ]]; then
        sdie "no $MANIFEST on the VM, but IMAGE_SOURCE=baked: not booted from a baked image (IMAGE_SOURCE=dlvm for the Deep Learning VM)"
    else
        # 2. packages; gcc and Python's headers: Triton (Inductor) compiles a small C module against Python.h;
        #    bzip2 (micromamba, NVBit) and libzstd-dev (Accel-Sim's trace post-processor) for volta-proved-kernels
        VM_SH_TIMEOUT=1800 rssh "dpkg -s $APT_PACKAGES >/dev/null 2>&1 || {
              sudo apt-get -o DPkg::Lock::Timeout=600 update -q &&
              sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -yq $APT_PACKAGES; }
              dpkg -s $APT_PACKAGES >/dev/null" || sdie "apt-get install $APT_PACKAGES failed"
        rssh "command -v uv >/dev/null || curl -LfsS https://astral.sh/uv/$UV_VERSION/install.sh | sh" || sdie "uv install failed"
    fi
    rssh 'uv --version' || sdie "uv not on PATH"
    if [[ $CPU_ONLY == 1 ]]; then
        log "CPU_ONLY: no GPU setup"
        ((baked)) && { imagecheck || sdie "the baked image does not match the pins (see above): rebake"; }
        rssh '~/bin/vm_guest.sh sysinfo setup' >&2 || true
        return 0
    fi
    # 3. The Deep Learning VM may still be installing the driver on first boot.
    VM_SH_TIMEOUT=900 rssh 'for i in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done; nvidia-smi' \
        || sdie "nvidia-smi fails on the VM (driver not loaded?)"
    # the baked image: driver $NVIDIA_DRIVER loaded (nvidia-smi), libraries, kernel, CUDA env (nvcc builds, ncu runs)
    ((baked)) && { imagecheck || sdie "the baked image does not match the pins (see above): rebake"; }

    # Nsight Compute needs the GPU performance counters, which the driver restricts to root by
    # default. Open them to all users; this needs a driver reload, or a reboot if that fails.
    if [[ $TARGET == docker ]]; then
        log "docker: performance counters follow the host driver"
    elif ! rssh 'grep -q "RmProfilingAdminOnly: 0" /proc/driver/nvidia/params'; then
        log "opening GPU performance counters to non-root users"
        rssh 'echo "options nvidia NVreg_RestrictProfilingToAdminUsers=0" | sudo tee /etc/modprobe.d/nvidia-profiling.conf >/dev/null' \
            || sdie "cannot write /etc/modprobe.d/nvidia-profiling.conf"
        if ! rssh 'sudo systemctl stop nvidia-persistenced 2>/dev/null; { sudo modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia && sudo modprobe nvidia && sudo modprobe nvidia_uvm; }; rc=$?; sudo systemctl start nvidia-persistenced 2>/dev/null; exit $rc'; then
            log "driver reload failed, rebooting"
            rssh 'sudo reboot' || true
            sleep 30
            wait_ssh
        fi
        # ncu trials (and volta-proved-kernels' profiles) would all fail: the session cannot do its job
        rssh 'grep -q "RmProfilingAdminOnly: 0" /proc/driver/nvidia/params' \
            || sdie "GPU performance counters still restricted to root: ncu cannot profile"
    fi
    rssh 'echo "ncu: $(command -v ncu || ls /usr/local/cuda/bin/ncu 2>/dev/null || echo none on PATH)";
          nvcc --version 2>/dev/null | tail -1 || echo "warning: nvcc not found";
          echo "nvidia-fabricmanager: $(systemctl is-active nvidia-fabricmanager 2>/dev/null) (no NVSwitch on a 1-GPU VM: it has nothing to manage)"' || true
    # 4. snapshot of the prepared machine (driver, packages, held packages) for later comparison
    rssh '~/bin/vm_guest.sh sysinfo setup' >&2 || true
    # a GPU that does not work right after setup: a broken host or image; not reset here (`retry` must not
    # re-buy in a loop on a broken image): EXIT_SETUP
    rssh '~/bin/vm_guest.sh probe' || sdie "GPU probe fails right after setup"
}

imagecheck() {  # vm_guest.sh imagecheck against this script's pins (driver, apt packages)
    rssh "APT_PACKAGES='$APT_PACKAGES' KERNEL_PIN='$KERNEL_PIN' UV_VERSION='$UV_VERSION' bash ~/bin/vm_guest.sh imagecheck $NVIDIA_DRIVER" >&2
}

# vm_try CMD: rssh CMD, once more after a connection failure (255); still 255: the VM is lost (gone, or alive but
# not answering for minutes: either way it cannot be used), exit EXIT_LOST. Otherwise CMD's status.
vm_try() {
    local rc=0
    rssh "$1" || rc=$?
    ((rc == 255)) || return $rc
    log "no connection to the VM: trying again in 30 s"
    sleep "${RETRY_SLEEP:-30}"
    rc=0; rssh "$1" || rc=$?
    ((rc == 255)) && fail $EXIT_LOST "the VM does not answer ($(vm_status "$(zone)"))"
    return $rc
}

# gpu_ok LABEL: 0 the GPU works in a new process, or vm_guest.sh recover brought it back; 1 the GPU is dead.
# A probe that cannot reach the VM is not a dead GPU (vm_try: EXIT_LOST).
# The probe runs under the step lock (~/.vm_step.lock): never next to a step still running on the VM.
gpu_ok() {
    VM_SH_TIMEOUT=1200 vm_try 'flock -w 600 ~/.vm_step.lock ~/bin/vm_guest.sh probe' >&2 && return 0
    VM_SH_TIMEOUT=1800 vm_try "flock -w 600 ~/.vm_step.lock ~/bin/vm_guest.sh recover $(printf '%q' "$1")" >&2
}

cmd_reset() {
    if [[ $TARGET == docker ]]; then
        log "docker: restarting container $VM_NAME (stands in for a VM reset)"
        docker restart "$VM_NAME" >/dev/null || sdie "docker restart failed"
        vm_sh 'rm -f ~/.vm_guest_fake_dead' || sdie "container not answering after the restart"
    else
        log "resetting $VM_NAME in $(zone) (hard reset; the disk stays)"
        timeout 600 gcloud compute instances reset "$VM_NAME" --zone "$(zone)" --quiet || sdie "the VM reset failed"
    fi
    sleep "${RESET_SLEEP:-20}"
    wait_ssh
    setup
}

machine_slug() {  # slug of the remote GPU, as the pipeline computes it (after the GPU probe passed)
    local slug rc=0
    slug=$(vm_try "cd $REMOTE_DIR && FUSION_LAB_DTYPE=$DTYPE uv run --quiet python -c 'from fusion_lab import pipeline as P; print(P.machine_slug())'" | tail -1) || rc=$?
    ((rc == EXIT_LOST)) && exit $EXIT_LOST
    ((rc == 0)) || fail $EXIT_PREFLIGHT "the pipeline cannot name the machine (exit $rc)"
    [[ $slug =~ ^[a-z0-9-]+$ ]] || fail $EXIT_PREFLIGHT "could not determine the remote machine name (got '$slug')"
    # unknown-gpu: PyTorch on the VM sees no GPU (session 3 wrote a whole run of failed trials there)
    [[ $slug == unknown-gpu* ]] && fail $EXIT_PREFLIGHT "PyTorch on the VM sees no GPU (machine name '$slug')"
    echo "$slug"
}

# ship_code: the committed HEAD as a git bundle, cloned on the VM; results already on the VM stay; uv sync; the
# prebuilt ThunderKittens library. Needs no GPU. Failures: EXIT_SETUP (EXIT_LOST if the VM is gone).
ship_code() {
    [[ -z $(git -C "$ROOT" status --porcelain -- fusion_lab scripts pyproject.toml uv.lock) ]] \
        || log "warning: uncommitted changes in fusion_lab/, scripts/ or the lock file are not shipped"
    local tmp; tmp=$(mktemp -d)
    local branch; branch=$(git -C "$ROOT" branch --show-current)
    git -C "$ROOT" bundle create "$tmp/repo.bundle" HEAD ${branch:+"$branch"} >/dev/null 2>&1 \
        || { rm -rf "$tmp"; die "git bundle failed (a shallow clone? run: git fetch --unshallow)"; }
    log "shipping $(git -C "$ROOT" rev-parse --short HEAD)"
    vm_put . "$tmp/repo.bundle" || { rm -rf "$tmp"; sdie "copying the code to the VM failed"; }
    rm -rf "$tmp"
    VM_SH_TIMEOUT=1800 rssh "set -e; rm -rf $REMOTE_DIR.new; git clone -q repo.bundle $REMOTE_DIR.new;
          if [ -d $REMOTE_DIR/results ]; then cp -a $REMOTE_DIR/results/. $REMOTE_DIR.new/results/; fi;
          rm -rf $REMOTE_DIR; mv $REMOTE_DIR.new $REMOTE_DIR;
          cd $REMOTE_DIR && uv sync --quiet" || sdie "unpacking the code or uv sync failed on the VM"
    # The prebuilt ThunderKittens library, if any; the VM keeps it if it loads there, else rebuilds.
    if [[ -f $ROOT/build/tk/libfl_tk_sm90a.so ]]; then
        log "shipping build/tk ($(python3 -c "import json; print(json.load(open('$ROOT/build/tk/build.json'))['nvcc'])" 2>/dev/null))"
        tar -C "$ROOT" -czf - build/tk | vm_sh "tar -C $REMOTE_DIR -xzf -" || sdie "shipping build/tk failed"
    fi
    [[ $BAKING == 1 || ${SHIP_TK:-1} == 0 ]] && return 0   # the bake: the venv only
    VM_SH_TIMEOUT=1800 rssh "$(remote_env) cd $REMOTE_DIR && uv run scripts/7_thunderkittens/build_tk.py --ensure" >&2 \
        || log "warning: no usable ThunderKittens library; own_tk trials will fail"
}

# ship_results SLUG: results collected for this machine before go back to the VM, so a resumed run skips the
# trials already done AT THIS COMMIT (collect.py --same-commit: trials of any other commit, e.g. the committed
# results of an earlier session, are measured again). FRESH=1: start from nothing (the VM's copy removed too).
ship_results() {
    local slug=$1
    if [[ ${FRESH:-0} == 1 ]]; then
        log "FRESH=1: results/$slug removed on the VM, local results not shipped"
        rssh "rm -rf $REMOTE_DIR/results/$slug $REMOTE_DIR/docs/report/$slug" || sdie "removing results/$slug on the VM failed"
    elif [[ -d $ROOT/results/$slug ]]; then
        log "shipping results/$slug (resume: only trials of $(git -C "$ROOT" rev-parse --short HEAD) count as done)"
        tar -C "$ROOT" -czf - "results/$slug" | vm_sh "tar -C $REMOTE_DIR -xzf -" || sdie "shipping results/$slug failed"
    fi
}

cmd_fetch() {  # fetch [SLUG]: results/SLUG and docs/report/SLUG home (3 attempts); fails loudly
    local slug=${1:-} i
    [[ -n $slug ]] || slug=$(machine_slug)
    [[ $slug =~ ^[a-z0-9-]+$ ]] || die "bad machine name '$slug'"
    log "fetching results/$slug and docs/report/$slug"
    # under the step lock (a collect still running after a dropped connection writes into them: tar exits 1 on
    # "file changed as we read it"); into a temp dir, then each folder replaces the local one as a whole (a merge
    # kept the outputs of trials that failed this time next to a trials.json saying they failed)
    local tmp d rcs
    mkdir -p "$ROOT/build"
    for i in 1 2 3; do
        tmp=$(mktemp -d "$ROOT/build/fetch.XXXXXX")
        rcs=(0 0)
        VM_SH_TIMEOUT=1200 vm_sh "cd $REMOTE_DIR && flock -w 900 ~/.vm_step.lock sh -c 'd=\$(ls -d results/$slug docs/report/$slug 2>/dev/null); tar -czf - \${d:--T /dev/null}'" \
            | tar -C "$tmp" -xzf - || rcs=("${PIPESTATUS[@]}")
        if ((rcs[0] == 0 && rcs[1] == 0)); then
            for d in "results/$slug" "docs/report/$slug"; do
                [[ -d $tmp/$d ]] || continue
                mkdir -p "$(dirname "$ROOT/$d")"
                rm -rf "$ROOT/$d.old"; [[ -e $ROOT/$d ]] && mv "$ROOT/$d" "$ROOT/$d.old"
                mv "$tmp/$d" "$ROOT/$d" && rm -rf "$ROOT/$d.old"
            done
            rm -rf "$tmp"
            fetch_sys
            return 0
        fi
        rm -rf "$tmp"
        log "fetch attempt $i failed (ssh/tar exit ${rcs[0]}, local tar ${rcs[1]})"
        sleep "${RETRY_SLEEP:-30}"
    done
    # the last attempt could not connect: the VM is lost for us (as vm_try), else something is broken on it
    ((rcs[0] == 255)) && fail $EXIT_LOST "the VM does not answer ($(vm_status "$(zone)")): fetching results/$slug failed"
    fail_vm $EXIT_SETUP "fetching results/$slug failed 3 times"
}

fetch_sys() {  # the VM's system snapshots (~/sys, vm_guest.sh sysinfo) into build/vm_sys/
    mkdir -p "$ROOT/build/vm_sys"
    vm_sh 'cd ~ && if [ -d sys ]; then tar -czf - sys; else tar -czf - -T /dev/null; fi' 2>/dev/null \
        | tar -C "$ROOT/build/vm_sys" --strip-components=1 -xzf - 2>/dev/null || true
}

# environment for pipeline commands on the VM. NCU: on our image the CUDA env's pinned Nsight Compute (the
# manifest's ncu_path, env/cuda.txt of volta-proved-kernels), never the image's /usr/local/cuda one; elsewhere
# (IMAGE_SOURCE=dlvm, the rehearsal without volta-proved-kernels) the ncu on PATH.
remote_env() {
    echo "export FUSION_LAB_DTYPE=$DTYPE;"' export PATH=$PATH:/usr/local/cuda/bin; NCU=$(sed -n "s/^ncu_path=//p" '"$MANIFEST"' 2>/dev/null); [ -n "$NCU" ] || NCU=$(command -v ncu || true); if [ -n "$NCU" ]; then export NCU; else unset NCU; fi;'
}

# ncu_preflight: the pipeline's ncu (remote_env) profiles a PyTorch kernel here and reports a number. ncu exits 0
# when it profiled nothing or a metric is n/a, so the CSV is read. On our image the ncu must be the manifest's.
ncu_preflight() {
    local out want path rc=0
    # vm_try: a connection failure is EXIT_LOST, not an empty manifest (exit 3)
    path=$(vm_try "sed -n 's/^ncu_path=//p' $MANIFEST 2>/dev/null; true" | tail -1)
    want=$(vm_try "sed -n 's/^ncu_version=//p' $MANIFEST 2>/dev/null; true" | tail -1)
    [[ -z $path || -n $want ]] || fail $EXIT_PREFLIGHT "the image's manifest names ncu_path but no ncu_version: rebake"
    if [[ -z $path ]]; then
        [[ $TARGET == gcp && $IMAGE_SOURCE == baked ]] \
            && fail $EXIT_PREFLIGHT "the image's manifest names no ncu_path (baked without volta-proved-kernels' CUDA env?): rebake"
        rssh "$(remote_env) [ -n \"\${NCU:-}\" ]" || { log "warning: no ncu on the VM: ncu_* trials will fail"; return 0; }
        log "warning: no pinned ncu in this image (IMAGE_SOURCE=dlvm or a rehearsal without volta-proved-kernels): the ncu on PATH"
    fi
    out=$(VM_SH_TIMEOUT=900 vm_try "$(remote_env) cd $REMOTE_DIR && echo \"NCU=\$NCU\" && \"\$NCU\" --version | tail -1 &&
          timeout 600 \"\$NCU\" --metrics gpu__time_duration.sum --csv --page raw --print-units base -c 1 \
              uv run --quiet python -c 'import torch; a = torch.ones(256, 256, device=\"cuda\"); print((a @ a).sum().item())'" 2>&1) || rc=$?
    ((rc == EXIT_LOST)) && exit $EXIT_LOST
    ((rc == 0)) || { echo "$out" | tail -20 >&2; fail $EXIT_PREFLIGHT "ncu failed (exit $rc; ncu trials would all fail)"; }
    if [[ -n $path ]]; then
        { grep -qx "NCU=$path" <<<"$out" && grep -qF "$want" <<<"$out"; } \
            || { echo "$out" | head -3 >&2; fail $EXIT_PREFLIGHT "the pipeline's ncu is not the image's pinned Nsight Compute $want ($path)"; }
    fi
    python3 -c '
import csv, io, sys
rows = [r for r in csv.DictReader(io.StringIO("\n".join(l for l in sys.stdin.read().splitlines() if l.startswith("\""))))
        if r.get("ID", "").isdigit()]
ok = [r for r in rows if r.get("gpu__time_duration.sum", "").replace(",", "").replace(".", "", 1).isdigit()]
sys.exit(0 if ok else 1)' <<<"$out" \
        || { echo "$out" | tail -20 >&2; fail $EXIT_PREFLIGHT "ncu profiled no kernel or got no metric value (ncu trials would all fail)"; }
    log "ncu preflight passed: $(grep -m1 '^NCU=' <<<"$out"), $(grep -m1 -i 'version' <<<"$out")"
}

# check_fresh SLUG MODELS IMPLS: every trial of this run was measured by this commit (collect.py --same-commit
# writes run.json); a trial skipped as "done" from another commit would fail it
check_fresh() {
    vm_try "cd $REMOTE_DIR && python3 scripts/3_pipeline/check_fresh.py results/$1 --models $2 --impls $3" >&2
}

# run: the pipeline, one collect per model and implementation. Exit status: 0 every trial ok; 1 some trials
# failed (recorded in trials.json); EXIT_LOST, EXIT_PREFLIGHT, EXIT_GPU_DEAD (see the top).
cmd_run() {
    local slug models quick=(--same-commit) failed=0 rc
    ship_code
    [[ ${QUICK:-0} == 1 ]] && quick+=(--quick)
    quick+=(--profile "$PROFILE")
    [[ ${RETRY_FAILED:-0} == 1 ]] && quick+=(--retry-failed)
    # Preflight: the GPU works and PyTorch opens it, else every trial would fail (session 3: ~25 min of
    # "CUDA unknown error" trials, and a ThunderKittens warning that hid it). The probe comes first: a GPU that
    # died since the last step is EXIT_GPU_DEAD (reset), not a preflight failure.
    gpu_ok preflight-fusion || { fetch_sys; fail $EXIT_GPU_DEAD "GPU dead before the pipeline"; }
    slug=$(machine_slug)
    ship_results "$slug"
    vm_try "cd $REMOTE_DIR && uv run --quiet python -c 'import torch; torch.cuda.init(); print(\"torch\", torch.__version__, \"on\", torch.cuda.get_device_name())'" >&2 \
        || { rssh '~/bin/vm_guest.sh sysinfo preflight-torch' >&2 || true; fetch_sys; fail $EXIT_PREFLIGHT "PyTorch cannot open the GPU"; }
    ncu_preflight
    # Fail fast on the kernels nothing else has run yet: correctness of every TK GEMM and attention layout.
    # A failure here only affects own_tk (the GPU itself was checked above).
    log "ThunderKittens preflight (check_tk.py --no-bench)"
    VM_SH_TIMEOUT=1800 vm_try "$(remote_env) cd $REMOTE_DIR && uv run scripts/7_thunderkittens/check_tk.py --no-bench" >&2 \
        || log "warning: ThunderKittens check failed; own_tk results will be marked failed"
    models=${MODELS:-$(vm_try "cd $REMOTE_DIR && uv run --quiet python -c 'from fusion_lab import pipeline as P; print(*P.MODELS)'" 2>/dev/null | tail -1)}
    [[ -n $models ]] || fail_vm $EXIT_SETUP "cannot list the pipeline's models"
    log "machine $slug, models: $models"
    local all_impls=""
    for model in $models; do
        local impls
        impls=${IMPLS:-$(vm_try "cd $REMOTE_DIR && uv run --quiet python -c 'from fusion_lab import pipeline as P; print(*P.impls(\"$model\"))'" 2>/dev/null | tail -1)}
        [[ -n $impls ]] || fail_vm $EXIT_SETUP "cannot list the implementations of $model"
        all_impls+=" $impls"
        for impl in $impls; do
            log "collect: $model / $impl ($PROFILE, $DTYPE)"
            rc=0; remote_step "collect $model/$impl" "${COLLECT_TIMEOUT:-10800}" \
                "$(remote_env) cd $REMOTE_DIR && uv run scripts/3_pipeline/collect.py --model $model --impl $impl ${quick[*]}" || rc=$?
            case $rc in
                0) ;;
                255) [[ $(vm_status "$(zone)") == GONE ]] && fail $EXIT_LOST "VM gone during $model/$impl"
                     failed=1; log "connection lost during $model/$impl: waiting for the step on the VM to end"
                     # the collect may still run there: fetch and probe only once it let go of the step lock;
                     # no connection twice: the VM is lost (vm_try, exit 2)
                     VM_SH_TIMEOUT=$((${COLLECT_TIMEOUT:-10800} + 600)) vm_try "flock -w ${COLLECT_TIMEOUT:-10800} ~/.vm_step.lock true" \
                         || fail_vm $EXIT_SETUP "the step lock on the VM was not released after $model/$impl" ;;
                *) failed=1; log "some $model/$impl trials failed (exit $rc, recorded in trials.json)" ;;
            esac
            cmd_fetch "$slug"
            # a GPU that died during the step failed its trials: reset and re-run them (RETRY_FAILED=1)
            gpu_ok "after-$model-$impl" || fail $EXIT_GPU_DEAD "GPU dead after $model/$impl"
        done
    done
    log "report"
    remote_step report 3600 "$(remote_env) cd $REMOTE_DIR && uv run scripts/3_pipeline/report.py --collect none" || failed=1
    cmd_fetch "$slug"
    check_fresh "$slug" "$(tr -s ' \n' ' ' <<<"$models")" "$(tr ' ' '\n' <<<"$all_impls" | sort -u | grep . | tr '\n' ' ')" \
        || { log "error: results of another commit were counted as this run's (see above)"; failed=1; }
    log "done: results/$slug, docs/report/$slug"
    TRIALS_FAILED=$failed
    return $failed
}

cmd_exec() {
    [[ $# -gt 0 ]] || die "usage: $0 exec -- CMD..."
    local slug
    ship_code
    gpu_ok preflight-exec || fail $EXIT_GPU_DEAD "GPU dead"
    slug=$(machine_slug)
    ship_results "$slug"
    rssh "$(remote_env) cd $REMOTE_DIR && $*"
    cmd_fetch "$slug"
}

# down: delete the VM (the zone from ZONE, STATE, and any VM of this name the project lists) and confirm it is gone;
# STATE is removed only then. Exit 1 if a deletion cannot be confirmed.
cmd_down() {
    if [[ $TARGET == docker ]]; then
        log "removing container $VM_NAME"
        docker rm -f "$VM_NAME" >/dev/null 2>&1 || true
        [[ $(vm_status docker) == GONE ]]
        return
    fi
    local zones z bad=0
    zones="${ZONE:-} $(cat "$STATE" 2>/dev/null || true) $(find_vm_zones 2>/dev/null || true)"
    zones=$(tr ' ' '\n' <<<"$zones" | grep . | sort -u | tr '\n' ' ' || true)
    [[ -n ${zones// /} ]] || { log "no VM to delete"; rm -f "$STATE"; return 0; }
    for z in $zones; do
        log "deleting $VM_NAME in $z"
        delete_vm "$z" || { log "ERROR: $VM_NAME in $z: deletion not confirmed"; bad=1; }
    done
    ((bad)) && { log "$STATE kept: run '$0 down' again"; return 1; }
    rm -f "$STATE"
    log "deleted"
}

cmd_status() {
    gcloud compute instances list --filter="name=$VM_NAME" \
        --format="table(name,zone.basename(),status,scheduling.provisioningModel,creationTimestamp)"
}

cmd_all() {
    DOWN_ON_EXIT=1
    cmd_up
    cmd_run
}

# cpucheck: a CPU-only VM from the exact image, setup + downloads + builds, logs home, VM deleted,
# stamp KEY.cpu.ok on success (see the header).
cmd_cpucheck() {
    [[ $TARGET == gcp ]] || die "cpucheck runs on Google Cloud (TARGET=gcp)"
    require_clean "cpucheck (its stamp names the commits)"
    local fam img key
    fam=$(image_family); img=$(image_name "$fam"); key=$(rehearsal_key "$img")
    log "cpucheck $key on $MACHINE_TYPE ($VM_NAME)"
    DOWN_ON_EXIT=1 EXIT_HOOK=fetch_cpucheck_logs
    cmd_up
    # the idle watchdog of a GPU session deletes its VM from inside (vm_guest.sh selfdelete): the VM's service
    # account must be allowed to; a label change needs the same scope and role, without deleting anything
    rssh 'bash ~/bin/vm_guest.sh selftest' || die "the VM cannot change itself through the API: its watchdog could not delete it"
    if [[ -n ${CPUCHECK_DRIVER:-} ]]; then
        log "cpucheck driver: $CPUCHECK_DRIVER"
        bash -c "$CPUCHECK_DRIVER" || die "cpucheck driver failed ($CPUCHECK_DRIVER)"
    else
        ship_code
        rssh "cd $REMOTE_DIR && uv run --quiet python -c 'import torch, jax, fusion_lab; print(\"torch\", torch.__version__, \"jax\", jax.__version__)'" \
            || die "fusion-lab's venv does not import"
    fi
    mkdir -p "$REHEARSAL_DIR"
    date -Is > "$REHEARSAL_DIR/$key.cpu.ok"
    log "cpucheck passed: $REHEARSAL_DIR/$key.cpu.ok"
}

# bake_steps DRIVER K=V...: on a VM (or container) booted from the Deep Learning VM image, everything a session
# would install (vm_bake.sh system, kernels and user; fusion-lab's venv into the uv cache; then BAKE_DRIVER, the
# driver repository's toolchains), then the manifest (K=V plus what the VM reports) and imagecheck. Every step
# runs under bash -x, logged on the VM in ~/.fusion-lab-bake/ and here in BAKE_LOG_DIR. DRIVER=none: no driver
# and no kernel change (the rehearsal's container).
bake_steps() {
    local driver=$1; shift
    { vm_sh 'mkdir -p bin .fusion-lab-bake/manifest.d' \
        && vm_put bin "$ROOT/scripts/remote/vm_guest.sh" "$ROOT/scripts/remote/vm_bake.sh"; } || die "copying the bake scripts failed"
    local x="PS4='+ \${BASH_SOURCE##*/}:\${LINENO}: ' bash -x"
    log "bake: system (driver $driver, apt packages, no automatic upgrades)"
    bake_run system "sudo APT_PACKAGES='$APT_PACKAGES' KERNEL_PIN='$KERNEL_PIN' $x ~/bin/vm_bake.sh system $driver" || return 1
    if [[ $driver != none ]]; then
        log "bake: reboot into the new kernel"
        vm_reboot
        bake_run kernels "sudo APT_PACKAGES='$APT_PACKAGES' KERNEL_PIN='$KERNEL_PIN' $x ~/bin/vm_bake.sh kernels" || return 1
    fi
    bake_run user "UV_VERSION='$UV_VERSION' $x ~/bin/vm_bake.sh user" || return 1
    log "bake: fusion-lab's venv (into the uv cache)"
    SHIP_TK=0 ship_code || return 1
    rssh "cd $REMOTE_DIR && uv run --quiet python -c 'import torch, jax, fusion_lab; print(\"torch\", torch.__version__, \"jax\", jax.__version__)'" >&2 \
        || { log "bake: fusion-lab's venv does not import"; return 1; }
    if [[ -n ${BAKE_DRIVER:-} ]]; then
        log "bake driver: $BAKE_DRIVER"
        ZONE=$(zone) bash -c "$BAKE_DRIVER" || { log "bake driver failed ($BAKE_DRIVER)"; return 1; }
    fi
    local kv=("$@" "image_family=$BAKED_FAMILY" "built=$(date -u +%FT%TZ)" "driver_pin=$driver"
              "fusion_lab_commit=$(git -C "$ROOT" rev-parse HEAD)" "apt_packages=$APT_PACKAGES"
              "kernel_pin=$([[ $driver == none ]] && echo none || echo "$KERNEL_PIN")" "uv_pin=$UV_VERSION")
    bake_run manifest "$x ~/bin/vm_bake.sh manifest $(printf '%q ' "${kv[@]}")" || return 1
    imagecheck_baked
}

imagecheck_baked() {  # imagecheck right after the bake, logged into BAKE_LOG_DIR
    rssh "APT_PACKAGES='$APT_PACKAGES' KERNEL_PIN='$KERNEL_PIN' UV_VERSION='$UV_VERSION' bash ~/bin/vm_guest.sh imagecheck $NVIDIA_DRIVER" 2>&1 | tee -a "$BAKE_LOG_DIR/imagecheck.log" >&2
    return "${PIPESTATUS[0]}"
}

bake_run() {  # bake_run NAME CMD: run CMD on the VM, logged to ~/.fusion-lab-bake/NAME.log there and here
    local name=$1 rc
    VM_SH_TIMEOUT=${BAKE_STEP_TIMEOUT:-5400} rssh "$2 > >(tee ~/.fusion-lab-bake/$name.log) 2>&1" 2>&1 | tee "$BAKE_LOG_DIR/$name.log" | grep --line-buffered -E '^\[vm_|ERROR|FAILED' >&2
    rc=${PIPESTATUS[0]}
    ((rc == 0)) || log "bake: $name failed (exit $rc): $BAKE_LOG_DIR/$name.log"
    return "$rc"
}

vm_reboot() {
    rssh 'sudo systemctl reboot' >/dev/null 2>&1 || true
    sleep 30
    wait_ssh
}

fetch_bake_logs() {  # the VM's bake logs, system snapshots and manifest into BAKE_LOG_DIR (also after a failure)
    [[ -n ${BAKE_LOG_DIR:-} ]] || return 0
    vm_alive || return 0
    vm_sh 'cd ~ && d=$(ls -d .fusion-lab-bake sys 2>/dev/null); tar -czf - ${d:--T /dev/null}' 2>/dev/null \
        | tar -C "$BAKE_LOG_DIR" -xzf - 2>/dev/null || true
    vm_sh 'sudo cat /var/log/vm_guest.log 2>/dev/null' > "$BAKE_LOG_DIR/startup_vm_guest.log" 2>/dev/null || true
    vm_sh "cat $MANIFEST 2>/dev/null" > "$BAKE_LOG_DIR/manifest.txt" 2>/dev/null || true
    vm_sh 'sudo cat /var/log/apt/history.log 2>/dev/null' > "$BAKE_LOG_DIR/apt-history.log" 2>/dev/null || true
    find "$BAKE_LOG_DIR" -type f -empty -delete
}

# image bake: our image, built on a CPU-only Spot VM (see the header). The VM, its disk and a half-made image never
# outlive this command (trap).
cmd_bake() {
    [[ $TARGET == gcp ]] || die "image bake runs on Google Cloud (TARGET=docker bakes into the container at every up)"
    [[ -n ${BAKE_DRIVER:-} ]] || die "image bake needs the driver repository's toolchains: run volta-proved-kernels' scripts/h100_session.sh image (it sets BAKE_DRIVER)"
    require_clean "image bake (the manifest names the commits; vm_bake.sh runs from the working tree)"
    local project base_fam base_img name z
    project=$(gcloud config get-value project 2>/dev/null)
    [[ -n $project ]] || die "no default project: gcloud config set project <id>"
    base_fam=$(dlvm_family)
    base_img=$(gcloud compute images describe-from-family "$base_fam" --project "$DLVM_PROJECT" --format='value(name)')
    name=$BAKED_FAMILY-$(date -u +%Y%m%d-%H%M)-$(git -C "$ROOT" rev-parse --short=7 HEAD)${BAKE_NAME_SUFFIX:+-$BAKE_NAME_SUFFIX}
    BAKE_LOG_DIR=$ROOT/build/image/$name
    mkdir -p "$BAKE_LOG_DIR"; export BAKE_LOG_DIR
    exec > >(tee -a "$BAKE_LOG_DIR/bake.log") 2>&1
    log "baking $name from $DLVM_PROJECT/$base_img on $MACHINE_TYPE Spot ($VM_NAME, disk ${DISK_GB} GB, max run $MAX_RUN)"
    log "cost estimate: VM ~\$0.04/h (Spot $MACHINE_TYPE) + disk ~\$0.014/h, about 1 h: ~\$0.10; the image ~\$0.05 per GB-month (size below)"
    log "logs: $BAKE_LOG_DIR"
    BAKE_IMAGE=$name
    trap 'bake_cleanup' EXIT
    create_vm "$base_img" "$DLVM_PROJECT" "${BAKE_ZONES:-${CPU_ZONES:-us-central1-a us-central1-b us-central1-c us-central1-f}}" \
        --provisioning-model SPOT --instance-termination-action DELETE
    z=$(zone)
    wait_ssh
    bake_steps "$NVIDIA_DRIVER" "image=$name" "base_image=$base_img" "base_family=$base_fam" "built_on=$MACHINE_TYPE/$z" \
        || die "bake failed (logs in $BAKE_LOG_DIR)"
    # the image must come up as a session VM will see it: boot once more and check again
    log "bake: reboot and check again"
    vm_reboot
    imagecheck_baked || die "imagecheck failed after the reboot"
    rssh "cd $REMOTE_DIR && uv run --quiet python -c 'import torch; print(\"torch\", torch.__version__)'" >&2 \
        || die "torch does not import after the reboot"
    fetch_bake_logs
    bake_run finalize 'bash ~/bin/vm_bake.sh finalize' || die "finalize failed"
    log "stopping $VM_NAME"
    gcloud compute instances stop "$VM_NAME" --zone "$z" --quiet || die "stopping the VM failed"
    local desc; desc=$(grep -E '^(image|base_image|built|driver|kernel|nvcc|ncu|torch|nvbit|fusion_lab_commit|vpk_commit)=' "$BAKE_LOG_DIR/manifest.txt" | tr '\n' ';' | cut -c1-2000)
    log "creating image $name in family $BAKED_FAMILY"
    gcloud compute images create "$name" --source-disk "$VM_NAME" --source-disk-zone "$z" \
        --family "$BAKED_FAMILY" --storage-location "${BAKE_STORAGE:-us}" \
        --labels "purpose=fusion-lab,base-family=$base_fam,driver=${NVIDIA_DRIVER//./-}" \
        --description "$desc" || die "image create failed"
    BAKE_IMAGE=""     # made: the trap keeps it
    local gb; gb=$(gcloud compute images describe "$name" --format='value(archiveSizeBytes)' | awk '{printf "%.1f", $1 / 1e9}')
    log "image $name: ${gb} GB stored, ~\$$(awk -v g="$gb" 'BEGIN {printf "%.2f", g * 0.05}') per month; disk size ${DISK_GB} GB"
    log "manifest:"; sed 's/^/    /' "$BAKE_LOG_DIR/manifest.txt" >&2
    log "next: volta-proved-kernels' scripts/h100_session.sh cpucheck, then its scripts/rehearse.sh"
}

bake_cleanup() {
    log "cleaning up the bake"
    fetch_bake_logs
    local z; z=$(cat "$STATE" 2>/dev/null || true)
    if [[ -n $z ]]; then
        gcloud compute instances delete "$VM_NAME" --zone "$z" --quiet 2>/dev/null || true
        # the boot disk goes with the VM; a VM that never came up may leave it behind
        gcloud compute disks delete "$VM_NAME" --zone "$z" --quiet >/dev/null 2>&1 || true
        rm -f "$STATE"
    fi
    if [[ -n ${BAKE_IMAGE:-} ]] && gcloud compute images describe "$BAKE_IMAGE" >/dev/null 2>&1; then
        log "deleting the half-made image $BAKE_IMAGE"
        gcloud compute images delete "$BAKE_IMAGE" --quiet || true
    fi
    log "left of ours: $(gcloud compute instances list --filter="name=$VM_NAME" --format='value(name)' | wc -l) VM(s), $(gcloud compute disks list --filter="name=$VM_NAME" --format='value(name)' | wc -l) disk(s)"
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
    setup) VM_HELD=1; setup ;;
    run) VM_HELD=1; cmd_run ;;
    exec) shift; [[ ${1:-} == -- ]] && shift; cmd_exec "$@" ;;
    fetch) VM_HELD=1; cmd_fetch ;;
    ssh) if [[ $TARGET == docker ]]; then docker exec -it -u "$USER" -w "/home/$USER" "$VM_NAME" bash -l
         else gcloud compute ssh "$VM_NAME" --zone "$(zone)"; fi ;;
    image) case ${2:-} in
               "") fam=$(image_family); echo "$fam $(image_name "$fam")" ;;
               bake) cmd_bake ;;
               base) image_base "${3:-$(image_name "$(image_family)")}" ;;
               *) die "usage: $0 image [bake | base [NAME]]" ;;
           esac ;;
    rehearsal-key) rehearsal_key "$2" ;;
    sh) vm_sh "$2" ;;
    put) shift; vm_put "$@" ;;
    get) vm_get "$2" "$3" ;;
    alive) vm_alive ;;
    down) trap '' INT TERM HUP; CLEANING=1; cmd_down ;;    # a deletion is never cut short by a signal
    reset) VM_HELD=1; cmd_reset ;;
    cpucheck) cmd_cpucheck ;;
    status) cmd_status ;;
    prices) shift; python3 "$ROOT/scripts/remote/gcp_prices.py" --machine-type "$MACHINE_TYPE" "$@" ;;
    *) die "unknown command '$1' (all, up, setup, run, exec, fetch, ssh, down, reset, cpucheck, status, prices)" ;;
esac
