#!/usr/bin/env bash
# shellcheck disable=SC2012,SC2010  # ls of fixed library names (no odd file names there)
# Guest-side helpers for a rented GPU VM, run ON the VM. gcp_h100.sh `setup` copies this file to
# ~/bin/vm_guest.sh, and `up` also passes it to Google Cloud as the VM's startup-script, so `prepare`
# runs as root at every boot, before anything of ours.
#
#   vm_guest.sh [startup]        what the startup-script runs: prepare, logged to /var/log/vm_guest.log
#   vm_guest.sh prepare          (root) stop automatic package upgrades, wait until no apt/dpkg holds the
#                                lock (LOCK_WAIT seconds, default 900), hold the driver, CUDA and kernel
#                                packages; logs what it held
#   vm_guest.sh sysinfo LABEL    snapshot of the driver, GPU and package state into $VM_SYS_DIR/LABEL
#                                (default ~/sys/LABEL; the drivers bring ~/sys home with the results)
#   vm_guest.sh probe            exit 0 if a new process can open GPU 0 and run work on it (libcuda via
#                                ctypes: no compiler, no venv); prints the failing call otherwise
#   vm_guest.sh recover LABEL    after a failed probe: snapshot, then (1) probe again in a new process,
#                                (2) kill our leftover GPU processes and reset the GPU (nvidia-smi -r),
#                                probe; exit 0 if the GPU works again, 1 if it is dead (the driver then
#                                resets the VM: gcp_h100.sh reset)
#   vm_guest.sh imagecheck DRIVER   the baked image (/etc/fusion-lab-image.txt) is what it says and matches the
#                                pins: driver, kernel, packages, uv, CUDA env (see imagecheck below); exit 1 if not
#   vm_guest.sh selfdelete       delete this VM through the Compute API (its service account; the VM is created
#                                with the compute-rw scope), shut it down if that fails; a container stops
#   vm_guest.sh selftest         prove selfdelete would be allowed: set and remove a label on this VM (same scope
#                                and role), exit 1 if not (gcp_h100.sh cpucheck)
#
# Why: in H100 session 3 (2026-12-31) every CUDA process got CUDA_ERROR_UNKNOWN (999) from minute 12 on,
# with no preemption or host event. The fresh VM was running unattended-upgrades in the background (the
# guest agent was restarted mid-session): most likely the NVIDIA userspace libraries were upgraded under
# the loaded kernel module (driver/library mismatch, 999 in every new process). The same apt run held
# the dpkg lock at boot, so an `apt-get install bzip2 || true` failed silently. Hence: no automatic
# upgrades, driver packages held, apt lock awaited, installs fail loudly, and a probe between GPU steps.
# The snapshots stay verbose by default while these scripts are not yet proven.
set -uo pipefail

log() { echo "[vm_guest $(date -u +%H:%M:%S)] $*"; }
as_root() { if [[ $(id -u) == 0 ]]; then "$@"; else sudo -n "$@"; fi; }

UNITS="unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer apt-daily.service
       apt-daily-upgrade.service packagekit.service packagekit-offline-update.service"
HOLD_RE='^(nvidia-|libnvidia-|cuda-|libcuda|libcudnn|libnccl|datacenter-gpu-manager|linux-image|linux-headers|linux-modules|linux-gcp|linux-generic|linux-objects-nvidia|linux-signatures-nvidia|xserver-xorg-video-nvidia)'

apt_busy() {  # prints the apt/dpkg processes that may hold the lock (process names, not command lines)
    pgrep -a -x 'apt|apt-get|apt-mark|apt-check|aptitude|dpkg|unattended-upgr|packagekitd' 2>/dev/null
}

prepare() {
    # one prepare at a time: the startup-script's at boot and setup's (after a reset both run at once); the
    # other one's apt-mark/dpkg --set-selections would otherwise race this one's
    exec 8>/run/vm_guest.prepare.lock
    flock -w "${LOCK_WAIT:-900}" 8 || { log "ERROR: another prepare still runs after ${LOCK_WAIT:-900}s"; return 1; }
    log "prepare: stopping automatic upgrades"
    if command -v systemctl >/dev/null && [[ -d /run/systemd/system ]]; then
        local u
        for u in $UNITS; do
            systemctl list-unit-files "$u" >/dev/null 2>&1 || continue
            # stop lets a running unattended-upgrade finish its current package (never kill dpkg)
            as_root systemctl stop "$u" 2>/dev/null
            as_root systemctl disable "$u" >/dev/null 2>&1
            as_root systemctl mask "$u" >/dev/null 2>&1
            log "  $u: $(systemctl is-enabled "$u" 2>/dev/null), $(systemctl is-active "$u" 2>/dev/null)"
        done
    else
        log "  no systemd (container): nothing to stop"
    fi
    printf 'APT::Periodic::Update-Package-Lists "0";\nAPT::Periodic::Unattended-Upgrade "0";\nAPT::Periodic::Download-Upgradeable-Packages "0";\n' \
        | as_root tee /etc/apt/apt.conf.d/99-no-automatic-upgrades >/dev/null

    local waited=0 limit=${LOCK_WAIT:-900} busy
    while busy=$(apt_busy) && [[ -n $busy ]]; do
        ((waited % 30 == 0)) && log "  waiting for apt/dpkg (${waited}s): $(tr '\n' ';' <<<"$busy")"
        ((waited >= limit)) && { log "ERROR: apt/dpkg still running after ${limit}s"; return 1; }
        sleep 5; waited=$((waited + 5))
    done
    log "  apt/dpkg idle after ${waited}s"
    # an upgrade interrupted earlier leaves half-configured packages
    if [[ -n $(as_root dpkg --audit 2>/dev/null) ]]; then
        log "  dpkg --audit found unfinished packages: dpkg --configure -a"
        as_root env DEBIAN_FRONTEND=noninteractive dpkg --configure -a 2>&1 | tail -20
    fi

    local pkgs
    pkgs=$(dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' 2>/dev/null | awk '$1 ~ /^.i/ {print $2}' | grep -E "$HOLD_RE")
    if [[ -n $pkgs ]]; then
        # shellcheck disable=SC2086
        as_root apt-mark hold $pkgs >/dev/null || { log "ERROR: apt-mark hold failed"; return 1; }
        log "  held $(wc -w <<<"$pkgs") packages: $(tr '\n' ' ' <<<"$pkgs")"
    else
        log "  no driver/CUDA/kernel packages installed to hold"
    fi
    log "  driver: $(head -1 /proc/driver/nvidia/version 2>/dev/null || echo 'not loaded')"
    log "  libcuda: $(ls /usr/lib/x86_64-linux-gnu/libcuda.so.*.* 2>/dev/null | tr '\n' ' ')"
    log "prepare: done"
}

sysinfo() {
    local label=${1:?label} root=${VM_SYS_DIR:-$HOME/sys} d
    d=$root/$label
    [[ -e $d ]] && d=$root/$label-$(date -u +%H%M%S)
    mkdir -p "$d"
    {
        echo "label: $label"; date -u; uptime; uname -a
        echo; echo "## /proc/driver/nvidia/version"; cat /proc/driver/nvidia/version 2>&1
        echo; echo "## userspace libraries"; ls -l /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/lib/x86_64-linux-gnu/libnvidia-ml.so* 2>&1
        echo; echo "## held packages"; apt-mark showhold 2>&1
        echo; echo "## apt/dpkg processes"; apt_busy || echo none
        echo; echo "## GPU processes"; timeout 30 nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1
        echo; echo "## units"
        for u in $UNITS google-guest-agent.service nvidia-persistenced.service; do
            echo "$u: $(systemctl is-enabled "$u" 2>/dev/null) $(systemctl is-active "$u" 2>/dev/null)"
        done
    } >"$d/summary.txt" 2>&1
    timeout 60 nvidia-smi -q >"$d/nvidia-smi-q.txt" 2>&1
    as_root dmesg -T 2>&1 | tail -300 >"$d/dmesg.txt"
    as_root journalctl -k --no-pager 2>/dev/null | grep -iE 'xid|nvrm|nvidia' | tail -300 >"$d/xid.txt"
    as_root journalctl -u google-guest-agent --no-pager 2>/dev/null | tail -100 >"$d/guest-agent.txt"
    as_root cat /var/log/apt/history.log >"$d/apt-history.log" 2>&1
    as_root tail -300 /var/log/dpkg.log >"$d/dpkg.log" 2>&1
    as_root sh -c 'cat /var/log/unattended-upgrades/*.log' >"$d/unattended-upgrades.log" 2>&1
    as_root cat /var/log/vm_guest.log >"$d/vm_guest.log" 2>/dev/null
    dpkg-query -W -f='${db:Status-Abbrev} ${Package} ${Version}\n' 2>/dev/null | grep -E "nvidia|cuda" >"$d/packages.txt"
    find "$d" -type f -empty -delete
    log "sysinfo: $d"
}

probe() {
    # rehearsals of the GPU-death path (rehearse.sh REHEARSAL_GPU_FAULT=1): the file stands for a dead GPU;
    # gcp_h100.sh reset (TARGET=docker) removes it, as a VM reset revives a GPU. Only in a container: on a VM a
    # leftover file must never fake anything.
    [[ -f /.dockerenv && -f $HOME/.vm_guest_fake_dead ]] && { log "probe: simulated dead GPU (~/.vm_guest_fake_dead)"; return 1; }
    timeout 30 nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >/dev/null 2>&1 \
        || { log "probe: nvidia-smi failed: $(timeout 30 nvidia-smi 2>&1 | head -2 | tr '\n' ' ')"; return 1; }
    timeout 120 python3 - <<'PY'
import ctypes, sys
try:
    cu = ctypes.CDLL("libcuda.so.1")
except OSError as e:
    sys.exit(f"probe: cannot load libcuda.so.1: {e}")
def ck(name, *args):
    r = getattr(cu, name)(*args)
    if r:
        s = ctypes.c_char_p()
        cu.cuGetErrorName(r, ctypes.byref(s))
        sys.exit(f"probe: {name} -> {r} {(s.value or b'?').decode()}")
n = 1 << 20
ck("cuInit", 0)
dev, ctx, ptr = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_uint64()
ck("cuDeviceGet", ctypes.byref(dev), 0)
ck("cuDevicePrimaryCtxRetain", ctypes.byref(ctx), dev)
ck("cuCtxSetCurrent", ctx)
ck("cuMemAlloc_v2", ctypes.byref(ptr), ctypes.c_size_t(4 * n))
ck("cuMemsetD32_v2", ptr, ctypes.c_uint(0x5A5A5A5A), ctypes.c_size_t(n))
ck("cuCtxSynchronize")
host = (ctypes.c_uint32 * n)()
ck("cuMemcpyDtoH_v2", host, ptr, ctypes.c_size_t(4 * n))
if host[0] != 0x5A5A5A5A or host[n - 1] != 0x5A5A5A5A:
    sys.exit("probe: wrong data back from the GPU")
ck("cuMemFree_v2", ptr)
ck("cuDevicePrimaryCtxRelease_v2", dev)
PY
}

# imagecheck DRIVER: the VM runs a baked image (gcp_h100.sh image bake) that is what its manifest says and matches
# the pins: driver DRIVER (the prebuilt module of the running kernel, every userspace library and
# package, nvidia-smi if a GPU is there), the baked kernel, no automatic upgrades, the session's apt packages
# ($APT_PACKAGES), uv, and if the manifest lists a CUDA env (volta-proved-kernels): its nvcc compiles an sm_90a
# kernel and its ncu runs. Prints every check; exit 1 if any fails. In a container (rehearsal) the driver is the
# host's: its checks are left out (the manifest says driver=none).
imagecheck() {
    local pin=${1:?usage: imagecheck DRIVER} bad=() v l p k
    local mf=${FUSION_LAB_MANIFEST:-/etc/fusion-lab-image.txt}
    m() { sed -n "s/^$1=//p" "$mf" | head -1; }
    [[ -s $mf ]] || { log "imagecheck: no manifest $mf: not a baked image"; return 1; }
    log "imagecheck: image $(m image) (built $(m built), fusion-lab $(m fusion_lab_commit | cut -c1-12))"
    k=$(uname -r)
    [[ $k == "$(m kernel)" ]] || bad+=("kernel $k, baked $(m kernel)")
    [[ -z ${KERNEL_PIN:-} || $(m kernel_pin) == none || $(m kernel) == "$KERNEL_PIN" ]] || bad+=("image kernel $(m kernel), pinned $KERNEL_PIN: rebake")
    if [[ -f /.dockerenv ]]; then
        [[ $(m driver) == none ]] || bad+=("container, but the manifest has driver $(m driver)")
        log "  container: driver checks left out (host driver)"
    else
        [[ $(m driver) == "$pin" ]] || bad+=("manifest driver $(m driver), pinned $pin: rebake")
        v=$(modinfo -F version nvidia 2>/dev/null || true)
        [[ $v == "$pin" ]] || bad+=("nvidia module of kernel $k: '$v'")
        p=$(modinfo -n nvidia 2>/dev/null || true)
        [[ $p == /lib/modules/$k/* ]] || bad+=("nvidia module not in /lib/modules/$k: '$p'")
        # every driver package of the pinned version; the container toolkit has its own versions
        v=$(dpkg-query -W -f='${db:Status-Abbrev} ${Package} ${Version}\n' 2>/dev/null | awk '$1 ~ /^.i/ {print $2, $3}' \
            | grep -E '^(nvidia-|libnvidia-)' | grep -v container \
            | awk -v p="$pin" '$2 ~ /^[0-9][0-9][0-9]\.[0-9]+\.[0-9]+-/ && index($2, p "-") != 1 {print $1 "=" $2}')
        [[ -z $v ]] || bad+=("driver packages of another version: $(tr '\n' ' ' <<<"$v")")
        v=$(dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' 2>/dev/null | awk '$1 ~ /^.i/ {print $2}' \
            | grep -E '^(nvidia|libnvidia|linux-modules-nvidia)' | grep -E -- "-[0-9]{3}(-|$|:)" | grep -v -- "-${pin%%.*}" || true)
        [[ -z $v ]] || bad+=("packages of another driver series: $(tr '\n' ' ' <<<"$v")")
        for l in libcuda.so.1 libnvidia-ml.so.1; do
            p=$(ldconfig -p | awk -v l="$l" '$1 == l {print $NF; exit}')
            [[ -n $p && $(readlink -f "$p") == *".so.$pin" ]] || bad+=("$l -> '$(readlink -f "$p" 2>/dev/null)'")
        done
        v=$(ls /usr/lib/x86_64-linux-gnu/libcuda.so.*.* /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.*.* 2>/dev/null | grep -v "\.so\.$pin$" || true)
        [[ -z $v ]] || bad+=("leftover libraries: $(tr '\n' ' ' <<<"$v")")
        [[ $(systemctl is-enabled nvidia-persistenced 2>/dev/null) == enabled ]] || bad+=("nvidia-persistenced not enabled")
        apt-mark showhold | grep -x "linux-image-$k" >/dev/null || bad+=("kernel linux-image-$k not held")
        apt-mark showhold | grep -E "^nvidia-utils-${pin%%.*}" >/dev/null || bad+=("nvidia-utils not held")
        for u in apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service; do
            v=$(systemctl is-enabled "$u" 2>/dev/null || true)
            [[ $v == masked || -z $v || $v == not-found ]] || bad+=("$u is $v")
        done
        if timeout 30 nvidia-smi >/dev/null 2>&1; then
            v=$(timeout 30 nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
            [[ $v == "$pin" ]] || bad+=("nvidia-smi: driver $v")
            log "  GPU: $(timeout 30 nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
        else
            log "  no GPU: nvidia-smi not checked"
        fi
    fi
    dpkg-query -W -f='${db:Status-Abbrev}\n' unattended-upgrades 2>/dev/null | grep '^.i' >/dev/null && bad+=("unattended-upgrades is installed")
    # shellcheck disable=SC2086
    dpkg -s ${APT_PACKAGES:-} >/dev/null 2>&1 || bad+=("apt packages missing: ${APT_PACKAGES:-}")
    v=$("$HOME/.local/bin/uv" --version 2>/dev/null | awk '{print $2}')
    [[ -n $v ]] || bad+=("no uv in ~/.local/bin")
    [[ -z $v || $v == "$(m uv)" ]] || bad+=("uv $v, the manifest says $(m uv)")
    [[ -z ${UV_VERSION:-} || $(m uv) == "$UV_VERSION" ]] || bad+=("image uv $(m uv), pinned $UV_VERSION: rebake")
    if [[ -n $(m nvcc) ]]; then
        if [[ -f $HOME/tools/cuda.sh ]]; then
            local t; t=$(mktemp -d)
            # shellcheck disable=SC1091
            v=$(source "$HOME/tools/cuda.sh"
                nvcc --version | grep "V$(m nvcc)" >/dev/null || echo "nvcc is not $(m nvcc): $(nvcc --version 2>&1 | tail -1)"
                printf '__global__ void k(float *x) { x[threadIdx.x] *= 2.0f; }\n' > "$t/k.cu"
                { nvcc -arch=sm_90a -cubin -o "$t/k.cubin" "$t/k.cu" && cuobjdump -sass "$t/k.cubin" | grep 'sm_90a' >/dev/null; } >"$t/log" 2>&1 \
                    || echo "nvcc cannot build an sm_90a cubin: $(tail -3 "$t/log" | tr '\n' ' ')"
                "$NCU" --version 2>&1 | grep -F "$(m ncu_version)" >/dev/null || echo "ncu ($NCU) is not $(m ncu_version): $("$NCU" --version 2>&1 | tail -1)")
            rm -rf "$t"
            [[ -z $v ]] || bad+=("$v")
            log "  CUDA env: nvcc $(m nvcc) builds sm_90a, ncu $(m ncu_version) runs"
        else
            bad+=("the manifest lists nvcc $(m nvcc), but there is no ~/tools/cuda.sh")
        fi
    fi
    for p in "${bad[@]}"; do log "  FAILED: $p"; done
    ((${#bad[@]} == 0)) && log "imagecheck passed (driver $pin, kernel $k)"
    return ${#bad[@]}
}

md() { curl -fsS --max-time 10 -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/$1"; }
selfdelete() {
    if [[ -f /.dockerenv ]]; then log "selfdelete: container: shutdown"; as_root shutdown -h now; return; fi
    local name zone
    name=$(md name) && zone=$(md zone | awk -F/ '{print $NF}') \
        && log "selfdelete: deleting this VM ($name in $zone)" \
        && timeout 600 gcloud compute instances delete "$name" --zone "$zone" --quiet && return 0
    log "selfdelete: the API call failed: shutting down instead (the disk stays billed until the driver or MAX_RUN deletes it)"
    as_root shutdown -h now
}
selftest() {
    local name zone
    { name=$(md name) && zone=$(md zone | awk -F/ '{print $NF}'); } || { log "selftest: no metadata server"; return 1; }
    { timeout 300 gcloud compute instances add-labels "$name" --zone "$zone" --labels=fl-selftest=1 --quiet \
        && timeout 300 gcloud compute instances remove-labels "$name" --zone "$zone" --labels=fl-selftest --quiet; } \
        || { log "selftest: this VM cannot change itself through the API (scope compute-rw, role)"; return 1; }
    log "selftest: the VM can change (and so delete) itself through the API"
}

recover() {
    local label=${1:?label}
    log "recover: GPU probe failed ($label)"
    sysinfo "$label"
    sleep 5
    probe && { log "recover: GPU works again in a new process (no reset needed)"; return 0; }
    if [[ -f /.dockerenv ]]; then
        log "recover: container (rehearsal): no GPU reset of the host GPU"
    else
        local pids p
        pids=$(timeout 30 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)
        for p in $pids; do
            [[ $(ps -o user= -p "$p" 2>/dev/null) == "$USER" ]] && { log "  killing GPU process $p"; kill -TERM "$p"; }
        done
        sleep 5
        for p in $pids; do kill -0 "$p" 2>/dev/null && [[ $(ps -o user= -p "$p") == "$USER" ]] && kill -KILL "$p"; done
        local pers=0
        systemctl is-active -q nvidia-persistenced 2>/dev/null && { pers=1; as_root systemctl stop nvidia-persistenced; }
        log "  nvidia-smi -r: $(as_root timeout 180 nvidia-smi -r 2>&1 | tr '\n' ' ')"
        ((pers)) && as_root systemctl start nvidia-persistenced
        sleep 5
        probe && { log "recover: GPU works again after the reset"; sysinfo "$label-after-reset"; return 0; }
    fi
    log "recover: GPU still dead"
    sysinfo "$label-dead"
    return 1
}

case ${1:-startup} in
    startup) prepare 2>&1 | tee -a /var/log/vm_guest.log ;;
    prepare) prepare ;;
    sysinfo) sysinfo "${2:?usage: $0 sysinfo LABEL}" ;;
    probe) probe ;;
    recover) recover "${2:?usage: $0 recover LABEL}" ;;
    imagecheck) imagecheck "${2:-}" ;;
    selfdelete) selfdelete ;;
    selftest) selftest ;;
    *) sed -n '2,26p' "$0"; exit 2 ;;
esac
