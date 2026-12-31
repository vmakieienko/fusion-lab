#!/usr/bin/env bash
# shellcheck disable=SC2012,SC2086,SC2001  # ls for log lines; $held, $pkgs: word lists on purpose
# Bakes the session image (gcp_h100.sh image bake), run ON the build VM: a CPU-only Spot VM booted from the
# Deep Learning VM image. In a rehearsal (TARGET=docker) the same steps run in the stand-in container, without
# the driver. gcp_h100.sh copies this file to ~/bin/vm_bake.sh.
#
#   vm_bake.sh system DRIVER     (root) automatic upgrades off for good (unattended-upgrades purged, apt timers
#                                and packagekit masked, APT::Periodic off), the image's NVIDIA driver purged and
#                                DRIVER installed (see below), the session's apt packages ($APT_PACKAGES), GPU
#                                performance counters open to all users (ncu), nvidia-persistenced enabled with
#                                persistence mode on. DRIVER=none (container): no driver, no kernel
#   vm_bake.sh kernels           (root, after the reboot into the new kernel) purge every other kernel, then hold
#                                the driver, CUDA and kernel packages (vm_guest.sh prepare)
#   vm_bake.sh user              uv UV_VERSION (~/.local/bin)
#   vm_bake.sh manifest K=V...   write /etc/fusion-lab-image.txt: the K=V given, the fragments in
#                                ~/.fusion-lab-bake/manifest.d/*.txt (volta-proved-kernels: its CUDA env and NVBit
#                                tools), and what is read here (kernel, driver, uv, torch, jax)
#   vm_bake.sh finalize          remove the shipped code, our state and logs: the disk becomes the image
#
# The driver: Ubuntu's own build of the NVIDIA server driver, DRIVER's series (620.70.10: nvidia-*-620-server),
# with the open kernel modules prebuilt and signed for the gcp kernel (linux-modules-nvidia-620-server-open-<kernel>),
# the same packaging the Deep Learning VM uses for its 580. NVIDIA's own nvidia-open/cuda-drivers 620.70.10 from
# the CUDA repository was tried first: its DKMS build fails on kernel 7.0 (nvidia-uvm: dma_buf_move_notify is
# gone), and Ubuntu's prebuilt module for the image's kernel 7.0.0-1021 is 620.70.06, not 620.70.10 (a
# driver/library mismatch). So a newer gcp kernel comes along: KERNEL_PIN (gcp_h100.sh), whose prebuilt module is
# exactly DRIVER; `system` fails if its module is any other version or the kernel is gone from the archive.
# Everything is held afterwards, so the kernel and the driver never change under the image.
set -euo pipefail
shopt -s inherit_errexit
# no reader in a pipeline may stop early (grep -q, head, awk exit): with pipefail the writer's SIGPIPE fails the step

log() { echo "[vm_bake $(date -u +%H:%M:%S)] $*"; }
die() { log "ERROR: $*"; exit 1; }
as_root() { if [[ $(id -u) == 0 ]]; then "$@"; else sudo -n "$@"; fi; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MANIFEST=${FUSION_LAB_MANIFEST:-/etc/fusion-lab-image.txt}
STATE=$HOME/.fusion-lab-bake
export DEBIAN_FRONTEND=noninteractive
APT=(apt-get -o DPkg::Lock::Timeout=600 -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold -yq)
# NVIDIA driver packages of the image (not the container toolkit, which has its own versions)
DRIVER_RE='^(nvidia-|libnvidia-|linux-modules-nvidia-|linux-objects-nvidia-|linux-signatures-nvidia-|xserver-xorg-video-nvidia)'
installed() { dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' 2>/dev/null | awk '$1 ~ /^.[iUFHW]/ {print $2}'; }
in_container() { [[ -f /.dockerenv ]]; }

system() {
    local driver=${1:?DRIVER (e.g. 620.70.10) or none}
    [[ $(id -u) == 0 ]] || die "system runs as root"
    # stop automatic upgrades now and wait for the apt lock (the startup-script does the same at boot)
    bash "$HERE/vm_guest.sh" prepare
    log "automatic upgrades off for good"
    if installed | grep -x unattended-upgrades >/dev/null; then "${APT[@]}" purge unattended-upgrades; fi
    printf 'APT::Periodic::Enable "0";\nAPT::Periodic::Update-Package-Lists "0";\nAPT::Periodic::Unattended-Upgrade "0";\nAPT::Periodic::Download-Upgradeable-Packages "0";\nAPT::Periodic::AutocleanInterval "0";\n' \
        > /etc/apt/apt.conf.d/99-no-automatic-upgrades
    # prepare held the driver, CUDA and kernel packages; this step changes them, and holds them again at the end
    local held; held=$(apt-mark showhold)
    [[ -z $held ]] || apt-mark unhold $held >/dev/null
    "${APT[@]}" update
    # gcc-13: the gcp kernel is built with it; git, curl: the session clones and downloads
    # shellcheck disable=SC2086
    "${APT[@]}" install --no-install-recommends ${APT_PACKAGES:?} gcc-13 git curl ca-certificates

    if [[ $driver != none ]]; then
        local major=${driver%%.*} old ver k
        old=$(installed | grep -E "$DRIVER_RE" | grep -v container || true)
        log "purging the image's driver: $(tr '\n' ' ' <<<"$old")"
        # shellcheck disable=SC2086
        [[ -z $old ]] || "${APT[@]}" purge --allow-change-held-packages $old
        "${APT[@]}" autoremove --purge
        left=$(installed | grep -E "$DRIVER_RE" | grep -v container || true)
        [[ -z $left ]] || die "driver packages left after the purge: $left"
        ver=$(apt-cache madison "nvidia-utils-$major-server" | awk -F'|' -v d="$driver" '{gsub(/ /, "", $2)} !v && index($2, d "-") == 1 {v = $2} END {print v}')
        [[ -n $ver ]] || die "driver $driver is not in the Ubuntu archive (nvidia-utils-$major-server: $(apt-cache madison "nvidia-utils-$major-server" | awk -F'|' '{print $2}' | tr -d ' ' | tr '\n' ' ')): change the pin in gcp_h100.sh"
        # the kernel is pinned (KERNEL_PIN, gcp_h100.sh): its own packages, not the linux-gcp metapackages (they
        # would follow every new kernel); Ubuntu drops a superseded kernel from the archive, then this fails loudly
        k=${KERNEL_PIN:?KERNEL_PIN (gcp_h100.sh)}
        for p in "linux-image-$k" "linux-modules-nvidia-$major-server-open-$k"; do
            apt-cache show "$p" >/dev/null 2>&1 || die "pinned kernel $k: $p is not in the archive (newest gcp kernel: $(apt-cache depends linux-image-gcp 2>/dev/null | grep -oE 'linux-image-[0-9][^ ]*' | awk 'NR == 1')): change KERNEL_PIN in gcp_h100.sh"
        done
        log "installing driver $ver (Ubuntu's $major-server, open modules prebuilt for the pinned kernel $k)"
        "${APT[@]}" install --no-install-recommends \
            "linux-image-$k" "linux-headers-$k" "linux-modules-$k" "linux-modules-nvidia-$major-server-open-$k" \
            "nvidia-headless-no-dkms-$major-server-open=$ver" "nvidia-utils-$major-server=$ver" \
            "nvidia-fabricmanager-$major=$ver" "libnvidia-nscq-$major=$ver"
        local mv; mv=$(modinfo -k "$k" -F version nvidia 2>/dev/null || true)
        log "kernel $k (running $(uname -r)): nvidia module $mv"
        [[ $mv == "$driver" ]] || die "the prebuilt nvidia module for kernel $k is '$mv', not $driver (driver/library mismatch)"
        echo "$k" > /var/lib/fusion-lab-kernel
        # boot the new kernel by default (the newest; Ubuntu's grub default is entry 0)
        update-grub 2>&1 | tail -3 || true
        # persistence mode on, started at boot (Ubuntu's unit is udev-started, --no-persistence-mode)
        cat > /etc/systemd/system/nvidia-persistenced.service <<'EOF'
[Unit]
Description=NVIDIA Persistence Daemon (persistence mode on; fusion-lab image)
Wants=syslog.target

[Service]
Type=forking
ExecStart=/usr/bin/nvidia-persistenced --user nvidia-persistenced --verbose
ExecStopPost=/bin/rm -rf /var/run/nvidia-persistenced

[Install]
WantedBy=multi-user.target
EOF
        systemctl daemon-reload
        systemctl enable nvidia-persistenced
        # ncu needs the GPU performance counters; open them to all users at module load
        echo "options nvidia NVreg_RestrictProfilingToAdminUsers=0" > /etc/modprobe.d/nvidia-profiling.conf
        update-initramfs -u -k "$k"
    fi
    [[ -z $held ]] || apt-mark hold $held >/dev/null 2>&1 || true
    bash "$HERE/vm_guest.sh" prepare
    log "system: done"
}

kernels() {
    [[ $(id -u) == 0 ]] || die "kernels runs as root"
    local want running pkgs
    want=$(cat /var/lib/fusion-lab-kernel); running=$(uname -r)
    [[ $running == "$want" ]] || die "running kernel $running, not the new $want: the VM did not boot it"
    pkgs=$(installed | grep -E '^linux-(image|headers|modules|modules-extra|modules-nvidia-[0-9]+-server-open|tools|gcp-[0-9.]+-(headers|tools))-[0-9]' \
           | grep -v -- "$running" | grep -vE "$(sed 's/-gcp$//' <<<"$running")" || true)
    # the image's linux-gcp metapackages depend on its old kernel (and would pull in every new one): they go too,
    # the pinned kernel's own packages stay (installed by name in system)
    pkgs+=$'\n'$(installed | grep -xE 'linux-(gcp|image-gcp|headers-gcp|tools-gcp|modules-extra-gcp|modules-nvidia-[0-9]+-server-open-gcp)' || true)
    pkgs=$(grep . <<<"$pkgs" || true)
    if [[ -n $pkgs ]]; then
        log "purging the other kernels: $(tr '\n' ' ' <<<"$pkgs")"
        # shellcheck disable=SC2086
        "${APT[@]}" purge --allow-change-held-packages $pkgs
        "${APT[@]}" autoremove --purge
    fi
    update-grub 2>&1 | tail -3 || true
    bash "$HERE/vm_guest.sh" prepare
    log "kernels: $(ls /lib/modules | tr '\n' ' ')"
}

user() {  # uv UV_VERSION (pinned in gcp_h100.sh) in ~/.local/bin
    local v=${UV_VERSION:?UV_VERSION (gcp_h100.sh)}
    [[ $("$HOME/.local/bin/uv" --version 2>/dev/null | awk '{print $2}') == "$v" ]] \
        || curl -LfsS "https://astral.sh/uv/$v/install.sh" | sh
    [[ $("$HOME/.local/bin/uv" --version | awk '{print $2}') == "$v" ]] || die "uv is not $v"
    "$HOME/.local/bin/uv" --version
}

manifest() {
    local tmp kv
    tmp=$(mktemp)
    {
        for kv in "$@"; do echo "$kv"; done
        echo "kernel=$(uname -r)"
        if in_container; then
            echo "driver=none"
        else
            echo "driver=$(modinfo -F version nvidia)"
            echo "driver_packages=$(dpkg-query -W -f='${Package}=${Version} ' 2>/dev/null | tr ' ' '\n' | grep -E '^(nvidia-headless|nvidia-utils|linux-modules-nvidia)' | tr '\n' ' ' | sed 's/ $//')"
        fi
        echo "user=$(id -un)"
        echo "uid=$(id -u)"
        echo "uv=$("$HOME/.local/bin/uv" --version | awk '{print $2}')"
        if [[ -d $HOME/fusion-lab ]]; then
            (cd "$HOME/fusion-lab" && "$HOME/.local/bin/uv" run --quiet python -c '
import platform, torch, jax
print(f"python={platform.python_version()}\ntorch={torch.__version__}\njax={jax.__version__}")')
        fi
        cat "$STATE"/manifest.d/*.txt 2>/dev/null || true
    } > "$tmp"
    grep -q '^torch=' "$tmp" || die "no torch version (fusion-lab's venv missing?)"
    # the full lock of the CUDA env (volta-proved-kernels' bake: micromamba list --explicit --md5): next to the
    # manifest, which records its sha256 (cuda_lock_sha256)
    if [[ -f $STATE/cuda.lock ]]; then
        grep -qx "cuda_lock_sha256=$(sha256sum < "$STATE/cuda.lock" | cut -d' ' -f1)" "$tmp" || die "cuda.lock does not match the manifest's cuda_lock_sha256"
        as_root install -m 644 "$STATE/cuda.lock" "${MANIFEST%.txt}.cuda.lock"
    fi
    as_root install -m 644 "$tmp" "$MANIFEST"
    rm -f "$tmp"
    log "manifest $MANIFEST:"
    sed 's/^/    /' "$MANIFEST"
}

finalize() {
    log "removing the shipped code and our state"
    cd "$HOME"
    rm -rf fusion-lab volta-proved-kernels volta-proved-kernels.new ./*.bundle inputs.tgz partial.tgz save.list \
        kit.status kit.lock kit.pid watchdog.pid idle_watchdog.sh .vm_step.lock .vm_activity .save_mark .save_now sys "$STATE" .bash_history
    as_root rm -f /var/log/vm_guest.log
    as_root apt-get clean
    as_root journalctl --rotate >/dev/null 2>&1 || true
    as_root journalctl --vacuum-time=1s >/dev/null 2>&1 || true
    log "home: $(ls -A | tr '\n' ' ')"
    log "disk: $(df -h / | tail -1)"
}

case ${1:-} in
    system) system "${2:-}" ;;
    kernels) kernels ;;
    user) user ;;
    manifest) shift; manifest "$@" ;;
    finalize) finalize ;;
    *) sed -n '2,22p' "$0"; exit 2 ;;
esac
