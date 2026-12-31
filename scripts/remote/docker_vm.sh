#!/usr/bin/env bash
# The local stand-in for the rented VM, for rehearsals (scripts/remote/rehearse.sh, TARGET=docker).
#
#   scripts/remote/docker_vm.sh image   print the image tag, building the image first if needed
#
# The VM boots our newest baked image (gcp_h100.sh image bake), made from the newest Deep Learning VM image, e.g.
# common-cu129-ubuntu-2404-nvidia-580-v20261215: Ubuntu 24.04 with the CUDA 12.9 toolkit in /usr/local/cuda
# (IMAGE_SOURCE=dlvm: that image itself). The container is the stand-in for the Deep Learning VM image; for
# our image, gcp_h100.sh then runs the same bake in the container (without the driver) at every `up`. Google publishes no container of that image, so the stand-in is NVIDIA's official
# nvidia/cuda:<cuda>.<newest patch>-devel-ubuntu<os> with the CUDA and Ubuntu release read from the family
# name: when Google moves to a new image, the rehearsal image follows. On top of it, what the VM's own
# setup gives: the local user name with passwordless sudo and an empty home, git, curl and python3.
# Package lists are left empty, so a script that apt-installs without `apt-get update` fails here first.
# `shutdown` stops the container, as it stops the VM. What differs: the driver (the host's) and
# whatever else Google preinstalls.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

log() { printf '\033[1m[docker_vm]\033[0m %s\n' "$*" >&2; }
die() { log "error: $*"; exit 1; }

base_tag() {  # base_tag FAMILY: nvidia/cuda tag with the family's CUDA minor (newest patch) and Ubuntu
    local fam=$1 cu os ver
    [[ $fam =~ cu([0-9]+)([0-9])-ubuntu-([0-9]{2})([0-9]{2}) ]] || die "unexpected image family '$fam'"
    cu="${BASH_REMATCH[1]}.${BASH_REMATCH[2]}"
    os="${BASH_REMATCH[3]}.${BASH_REMATCH[4]}"
    ver=$(curl -fsS "https://hub.docker.com/v2/repositories/nvidia/cuda/tags?page_size=100&name=$cu." \
          | python3 -c "
import json, sys
tags = [t['name'] for t in json.load(sys.stdin)['results']]
vers = [t.split('-')[0] for t in tags if t.endswith('-devel-ubuntu$os') and t.count('-') == 2]
print(max(vers, key=lambda v: tuple(map(int, v.split('.')))) if vers else '')")
    [[ -n $ver ]] || die "no nvidia/cuda:$cu.*-devel-ubuntu$os on Docker Hub"
    echo "nvidia/cuda:$ver-devel-ubuntu$os"
}

dockerfile() {
    cat <<EOF
FROM $1
RUN apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -yq --no-install-recommends \\
        sudo git curl ca-certificates python3 \\
    && rm -rf /var/lib/apt/lists/*
RUN (userdel -r ubuntu 2>/dev/null || true) \\
    && useradd -m -u $(id -u) -s /bin/bash $USER \\
    && echo "$USER ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/$USER \\
    && printf '#!/bin/sh\\nkill -TERM 1\\n' > /usr/local/sbin/shutdown && chmod +x /usr/local/sbin/shutdown
# mount points of the download caches (rehearse.sh), owned by the user like the rest of the home
RUN cd /home/$USER && install -d -o $USER -g $USER .cache .cache/uv tools tools/mamba tools/mamba/pkgs
EOF
}

cmd_image() {
    local fam name base df tag
    read -r fam name < <("$ROOT/scripts/remote/gcp_h100.sh" image)
    # our baked image (family fusion-lab-h100) names the Deep Learning VM family it was made from
    base=$(base_tag "$("$ROOT/scripts/remote/gcp_h100.sh" image base "$name")")
    df=$(dockerfile "$base")
    tag="fusion-lab-vm:$name-$(sha256sum <<<"$df" | cut -c1-8)"
    if ! docker image inspect "$tag" >/dev/null 2>&1; then
        log "building $tag from $base (stand-in for $name)"
        docker build -q -t "$tag" --label "gcp-image=$name" --label "base=$base" - <<<"$df" >&2 \
            || die "docker build failed"
    fi
    echo "$tag"
}

case ${1:-} in
    image) cmd_image ;;
    *) sed -n '2,4p' "$0"; exit 2 ;;
esac
