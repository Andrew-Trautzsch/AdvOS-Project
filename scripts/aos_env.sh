#!/usr/bin/env bash
# Shared settings for group Mars (g1). Sourced by the launch/run scripts.
# Override any value by exporting it before running a script.

AOS_GROUP="${AOS_GROUP:-1}"
AOS_PORT_MIN=$((30000 + AOS_GROUP * 1000))
AOS_PORT_MAX=$((AOS_PORT_MIN + 999))
AOS_PORT="${AOS_PORT:-$AOS_PORT_MIN}"     # 31000 for g1
AOS_GPU="${AOS_GPU:-0}"                   # CDI index: nvidia.com/gpu=<AOS_GPU>

# cgroup v2 caps for the inference server. The 6A-21 node has ~9.6 GB RAM and
# 10 CPUs, so keep these below that.
AOS_MEMORY="${AOS_MEMORY:-8g}"
AOS_CPUS="${AOS_CPUS:-8}"
AOS_PIDS_LIMIT="${AOS_PIDS_LIMIT:-4096}"

# Workaround for 6A-21: AppArmor only lets /usr/bin/podman (old 4.9.3) CREATE a
# rootless user namespace; the Homebrew podman 6.1.3 can only JOIN one. If
# podman can't enter its namespace, let the old podman create it, then retry.
# Safe to call repeatedly; does nothing when the namespace already exists.
AOS_FALLBACK_PODMAN="${AOS_FALLBACK_PODMAN:-/usr/bin/podman}"
aos_ensure_podman() {
  podman unshare true 2>/dev/null && return 0
  if [[ -x "$AOS_FALLBACK_PODMAN" ]] \
     && "$AOS_FALLBACK_PODMAN" unshare true 2>/dev/null \
     && podman unshare true 2>/dev/null; then
    echo "NOTE: created the podman user namespace with $AOS_FALLBACK_PODMAN (AppArmor workaround)." >&2
    return 0
  fi
  echo "ERROR: rootless podman cannot enter its user namespace." >&2
  echo "Check: podman unshare true ; $AOS_FALLBACK_PODMAN unshare true" >&2
  exit 1
}

aos_check_port() {
  local p="$1"
  if ! [[ "$p" =~ ^[0-9]+$ ]] || (( p < AOS_PORT_MIN || p > AOS_PORT_MAX )); then
    echo "ERROR: port $p is outside group g${AOS_GROUP}'s block ${AOS_PORT_MIN}-${AOS_PORT_MAX}" >&2
    exit 1
  fi
}
