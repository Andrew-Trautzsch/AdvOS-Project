#!/usr/bin/env bash
# gpu_lock.sh — run a measurement while holding an exclusive lock on the GPU.
#
# Stand-in for the course's `aosrun measure`, which is not installed on 6A-21.
# A second measurement started while the lock is held is refused (exit 75),
# which is the behavior M1 asks us to demonstrate.
#
# Works across teammates: the lock lives in a shared directory
# (/tmp/aos-g<GROUP> by default) with world-writable files, so any group member
# can take it or be refused by it. It only coordinates runs that use this
# script; it cannot see other groups.
#
# Usage: scripts/gpu_lock.sh <command> [args...]
#   e.g. scripts/gpu_lock.sh scripts/run_experiment.sh --engine vllm ...
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=aos_env.sh
source "$SCRIPT_DIR/aos_env.sh"

[[ $# -gt 0 ]] || { echo "Usage: $0 <command> [args...]" >&2; exit 1; }

LOCK_DIR="${AOS_LOCK_DIR:-/tmp/aos-g${AOS_GROUP}}"
LOCK_FILE="$LOCK_DIR/$(hostname -s)-gpu${AOS_GPU}.lock"
INFO_FILE="${LOCK_FILE}.holder"

# Shared directory: whoever creates it first opens it to the whole group.
if [[ ! -d "$LOCK_DIR" ]]; then
  mkdir -p "$LOCK_DIR" 2>/dev/null || true
  chmod 0777 "$LOCK_DIR" 2>/dev/null || true
fi
if [[ ! -w "$LOCK_DIR" ]]; then
  echo "ERROR: lock directory $LOCK_DIR is not writable by $(id -un)." >&2
  echo "Ask whoever owns it to run: chmod 0777 $LOCK_DIR" >&2
  exit 1
fi
[[ -e "$LOCK_FILE" ]] || (umask 000; : >> "$LOCK_FILE")

# Read-only open is enough for flock and works no matter who created the file.
exec 9<"$LOCK_FILE"
if ! flock -n 9; then
  echo "REFUSED: GPU ${AOS_GPU} on $(hostname -s) is locked by another measurement run." >&2
  [[ -r "$INFO_FILE" ]] && echo "Held by: $(cat "$INFO_FILE")" >&2
  exit 75
fi

rm -f "$INFO_FILE"
(umask 000; echo "user=$(id -un) pid=$$ since=$(date -Is) cmd=$*" > "$INFO_FILE")
trap 'rm -f "$INFO_FILE"' EXIT
echo "LOCK ACQUIRED: $LOCK_FILE"
"$@"
