#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=aos_env.sh
source "$SCRIPT_DIR/aos_env.sh"
if [[ $# -ne 1 ]]; then
  echo "Usage: $0 CONTAINER_NAME" >&2
  exit 1
fi
NAME="$1"
aos_ensure_podman
if podman ps --format '{{.Names}}' | grep -Fxq "$NAME"; then
  podman stop "$NAME"
else
  echo "Container is not running: $NAME"
fi
echo "===== GPU STATE AFTER STOP ====="
nvidia-smi
