#!/usr/bin/env bash
# Rootless-podman port of the class start_sglang.sh (group Mars / g1).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AOS_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
# shellcheck source=aos_env.sh
source "$SCRIPT_DIR/aos_env.sh"

MODEL_ID=""
SERVED_MODEL=""
CONTAINER_NAME=""
PORT="$AOS_PORT"
GPU="$AOS_GPU"
MEMORY="$AOS_MEMORY"
CPUS="$AOS_CPUS"
PIDS_LIMIT="$AOS_PIDS_LIMIT"
IMAGE="docker.io/lmsysorg/sglang:v0.5.20-cu130"
DTYPE="bfloat16"
CONTEXT_LENGTH="4096"
MEM_FRACTION_STATIC="0.50"
SEED="42"
PREFIX_CACHING="0"
REASONING_PARSER=""
TRUST_REMOTE_CODE="0"

usage(){ cat <<'EOF'
Usage:
  start_sglang.sh --model-id MODEL --served-model API_NAME --container-name NAME
                  [--port 31000] [--gpu 0] [--image IMAGE] [--dtype bfloat16]
                  [--context-length 4096] [--mem-fraction-static 0.50]
                  [--seed 42] [--enable-prefix-caching]
                  [--reasoning-parser NAME] [--trust-remote-code]
                  [--memory 8g] [--cpus 8] [--pids-limit 4096]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-id) MODEL_ID="$2"; shift 2;;
    --served-model) SERVED_MODEL="$2"; shift 2;;
    --container-name) CONTAINER_NAME="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --gpu) GPU="$2"; shift 2;;
    --memory) MEMORY="$2"; shift 2;;
    --cpus) CPUS="$2"; shift 2;;
    --pids-limit) PIDS_LIMIT="$2"; shift 2;;
    --image) IMAGE="$2"; shift 2;;
    --dtype) DTYPE="$2"; shift 2;;
    --context-length) CONTEXT_LENGTH="$2"; shift 2;;
    --mem-fraction-static) MEM_FRACTION_STATIC="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --enable-prefix-caching) PREFIX_CACHING="1"; shift;;
    --reasoning-parser) REASONING_PARSER="$2"; shift 2;;
    --trust-remote-code) TRUST_REMOTE_CODE="1"; shift;;
    -h|--help) usage; exit 0;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage; exit 1;;
  esac
done

for VAR in MODEL_ID SERVED_MODEL CONTAINER_NAME; do
  [[ -n "${!VAR}" ]] || { echo "ERROR: Missing $VAR" >&2; usage; exit 1; }
done
aos_check_port "$PORT"
aos_ensure_podman

mkdir -p "$ROOT/cache/huggingface" "$ROOT/cache/sglang"
if podman ps -a --format '{{.Names}}' | grep -Fxq "$CONTAINER_NAME"; then
  echo "ERROR: container name already exists: $CONTAINER_NAME" >&2
  echo "Stop/remove the old container first (podman rm $CONTAINER_NAME)." >&2
  exit 1
fi

EXTRA_SERVER_ARGS=(--sampling-defaults openai --random-seed "$SEED")
[[ "$PREFIX_CACHING" != "1" ]] && EXTRA_SERVER_ARGS+=(--disable-radix-cache)
[[ -n "$REASONING_PARSER" ]] && EXTRA_SERVER_ARGS+=(--reasoning-parser "$REASONING_PARSER")
[[ "$TRUST_REMOTE_CODE" == "1" ]] && EXTRA_SERVER_ARGS+=(--trust-remote-code)

cat <<EOF
===== STARTING SGLang (rootless podman) =====
Image           : $IMAGE
Model           : $MODEL_ID
Served name     : $SERVED_MODEL
Container       : $CONTAINER_NAME
Endpoint        : http://127.0.0.1:$PORT/v1/chat/completions
Dtype           : $DTYPE
Context length  : $CONTEXT_LENGTH
GPU mem target  : $MEM_FRACTION_STATIC
Prefix caching  : $PREFIX_CACHING
Reasoning parser: ${REASONING_PARSER:-none}
Trust remote    : $TRUST_REMOTE_CODE
Seed            : $SEED
GPU (CDI)       : nvidia.com/gpu=$GPU
cgroup caps     : memory=$MEMORY cpus=$CPUS pids=$PIDS_LIMIT
EOF

exec podman run --rm \
  --name "$CONTAINER_NAME" \
  --device "nvidia.com/gpu=$GPU" \
  --ipc=host \
  --network=host \
  --memory "$MEMORY" \
  --cpus "$CPUS" \
  --pids-limit "$PIDS_LIMIT" \
  -v "$ROOT/cache/huggingface:/root/.cache/huggingface" \
  -v "$ROOT/cache/sglang:/root/.cache/sglang" \
  --entrypoint python3 \
  "$IMAGE" \
    -m sglang.launch_server \
    --model-path "$MODEL_ID" \
    --served-model-name "$SERVED_MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --dtype "$DTYPE" \
    --context-length "$CONTEXT_LENGTH" \
    --mem-fraction-static "$MEM_FRACTION_STATIC" \
    "${EXTRA_SERVER_ARGS[@]}"
