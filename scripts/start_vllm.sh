#!/usr/bin/env bash
# Rootless-podman port of the class start_vllm.sh (group Mars / g1).
# Changes from the original: sudo docker -> rootless podman, GPU by CDI index
# (not =all), default port inside our block (31000-31999), cgroup v2 caps.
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
IMAGE="docker.io/vllm/vllm-openai:v0.29.0"
DTYPE="bfloat16"
MAX_MODEL_LEN="4096"
GPU_MEMORY_UTILIZATION="0.50"
SEED="42"
PREFIX_CACHING="0"
REASONING_PARSER=""
TRUST_REMOTE_CODE="0"
MEMORY="$AOS_MEMORY"
CPUS="$AOS_CPUS"
PIDS_LIMIT="$AOS_PIDS_LIMIT"

usage(){ cat <<'EOF'
Usage:
  start_vllm.sh --model-id MODEL --served-model API_NAME --container-name NAME
                [--port 31000] [--gpu 0] [--image IMAGE] [--dtype bfloat16]
                [--max-model-len 4096] [--gpu-memory-utilization 0.50]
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
    --image) IMAGE="$2"; shift 2;;
    --dtype) DTYPE="$2"; shift 2;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2;;
    --gpu-memory-utilization) GPU_MEMORY_UTILIZATION="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --enable-prefix-caching) PREFIX_CACHING="1"; shift;;
    --reasoning-parser) REASONING_PARSER="$2"; shift 2;;
    --trust-remote-code) TRUST_REMOTE_CODE="1"; shift;;
    --memory) MEMORY="$2"; shift 2;;
    --cpus) CPUS="$2"; shift 2;;
    --pids-limit) PIDS_LIMIT="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage; exit 1;;
  esac
done

for VAR in MODEL_ID SERVED_MODEL CONTAINER_NAME; do
  [[ -n "${!VAR}" ]] || { echo "ERROR: Missing $VAR" >&2; usage; exit 1; }
done
aos_check_port "$PORT"
aos_ensure_podman

mkdir -p "$ROOT/cache/huggingface" "$ROOT/cache/vllm"
if podman ps -a --format '{{.Names}}' | grep -Fxq "$CONTAINER_NAME"; then
  echo "ERROR: container name already exists: $CONTAINER_NAME" >&2
  echo "Stop/remove the old container first (podman rm $CONTAINER_NAME)." >&2
  exit 1
fi

CACHE_ARG="--no-enable-prefix-caching"
[[ "$PREFIX_CACHING" == "1" ]] && CACHE_ARG="--enable-prefix-caching"
EXTRA_SERVER_ARGS=()
[[ -n "$REASONING_PARSER" ]] && EXTRA_SERVER_ARGS+=(--reasoning-parser "$REASONING_PARSER")
[[ "$TRUST_REMOTE_CODE" == "1" ]] && EXTRA_SERVER_ARGS+=(--trust-remote-code)

cat <<EOF
===== STARTING vLLM (rootless podman) =====
Image          : $IMAGE
Model          : $MODEL_ID
Served name    : $SERVED_MODEL
Container      : $CONTAINER_NAME
GPU (CDI)      : nvidia.com/gpu=$GPU
Endpoint       : http://127.0.0.1:$PORT/v1/chat/completions
Dtype          : $DTYPE
Max model len  : $MAX_MODEL_LEN
GPU mem target : $GPU_MEMORY_UTILIZATION
Prefix caching : $PREFIX_CACHING
Reasoning parser: ${REASONING_PARSER:-none}
Trust remote   : $TRUST_REMOTE_CODE
Seed           : $SEED
cgroup caps    : memory=$MEMORY cpus=$CPUS pids=$PIDS_LIMIT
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
  -v "$ROOT/cache/vllm:/root/.cache/vllm" \
  -e VLLM_USE_FLASHINFER_SAMPLER=0 \
  "$IMAGE" \
    --model "$MODEL_ID" \
    --served-model-name "$SERVED_MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --dtype "$DTYPE" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    "$CACHE_ARG" \
    --generation-config vllm \
    --seed "$SEED" \
    "${EXTRA_SERVER_ARGS[@]}"
