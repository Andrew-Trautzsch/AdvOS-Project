#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AOS_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
# shellcheck source=aos_env.sh
source "$SCRIPT_DIR/aos_env.sh"

ENGINE=""
SERVER_CONTAINER=""
MODEL_ID=""
SERVED_MODEL=""
WORKLOAD=""
INPUT=""
EVALUATOR_FILE=""
CONCURRENCY=""
ITEM_REPETITIONS="1"
PRESERVE_ORDER="0"
MAX_TOKENS="256"
TEMPERATURE="0"
TOP_P=""
TOP_K=""
EXTRA_REQUEST_JSON=""
SEED="42"
TAG=""
REQUEST_TIMEOUT="600"
BENCH_IMAGE="${BENCH_IMAGE:-aos-benchmark:2.0}"
URL="${URL:-http://127.0.0.1:${AOS_PORT}/v1/chat/completions}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:${AOS_PORT}/v1/models}"
OVERWRITE="0"
DRY_RUN="0"
STRICT_GPU="0"

usage() {
  cat <<'EOF'
Usage:
  run_experiment.sh \
    --engine ENGINE \
    --server-container CONTAINER \
    --model-id MODEL_ID \
    --served-model SERVED_MODEL \
    --workload WORKLOAD \
    --input RELATIVE_JSONL \
    --evaluator-file RELATIVE_PY \
    --concurrency N \
    [--item-repetitions N] [--preserve-order] [--max-tokens N] [--temperature FLOAT]
    [--top-p FLOAT] [--top-k N] [--extra-request-json JSON]
    [--seed N] [--request-timeout SECONDS] [--tag NAME]
    [--url URL] [--health-url URL] [--benchmark-image IMAGE]
    [--overwrite] [--dry-run] [--strict-gpu]

  --preserve-order  keep input file order; use --concurrency 1 for sequential replay
  HumanEval (evaluators/humaneval.py) is automatically graded after timed inference.

  --strict-gpu  abort (exit 5) on a foreign GPU process instead of keeping
                the run and marking it measurement_valid=false
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --engine) ENGINE="$2"; shift 2 ;;
    --server-container) SERVER_CONTAINER="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --served-model) SERVED_MODEL="$2"; shift 2 ;;
    --workload) WORKLOAD="$2"; shift 2 ;;
    --input) INPUT="$2"; shift 2 ;;
    --evaluator-file) EVALUATOR_FILE="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --item-repetitions) ITEM_REPETITIONS="$2"; shift 2 ;;
    --preserve-order) PRESERVE_ORDER="1"; shift ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --temperature) TEMPERATURE="$2"; shift 2 ;;
    --top-p) TOP_P="$2"; shift 2 ;;
    --top-k) TOP_K="$2"; shift 2 ;;
    --extra-request-json) EXTRA_REQUEST_JSON="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --request-timeout) REQUEST_TIMEOUT="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --url) URL="$2"; shift 2 ;;
    --health-url) HEALTH_URL="$2"; shift 2 ;;
    --benchmark-image) BENCH_IMAGE="$2"; shift 2 ;;
    --overwrite) OVERWRITE="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    --strict-gpu) STRICT_GPU="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

for VAR in ENGINE SERVER_CONTAINER MODEL_ID SERVED_MODEL WORKLOAD INPUT EVALUATOR_FILE CONCURRENCY; do
  if [[ -z "${!VAR}" ]]; then
    echo "ERROR: Missing --$(echo "$VAR" | tr '[:upper:]_' '[:lower:]-')" >&2
    usage
    exit 1
  fi
done

if ! [[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: concurrency must be a positive integer" >&2
  exit 1
fi
if ! [[ "$ITEM_REPETITIONS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: item-repetitions must be a positive integer" >&2
  exit 1
fi

INPUT_HOST="$ROOT/$INPUT"
EVALUATOR_HOST="$ROOT/$EVALUATOR_FILE"
[[ -f "$INPUT_HOST" ]] || { echo "ERROR: Dataset not found: $INPUT_HOST" >&2; exit 1; }
[[ -f "$EVALUATOR_HOST" ]] || { echo "ERROR: Evaluator not found: $EVALUATOR_HOST" >&2; exit 1; }

AUTO_GRADE_HUMANEVAL="0"
if [[ "$EVALUATOR_HOST" -ef "$ROOT/evaluators/humaneval.py" ]]; then
  AUTO_GRADE_HUMANEVAL="1"
  for f in "$ROOT/scripts/grade_humaneval.py" "$ROOT/evaluators/humaneval_worker.py"; do
    [[ -f "$f" ]] || { echo "ERROR: HumanEval grading file not found: $f" >&2; exit 1; }
  done
  command -v python3 >/dev/null || { echo "ERROR: HumanEval grading requires host python3." >&2; exit 1; }
fi

mkdir -p "$ROOT/results" "$ROOT/logs"
slugify(){ printf '%s' "$1" | tr '/: ' '---' | tr -cd '[:alnum:]_.-'; }
if [[ -z "$TAG" ]]; then
  TAG="${ENGINE}__$(slugify "$MODEL_ID")__${WORKLOAD}__c${CONCURRENCY}__ir${ITEM_REPETITIONS}__s${SEED}"
fi
RUN_ID="$TAG"
RESULT_CSV="$ROOT/results/${TAG}.csv"
GPU_CSV="$ROOT/results/${TAG}_gpu.csv"
META_FILE="$ROOT/results/${TAG}.meta.txt"
SUMMARY_JSON="$ROOT/results/${TAG}.summary.json"
GRADED_CSV="$ROOT/results/${TAG}.graded.csv"
GRADED_SUMMARY="$ROOT/results/${TAG}.graded.summary.json"
OUTPUT_FILES=("$RESULT_CSV" "$GPU_CSV" "$META_FILE" "$SUMMARY_JSON")
if [[ "$AUTO_GRADE_HUMANEVAL" == "1" ]]; then
  OUTPUT_FILES+=("$GRADED_CSV" "$GRADED_SUMMARY")
fi

if [[ "$OVERWRITE" != "1" ]]; then
  for f in "${OUTPUT_FILES[@]}"; do
    if [[ -e "$f" ]]; then
      echo "ERROR: Output already exists: $f" >&2
      echo "Use a different --tag or explicitly pass --overwrite." >&2
      exit 1
    fi
  done
fi

cat <<EOF
===== EXPERIMENT CONFIGURATION =====
Root             : $ROOT
Engine           : $ENGINE
Server container : $SERVER_CONTAINER
Model ID         : $MODEL_ID
Served model     : $SERVED_MODEL
Workload         : $WORKLOAD
Dataset          : $INPUT
Evaluator        : $EVALUATOR_FILE
Concurrency      : $CONCURRENCY
Item repetitions : $ITEM_REPETITIONS
Preserve order   : $PRESERVE_ORDER
HumanEval grading: $AUTO_GRADE_HUMANEVAL
Max tokens       : $MAX_TOKENS
Temperature      : $TEMPERATURE
Top-p            : ${TOP_P:-engine-default}
Top-k            : ${TOP_K:-engine-default}
Extra request    : ${EXTRA_REQUEST_JSON:-none}
Seed             : $SEED
Tag              : $TAG
URL              : $URL
EOF

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY RUN: validation stopped before contacting podman/GPU/server."
  exit 0
fi

aos_ensure_podman
if ! podman image inspect "$BENCH_IMAGE" >/dev/null 2>&1; then
  echo "ERROR: Benchmark image not found: $BENCH_IMAGE" >&2
  echo "Build it once with:" >&2
  echo "  podman build --network=host -f docker/Dockerfile.benchmark -t $BENCH_IMAGE ." >&2
  exit 6
fi

if ! podman ps --format '{{.Names}}' | grep -Fxq "$SERVER_CONTAINER"; then
  echo "ERROR: server container not running: $SERVER_CONTAINER" >&2
  exit 2
fi

API_RESPONSE="$(curl -fsS "$HEALTH_URL")"
if ! printf '%s' "$API_RESPONSE" | grep -Fq "$SERVED_MODEL"; then
  echo "ERROR: served model not found in API response: $SERVED_MODEL" >&2
  exit 3
fi
echo "API healthy."

echo "===== PRE-RUN GPU STATE ====="
nvidia-smi
echo

# podman top "hpid" gives host PIDs, which is what host nvidia-smi reports.
mapfile -t SERVER_PIDS < <(podman top "$SERVER_CONTAINER" hpid | tail -n +2 | awk '{print $1}')
mapfile -t GPU_PIDS < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | awk 'NF {print $1}')
if [[ "${#GPU_PIDS[@]}" -eq 0 ]]; then
  echo "ERROR: No GPU compute process detected for the inference server." >&2
  exit 4
fi
FOREIGN_PIDS=()
for GPU_PID in "${GPU_PIDS[@]}"; do
  FOUND=0
  for SERVER_PID in "${SERVER_PIDS[@]}"; do
    [[ "$GPU_PID" == "$SERVER_PID" ]] && FOUND=1
  done
  if [[ "$FOUND" -ne 1 ]]; then
    FOREIGN_PIDS+=("$GPU_PID")
    echo "WARNING: Unexpected GPU process PID=$GPU_PID" >&2
    ps -fp "$GPU_PID" >&2 || true
  fi
done
MEASUREMENT_VALID="true"
if [[ "${#FOREIGN_PIDS[@]}" -gt 0 ]]; then
  if [[ "$STRICT_GPU" == "1" ]]; then
    echo "ERROR: foreign GPU process present and --strict-gpu set." >&2
    exit 5
  fi
  # Project rule: keep the run, mark it invalid, and report it.
  MEASUREMENT_VALID="false"
  echo "Run will be kept and marked measurement_valid=false." >&2
else
  echo "Only expected inference-server GPU processes detected."
fi

SERVER_IMAGE="$(podman inspect --format '{{.ImageName}}' "$SERVER_CONTAINER")"
SERVER_IMAGE_ID="$(podman inspect --format '{{.Image}}' "$SERVER_CONTAINER")"
SERVER_IMAGE_DIGEST="$(podman inspect --format '{{.ImageDigest}}' "$SERVER_CONTAINER" 2>/dev/null || echo unknown)"
BENCH_IMAGE_ID="$(podman image inspect --format '{{.Id}}' "$BENCH_IMAGE")"
# Extra witness fields required by the project measurement rules.
read_pressure(){ [[ -r "/proc/pressure/$1" ]] && head -1 "/proc/pressure/$1" || echo unavailable; }
GPU_THROTTLE="$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader 2>/dev/null | head -1 | xargs || true)"
[[ -n "$GPU_THROTTLE" ]] || GPU_THROTTLE="$(nvidia-smi --query-gpu=clocks_throttle_reasons.active --format=csv,noheader 2>/dev/null | head -1 | xargs || echo unknown)"
PODMAN_VERSION="$(podman --version 2>/dev/null | awk '{print $3}')"
CTK_VERSION="$(nvidia-ctk --version 2>/dev/null | head -1 | awk '{print $NF}')"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | xargs)"
GPU_UUID="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1 | xargs)"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | xargs)"
INPUT_SHA256="$(sha256sum "$INPUT_HOST" | awk '{print $1}')"
EVALUATOR_SHA256="$(sha256sum "$EVALUATOR_HOST" | awk '{print $1}')"
RUN_BENCH_SHA256="$(sha256sum "$ROOT/scripts/run_bench.py" | awk '{print $1}')"
START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

cat > "$META_FILE" <<EOF
run_id=$RUN_ID
start_utc=$START_UTC
hostname=$(hostname)
kernel=$(uname -r)
engine=$ENGINE
server_container=$SERVER_CONTAINER
server_image=$SERVER_IMAGE
server_image_id=$SERVER_IMAGE_ID
model_id=$MODEL_ID
served_model=$SERVED_MODEL
workload=$WORKLOAD
input=$INPUT
input_sha256=$INPUT_SHA256
evaluator_file=$EVALUATOR_FILE
evaluator_sha256=$EVALUATOR_SHA256
run_bench_sha256=$RUN_BENCH_SHA256
concurrency=$CONCURRENCY
item_repetitions=$ITEM_REPETITIONS
preserve_order=$PRESERVE_ORDER
humaneval_auto_grade=$AUTO_GRADE_HUMANEVAL
max_tokens=$MAX_TOKENS
temperature=$TEMPERATURE
top_p=${TOP_P:-}
top_k=${TOP_K:-}
extra_request_json=$EXTRA_REQUEST_JSON
seed=$SEED
request_timeout=$REQUEST_TIMEOUT
url=$URL
health_url=$HEALTH_URL
benchmark_image=$BENCH_IMAGE
benchmark_image_id=$BENCH_IMAGE_ID
gpu_name=$GPU_NAME
gpu_uuid=$GPU_UUID
driver_version=$DRIVER_VERSION
server_image_digest=$SERVER_IMAGE_DIGEST
podman_version=$PODMAN_VERSION
nvidia_ctk_version=${CTK_VERSION:-unknown}
gpu_cdi_device=nvidia.com/gpu=$AOS_GPU
measurement_valid=$MEASUREMENT_VALID
foreign_gpu_pids=${FOREIGN_PIDS[*]:-}
loadavg=$(cut -d' ' -f1-3 /proc/loadavg)
pressure_cpu=$(read_pressure cpu)
pressure_memory=$(read_pressure memory)
pressure_io=$(read_pressure io)
gpu_throttle_reasons=$GPU_THROTTLE
EOF

MONITOR_PID=""
cleanup(){
  if [[ -n "${MONITOR_PID:-}" ]] && kill -0 "$MONITOR_PID" 2>/dev/null; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

nvidia-smi \
  --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv -lms 200 > "$GPU_CSV" &
MONITOR_PID=$!
sleep 0.3

set +e
BENCH_ARGS=(
  --url "$URL"
  --engine "$ENGINE"
  --model-id "$MODEL_ID"
  --model "$SERVED_MODEL"
  --workload "$WORKLOAD"
  --input "/workspace/$INPUT"
  --evaluator-file "/workspace/$EVALUATOR_FILE"
  --output "/workspace/results/${TAG}.csv"
  --summary-output "/workspace/results/${TAG}.summary.json"
  --run-id "$RUN_ID"
  --concurrency "$CONCURRENCY"
  --item-repetitions "$ITEM_REPETITIONS"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --seed "$SEED"
  --timeout "$REQUEST_TIMEOUT"
)
[[ "$PRESERVE_ORDER" == "1" ]] && BENCH_ARGS+=(--preserve-order)
[[ -n "$TOP_P" ]] && BENCH_ARGS+=(--top-p "$TOP_P")
[[ -n "$TOP_K" ]] && BENCH_ARGS+=(--top-k "$TOP_K")
[[ -n "$EXTRA_REQUEST_JSON" ]] && BENCH_ARGS+=(--extra-request-json "$EXTRA_REQUEST_JSON")

podman run --rm \
  --network host \
  --userns=keep-id \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$ROOT:/workspace" \
  "$BENCH_IMAGE" \
  "${BENCH_ARGS[@]}"
STATUS=$?
set -e
sleep 0.3
cleanup
trap - EXIT INT TERM

END_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat >> "$META_FILE" <<EOF
end_utc=$END_UTC
benchmark_exit_code=$STATUS
EOF

if [[ "$STATUS" -ne 0 ]]; then
  echo "ERROR: benchmark client exited with status $STATUS" >&2
  exit "$STATUS"
fi

# GPU monitoring and inference timing have already ended above. Grade only
# after a successful client run; preserve the original CSV and timing summary.
if [[ "$AUTO_GRADE_HUMANEVAL" == "1" ]]; then
  echo "===== HUMANEVAL FUNCTIONAL GRADING ====="
  if [[ "$OVERWRITE" == "1" ]]; then
    rm -f "$GRADED_CSV" "$GRADED_SUMMARY"
  fi
  if python3 "$ROOT/scripts/grade_humaneval.py" \
      --input "$INPUT_HOST" \
      --results "$RESULT_CSV" \
      --output "$GRADED_CSV" \
      --summary-output "$GRADED_SUMMARY" \
      --runtime podman \
      --image "$BENCH_IMAGE"; then
    GRADING_STATUS=0
  else
    GRADING_STATUS=$?
  fi
  echo "humaneval_grading_exit_code=$GRADING_STATUS" >> "$META_FILE"
  if [[ "$GRADING_STATUS" -ne 0 ]]; then
    echo "ERROR: inference completed, but HumanEval grading failed (exit $GRADING_STATUS)." >&2
    echo "Inference results are preserved: $RESULT_CSV" >&2
    exit "$GRADING_STATUS"
  fi
fi

echo "===== EXPERIMENT COMPLETE ====="
echo "Results : $RESULT_CSV"
echo "GPU log : $GPU_CSV"
echo "Metadata: $META_FILE"
echo "Summary : $SUMMARY_JSON"
if [[ "$AUTO_GRADE_HUMANEVAL" == "1" ]]; then
  echo "Graded  : $GRADED_CSV"
  echo "Correctness summary: $GRADED_SUMMARY"
fi
