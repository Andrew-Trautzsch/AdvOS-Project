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
CONCURRENCIES=""
RUN_REPETITIONS="1"
ITEM_REPETITIONS="1"
MAX_TOKENS="256"
TEMPERATURE="0"
TOP_P=""
TOP_K=""
EXTRA_REQUEST_JSON=""
SEED="42"
TAG_PREFIX=""
RANDOMIZE_ORDER="0"
COOLDOWN_SECONDS="0"
REQUEST_TIMEOUT="600"
URL="${URL:-http://127.0.0.1:${AOS_PORT}/v1/chat/completions}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:${AOS_PORT}/v1/models}"
BENCH_IMAGE="${BENCH_IMAGE:-aos-benchmark:2.0}"
OVERWRITE="0"
DRY_RUN="0"

usage(){ cat <<'EOF'
Usage:
  run_full_sweep.sh \
    --engine ENGINE \
    --server-container CONTAINER \
    --model-id MODEL_ID \
    --served-model SERVED_MODEL \
    --workload WORKLOAD \
    --input RELATIVE_JSONL \
    --evaluator-file RELATIVE_PY \
    --concurrencies 1,4,8,16 \
    [--run-repetitions N] [--item-repetitions N]
    [--max-tokens N] [--temperature FLOAT]
    [--top-p FLOAT] [--top-k N] [--extra-request-json JSON] [--seed N]
    [--tag-prefix PREFIX] [--randomize-order]
    [--cooldown-seconds N] [--request-timeout N]
    [--url URL] [--health-url URL] [--benchmark-image IMAGE]
    [--overwrite] [--dry-run]

Notes:
  --run-repetitions repeats the entire experiment at each concurrency and creates
  independent result files. --item-repetitions repeats dataset items inside one run.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --engine) ENGINE="$2"; shift 2;;
    --server-container) SERVER_CONTAINER="$2"; shift 2;;
    --model-id) MODEL_ID="$2"; shift 2;;
    --served-model) SERVED_MODEL="$2"; shift 2;;
    --workload) WORKLOAD="$2"; shift 2;;
    --input) INPUT="$2"; shift 2;;
    --evaluator-file) EVALUATOR_FILE="$2"; shift 2;;
    --concurrencies) CONCURRENCIES="$2"; shift 2;;
    --run-repetitions) RUN_REPETITIONS="$2"; shift 2;;
    --item-repetitions) ITEM_REPETITIONS="$2"; shift 2;;
    --max-tokens) MAX_TOKENS="$2"; shift 2;;
    --temperature) TEMPERATURE="$2"; shift 2;;
    --top-p) TOP_P="$2"; shift 2;;
    --top-k) TOP_K="$2"; shift 2;;
    --extra-request-json) EXTRA_REQUEST_JSON="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --tag-prefix) TAG_PREFIX="$2"; shift 2;;
    --randomize-order) RANDOMIZE_ORDER="1"; shift;;
    --cooldown-seconds) COOLDOWN_SECONDS="$2"; shift 2;;
    --request-timeout) REQUEST_TIMEOUT="$2"; shift 2;;
    --url) URL="$2"; shift 2;;
    --health-url) HEALTH_URL="$2"; shift 2;;
    --benchmark-image) BENCH_IMAGE="$2"; shift 2;;
    --overwrite) OVERWRITE="1"; shift;;
    --dry-run) DRY_RUN="1"; shift;;
    -h|--help) usage; exit 0;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage; exit 1;;
  esac
done

for VAR in ENGINE SERVER_CONTAINER MODEL_ID SERVED_MODEL WORKLOAD INPUT EVALUATOR_FILE CONCURRENCIES; do
  [[ -n "${!VAR}" ]] || { echo "ERROR: Missing required value: $VAR" >&2; usage; exit 1; }
done
[[ "$RUN_REPETITIONS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: run-repetitions must be positive" >&2; exit 1; }
[[ "$ITEM_REPETITIONS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: item-repetitions must be positive" >&2; exit 1; }
[[ "$COOLDOWN_SECONDS" =~ ^[0-9]+$ ]] || { echo "ERROR: cooldown-seconds must be >= 0" >&2; exit 1; }

slugify(){ printf '%s' "$1" | tr '/: ' '---' | tr -cd '[:alnum:]_.-'; }
if [[ -z "$TAG_PREFIX" ]]; then
  TAG_PREFIX="${ENGINE}__$(slugify "$MODEL_ID")__${WORKLOAD}"
fi

IFS=',' read -r -a LEVELS <<< "$CONCURRENCIES"
for C in "${LEVELS[@]}"; do
  [[ "$C" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: invalid concurrency: $C" >&2; exit 1; }
done

# Build the full run schedule as "runrep|concurrency" entries.
SCHEDULE=()
for ((R=1; R<=RUN_REPETITIONS; R++)); do
  CURRENT=("${LEVELS[@]}")
  if [[ "$RANDOMIZE_ORDER" == "1" ]]; then
    mapfile -t CURRENT < <(printf '%s\n' "${CURRENT[@]}" | python3 -c 'import random,sys; xs=[x.strip() for x in sys.stdin if x.strip()]; random.Random('"$((SEED + R - 1))"').shuffle(xs); print("\n".join(xs))')
  fi
  for C in "${CURRENT[@]}"; do SCHEDULE+=("${R}|${C}"); done
done

cat <<EOF
===== FULL SWEEP PLAN =====
Engine            : $ENGINE
Model             : $MODEL_ID
Workload          : $WORKLOAD
Evaluator         : $EVALUATOR_FILE
Concurrencies     : $CONCURRENCIES
Run repetitions   : $RUN_REPETITIONS
Item repetitions  : $ITEM_REPETITIONS
Randomize order   : $RANDOMIZE_ORDER
Temperature       : $TEMPERATURE
Top-p             : ${TOP_P:-engine-default}
Top-k             : ${TOP_K:-engine-default}
Extra request     : ${EXTRA_REQUEST_JSON:-none}
Base seed         : $SEED
Tag prefix        : $TAG_PREFIX
Total run files   : ${#SCHEDULE[@]}
EOF
printf 'Order             :'
for ENTRY in "${SCHEDULE[@]}"; do IFS='|' read -r R C <<< "$ENTRY"; printf ' [r%s:c%s]' "$R" "$C"; done
printf '\n\n'

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY RUN ONLY. No benchmark was started."
  exit 0
fi

for ENTRY in "${SCHEDULE[@]}"; do
  IFS='|' read -r R C <<< "$ENTRY"
  RUN_SEED=$((SEED + R - 1))
  TAG="${TAG_PREFIX}__c${C}__run${R}__s${RUN_SEED}"
  echo
  echo "################################################################"
  echo "Starting independent run $R / $RUN_REPETITIONS at concurrency $C"
  echo "Tag: $TAG"
  echo "################################################################"

  ARGS=(
    --engine "$ENGINE"
    --server-container "$SERVER_CONTAINER"
    --model-id "$MODEL_ID"
    --served-model "$SERVED_MODEL"
    --workload "$WORKLOAD"
    --input "$INPUT"
    --evaluator-file "$EVALUATOR_FILE"
    --concurrency "$C"
    --item-repetitions "$ITEM_REPETITIONS"
    --max-tokens "$MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --seed "$RUN_SEED"
    --request-timeout "$REQUEST_TIMEOUT"
    --tag "$TAG"
    --url "$URL"
    --health-url "$HEALTH_URL"
    --benchmark-image "$BENCH_IMAGE"
  )
  [[ -n "$TOP_P" ]] && ARGS+=(--top-p "$TOP_P")
  [[ -n "$TOP_K" ]] && ARGS+=(--top-k "$TOP_K")
  [[ -n "$EXTRA_REQUEST_JSON" ]] && ARGS+=(--extra-request-json "$EXTRA_REQUEST_JSON")
  [[ "$OVERWRITE" == "1" ]] && ARGS+=(--overwrite)
  "$SCRIPT_DIR/run_experiment.sh" "${ARGS[@]}"

  if (( COOLDOWN_SECONDS > 0 )); then
    echo "Cooldown: sleeping ${COOLDOWN_SECONDS}s"
    sleep "$COOLDOWN_SECONDS"
  fi
done

python3 "$SCRIPT_DIR/collect_sweep_summaries.py" \
  --results-dir "$ROOT/results" \
  --prefix "$TAG_PREFIX" \
  --output "$ROOT/results/${TAG_PREFIX}__sweep_summary.csv"

echo
echo "===== FULL SWEEP COMPLETE ====="
echo "Sweep summary: $ROOT/results/${TAG_PREFIX}__sweep_summary.csv"
