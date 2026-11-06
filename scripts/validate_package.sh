#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
python3 -m py_compile "$ROOT/scripts/run_bench.py" "$ROOT/scripts/collect_sweep_summaries.py" "$ROOT/scripts/summarize_results.py" "$ROOT/scripts/summarize_gpu.py" "$ROOT/evaluators/gsm8k.py"
bash -n "$ROOT/scripts/run_experiment.sh" "$ROOT/scripts/run_full_sweep.sh" "$ROOT/scripts/start_vllm.sh" "$ROOT/scripts/start_sglang.sh" "$ROOT/scripts/stop_server.sh"
echo "Static validation passed."
