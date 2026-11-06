# Final framework notes

This package is intentionally engine/model/workload parameterized.

## You should NOT create separate benchmark runners
Do not make `run_gsm8k.py`, `run_mmlu.py`, `run_bbh.py`, etc. The generic request/timing code stays the same.

## For each workload add only
- `bench/<workload>.jsonl`
- `evaluators/<workload>.py`

## For each server/model change only the launcher arguments
- engine launcher (`start_vllm.sh` or `start_sglang.sh`)
- model ID / served model / container name
- context/memory settings
- reasoning parser if required

## For each sweep change only command arguments
- engine/container/model
- workload/input/evaluator
- concurrency levels
- max output tokens
- decoding/sampling settings

## Before headline data
1. smoke test
2. pilot evaluator correctness
3. verify zero request/evaluation errors
4. verify `Length-truncated: 0` or document intentional truncation
5. verify no foreign GPU process
6. dry-run full schedule
7. freeze settings, dataset, and evaluator
