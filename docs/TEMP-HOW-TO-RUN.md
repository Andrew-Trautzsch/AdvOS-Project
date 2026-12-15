# Temporary run commands

Run on the GPU node. Requires generated JSONL files and the updated scripts.

## Start server (inside tmux)

```bash
cd /home/jmacambi_stu/AdvOS-Project
export TMPDIR="/data/$USER/tmp"

bash scripts/start_vllm.sh \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --served-model qwen25-1.5b \
  --container-name vllm-qwen15b \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.50 \
  --enable-prefix-caching
```

Wait for `Application startup complete`. Run the following in another terminal
on the same node.

## Run evaluator

Set `benchmark` to `gsm8k`, `bbh`, `humaneval`, or `ifeval`. Use a new tag for each run.
For HumanEval, use `--max-tokens 1024`. Functional grading runs automatically
after inference using the existing benchmark image.

```bash
cd /home/jmacambi_stu/AdvOS-Project
benchmark=bbh
run_tag="${benchmark}_replay_cache_on"

bash scripts/gpu_lock.sh bash scripts/run_experiment.sh \
  --engine vllm \
  --server-container vllm-qwen15b \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --served-model qwen25-1.5b \
  --workload "${benchmark}_rq3" \
  --input "benchmark-data/generated-benchmarks/${benchmark}-sessions.jsonl" \
  --evaluator-file "evaluators/${benchmark}.py" \
  --preserve-order \
  --concurrency 1 \
  --max-tokens 512 \
  --temperature 0 \
  --seed 42 \
  --tag "$run_tag"
```

For other generated files, change `--input` and the run tag.
`--preserve-order --concurrency 1` runs replay turns sequentially.

## Get results

```bash
python3 scripts/summarize_results.py "results/${run_tag}.csv"
cat "results/${run_tag}.summary.json"
```

Per-request answers, correctness, and `ttft_ms`: `results/<run_tag>.csv`.

For HumanEval, the command also prints functional correctness and saves:

```bash
cat "results/${run_tag}.graded.summary.json"
```

Per-response code test results: `results/<run_tag>.graded.csv`.
No extra grading command or image build is needed.

## Stop / compare cache OFF

```bash
bash scripts/stop_server.sh vllm-qwen15b
```

Restart without `--enable-prefix-caching`; rerun the same input using
`run_tag="${benchmark}_replay_cache_off"`.


## IFEval (one-time image update)

```bash
export TMPDIR="/data/$USER/tmp"
podman build --network=host -f docker/Dockerfile.benchmark -t aos-benchmark:2.0 .
```

Use the same run command with `benchmark=ifeval` and start with
`--max-tokens 2048`; check truncation. Long histories/system prompts may need a
larger server context limit (for example `--max-model-len 16384`). Grading is
automatic after timed inference. Four scores are in the normal summary JSON
under `evaluation_metrics`; per-instruction results are in CSV `evaluation_details`.
No separate response-bank preparation or grading command.
