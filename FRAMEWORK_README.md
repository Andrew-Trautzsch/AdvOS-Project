# AOS 2026 Student Benchmark Framework — FINAL

> **Group Mars (g1) port:** this copy runs on rootless podman instead of `sudo docker`.
> See `PORTING.md` for every change, the reasons, and what is still blocked.

This package is designed so **the same benchmark framework is used for the class project and the research measurements**. Students do not rewrite the benchmark runner for each model, engine, or workload. They change only command-line arguments and provide the benchmark-specific dataset/evaluator.

## What stays common
- `scripts/run_bench.py` — generic OpenAI-compatible asynchronous benchmark client
- `scripts/run_experiment.sh` — one controlled run + GPU witness + metadata
- `scripts/run_full_sweep.sh` — concurrency sweep + independent whole-run repetitions
- `scripts/start_vllm.sh` / `scripts/start_sglang.sh` — parameterized engine launchers
- common CSV/summary/metadata format
- benchmark-client container image `aos-benchmark:2.0` (built with podman)

## What students add/change
For each assigned workload, students provide:
1. `bench/<workload>.jsonl` — the dataset/subset used for the experiment
2. `evaluators/<workload>.py` — the workload-specific prompt/checker following `docs/EVALUATOR_CONTRACT.md`

Only `evaluators/gsm8k.py` is included as a complete example. Do not hard-code new benchmarks into `run_bench.py`.

---

## 1. One-time package preparation

```bash
cd ~/Mars/AdvOS-Project
chmod u+x scripts/*.sh scripts/*.py
./scripts/validate_package.sh
podman build --network=host -f docker/Dockerfile.benchmark -t aos-benchmark:2.0 .
```

The benchmark image is built **once per node**. Editing `run_bench.py` later does not require rebuilding because the project directory is bind-mounted into the benchmark container.

---

## 2. Validated smoke-test server (vLLM + Qwen2.5-1.5B)

```bash
./scripts/start_vllm.sh \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --served-model qwen25-1.5b \
  --container-name vllm-qwen15b-a40 \
  --port 31000 \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.50 \
  --seed 42
```

Wait for `Application startup complete`.

Then in another terminal:

```bash
./scripts/run_experiment.sh \
  --engine vllm \
  --server-container vllm-qwen15b-a40 \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --served-model qwen25-1.5b \
  --workload gsm8k \
  --input bench/smoke_gsm8k.jsonl \
  --evaluator-file evaluators/gsm8k.py \
  --concurrency 4 \
  --item-repetitions 1 \
  --max-tokens 256 \
  --temperature 0 \
  --seed 42 \
  --tag student_smoke_c4
```

A valid smoke run should have `Request errors: 0` and `Evaluation errors: 0`.

---

## 3. Engine launchers are parameterized

### vLLM template

```bash
./scripts/start_vllm.sh \
  --model-id <HF_MODEL_ID> \
  --served-model <API_MODEL_NAME> \
  --container-name <CONTAINER_NAME> \
  --port 31000 \
  --dtype bfloat16 \
  --max-model-len <CONTEXT_LIMIT> \
  --gpu-memory-utilization <MEMORY_FRACTION> \
  --seed 42
```

For a reasoning model that needs a vLLM parser, add for example:

```bash
--reasoning-parser deepseek_r1
```

### SGLang template

```bash
./scripts/start_sglang.sh \
  --model-id <HF_MODEL_ID> \
  --served-model <API_MODEL_NAME> \
  --container-name <CONTAINER_NAME> \
  --port 31000 \
  --dtype bfloat16 \
  --context-length <CONTEXT_LIMIT> \
  --mem-fraction-static <MEMORY_FRACTION> \
  --seed 42
```

For DeepSeek-R1-family reasoning separation in SGLang, add:

```bash
--reasoning-parser deepseek-r1
```

The framework expects an OpenAI-compatible `/v1/chat/completions` endpoint and `/v1/models` health endpoint.

---

## 4. Full sweep template

```bash
./scripts/run_full_sweep.sh \
  --engine <ENGINE> \
  --server-container <RUNNING_SERVER_CONTAINER> \
  --model-id <MODEL_ID> \
  --served-model <API_MODEL_NAME> \
  --workload <WORKLOAD_NAME> \
  --input <DATASET_JSONL_PATH> \
  --evaluator-file <EVALUATOR_PY_PATH> \
  --concurrencies 1,4,8,16 \
  --run-repetitions 3 \
  --item-repetitions 1 \
  --max-tokens <WORKLOAD_OUTPUT_CAP> \
  --temperature <TEMPERATURE> \
  --seed 42 \
  --randomize-order \
  --cooldown-seconds 15 \
  --tag-prefix <ENGINE_MODEL_WORKLOAD>
```

Optional request controls:

```bash
--top-p <FLOAT>
--top-k <INTEGER>
--extra-request-json '<JSON_OBJECT>'
```

Example Qwen3 non-thinking request controls:

```bash
--temperature 0.7 \
--top-p 0.8 \
--top-k 20 \
--extra-request-json '{"chat_template_kwargs":{"enable_thinking":false}}'
```

Example DeepSeek-R1 sampling controls:

```bash
--temperature 0.6 \
--top-p 0.95
```

Use `--dry-run` first to print the planned run order without starting a benchmark.

---

## 5. Critical max-token rule

`--max-model-len` / `--context-length` is the **server's total context limit**.

`--max-tokens` is the **maximum new output tokens requested per benchmark item**.

The request must fit:

```text
prompt/input tokens + requested max output tokens <= server context limit
```

Do not set `--max-tokens` equal to the whole context length unless the prompt is empty. Choose a workload-appropriate output cap, pilot it, and check `Length-truncated: 0` before the final full sweep.

---

## 6. What the generic runner now supports

- vLLM and SGLang through the same OpenAI-compatible request path
- arbitrary model IDs / served model names
- arbitrary JSONL workloads
- explicit evaluator file per workload
- concurrency control with `asyncio`
- `temperature`, `top_p`, `top_k`, `seed`
- model/engine-specific non-core request options through `--extra-request-json`
- normal content **and reasoning-model streaming fields** (`reasoning` / legacy `reasoning_content`)
- `finish_reason` and `length` truncation tracking
- evaluator/scoring time excluded from inference latency/throughput timing
- per-request CSV + GPU CSV + metadata + summary JSON
- SHA-256 hashes of the dataset, evaluator, and benchmark runner

---

## 7. Output files

For every individual run:

- `results/<tag>.csv` — per-request output, correctness, timing, token counts, finish reason
- `results/<tag>_gpu.csv` — ~200 ms GPU utilization/memory/power/temperature samples
- `results/<tag>.meta.txt` — exact environment, hashes, model/engine/request settings
- `results/<tag>.summary.json` — aggregate run metrics

After a full sweep:

- `results/<tag-prefix>__sweep_summary.csv` — one row per independent run

Inspect a run without pandas:

```bash
python3 scripts/summarize_results.py results/<tag>.csv
python3 scripts/summarize_gpu.py results/<tag>_gpu.csv
cat results/<tag>.meta.txt
```

---

## 8. Evaluator rule

Students write the evaluator for their assigned workload. The evaluator decides:
- how the benchmark item becomes a model prompt/messages
- what the gold/reference answer is
- how the returned answer is extracted and scored

It must **not** change the generic networking/timing code.

For code-generation benchmarks such as HumanEval/MBPP, do not execute untrusted model-generated code directly inside `run_bench.py`. Save the generated response during the performance run and use a separate restricted test/evaluation stage.

---

## 9. Stop the server

```bash
./scripts/stop_server.sh <SERVER_CONTAINER_NAME>
```

Verify with:

```bash
nvidia-smi
```

---

## 10. Research terminology

- **run repetition** = a separate whole experiment at one concurrency, producing its own files
- **item repetition** = repeating benchmark items inside one run; this is not independent experimental replication
- **request errors** = HTTP/network/service failures
- **evaluation errors** = scoring/checker failures after inference completed
- **length-truncated** = server stopped generation because the configured output cap was reached
