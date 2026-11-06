# Copy/paste commands — final student framework

## A. Build benchmark client once

```bash
cd ~/Mars/AdvOS-Project
chmod u+x scripts/*.sh scripts/*.py
./scripts/validate_package.sh
podman build --network=host -f docker/Dockerfile.benchmark -t aos-benchmark:2.0 .
```

## B. Validated vLLM + Qwen2.5 smoke server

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

## C. GSM8K smoke run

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

## D. vLLM generic model server

```bash
./scripts/start_vllm.sh \
  --model-id <MODEL_ID> \
  --served-model <SERVED_MODEL> \
  --container-name <CONTAINER_NAME> \
  --max-model-len <CONTEXT_LIMIT> \
  --gpu-memory-utilization <MEMORY_FRACTION> \
  --seed 42
```

Reasoning parser example:

```bash
--reasoning-parser deepseek_r1
```

## E. SGLang generic model server

```bash
./scripts/start_sglang.sh \
  --model-id <MODEL_ID> \
  --served-model <SERVED_MODEL> \
  --container-name <CONTAINER_NAME> \
  --context-length <CONTEXT_LIMIT> \
  --mem-fraction-static <MEMORY_FRACTION> \
  --seed 42
```

SGLang DeepSeek parser example:

```bash
--reasoning-parser deepseek-r1
```

## F. Generic full sweep

```bash
./scripts/run_full_sweep.sh \
  --engine <ENGINE> \
  --server-container <SERVER_CONTAINER> \
  --model-id <MODEL_ID> \
  --served-model <SERVED_MODEL> \
  --workload <WORKLOAD> \
  --input <DATASET_JSONL> \
  --evaluator-file <EVALUATOR_PY> \
  --concurrencies 1,4,8,16 \
  --run-repetitions 3 \
  --item-repetitions 1 \
  --max-tokens <MAX_TOKENS> \
  --temperature <TEMPERATURE> \
  --seed 42 \
  --randomize-order \
  --cooldown-seconds 15 \
  --tag-prefix <ENGINE_MODEL_WORKLOAD>
```

Optional:

```bash
--top-p <TOP_P> \
--top-k <TOP_K> \
--extra-request-json '<JSON_OBJECT>'
```

### Qwen3 non-thinking request profile

```bash
--temperature 0.7 \
--top-p 0.8 \
--top-k 20 \
--extra-request-json '{"chat_template_kwargs":{"enable_thinking":false}}'
```

### DeepSeek-R1 request profile

```bash
--temperature 0.6 \
--top-p 0.95
```

## G. Dry-run before a long sweep

Add:

```bash
--dry-run
```

## H. Inspect one result

```bash
python3 scripts/summarize_results.py results/<TAG>.csv
python3 scripts/summarize_gpu.py results/<TAG>_gpu.csv
cat results/<TAG>.meta.txt
```

## I. Stop server

```bash
./scripts/stop_server.sh <SERVER_CONTAINER_NAME>
nvidia-smi
```
