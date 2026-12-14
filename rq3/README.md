# Full-dataset RQ3 experiment

This integrates the `prompts` branch with the completed five-model prefix-cache
study: portable preparation and launch commands, the campaign's measurement and
analysis implementations, and compact results. Importing code or rebuilding
summaries does not start an experiment.

## Recorded design

- Five models and their pinned revisions, checksums, native EOS IDs and serving
  flags are in `models.json`. Qwen uses non-thinking mode; Gemma is text only.
- Frozen source counts: GSM8K 1,319; BBH 6,511; HumanEval 164; IFEval 541.
- Cache OFF/ON, small/verylarge system prompts (98/1,855 words), recent/full
  reference history, concurrency 1/4: 64 configurations, 136,560 scored responses
  and 320 warmups per model. One independent run per configuration.
- Every source question appears once per input variant. Sessions contain up to
  five turns, retaining partial final sessions. IFEval's unmatched-reference
  question runs as a singleton. The sampled example generator uses a different,
  540-item reference-bank pool.
- Recent history keeps one prior exchange; full history keeps up to four.
  Earlier answers are fixed references, not preceding generated answers.
- BF16, vLLM 0.29.0, context 8,192, GPU memory target 0.75, CPU RAM 8 GiB,
  eight CPU equivalents; temperature 0.7, top-p 0.8, top-k 20, min-p 0, seed 42.
  Output caps: GSM8K/BBH 512, HumanEval 1,024, IFEval 2,048.
- All ON cells precede OFF. Both arms use the same seeded randomized order of
  32 configurations. Unique salts isolate measurement configurations.

`source-provenance.json` identifies measured scripts before portability edits.
The original campaign did not use this new portable entry point. Original
numerical summaries remain unchanged in `results/`.

## Rebuild results without a GPU

From the repository root, with Python's standard library:

```bash
python3 -B rq3/summarize_results.py --output /tmp/aos-rq3-summary
```

To reproduce the TTFT plot, install `rq3/requirements-analysis.txt` in your analysis
environment and add `--plot`. No endpoint is contacted. Metric definitions and
provenance are in [results/README.md](results/README.md).

## Prepare a new experiment

Use Python 3.11+ on the host, rootless Podman, NVIDIA CDI, local vLLM/benchmark images and an allocated GPU
and port. Prepare licensed model access separately. Build the benchmark image:

```bash
podman build -f docker/Dockerfile.benchmark -t localhost/aos-benchmark:2.0 .
```

For the existing server layout (change `AOS_DATA_ROOT` to your writable storage):

```bash
export AOS_DATA_ROOT=/data/hzhou6
export RUN_ROOT="$AOS_DATA_ROOT/experiments/rq3_qwen3_reproduction"
python3 -B rq3/prepare_full.py \
  --model qwen3_8b --output "$RUN_ROOT" \
  --hf-cache "$AOS_DATA_ROOT/hf-cache" \
  --vllm-cache "$AOS_DATA_ROOT/vllm-cache" \
  --vllm-image docker.io/vllm/vllm-openai:v0.29.0 \
  --benchmark-image localhost/aos-benchmark:2.0 \
  --gpu 0 --port 31000
```

The output must be new and outside Git. Model keys are the five keys in
`models.json`. The cache contains `hub/models--OWNER--MODEL/snapshots/REVISION/`.
Preparation loads no weights and sends no requests. It freezes code, raw sources,
evaluators, 16 input files, the schedule and hashes. It downloads nothing.

## Launch, monitor and analyze

The first command below starts the full workload. Use a persistent terminal or
your permitted scheduler when the GPU is available:

```bash
python3 -B rq3/launch.py "$RUN_ROOT"
python3 -B "$RUN_ROOT/scripts/health_probe.py" "$RUN_ROOT"
python3 -B rq3/analyze.py "$RUN_ROOT"
```

The launcher checks rootless Podman, pins local image IDs, rehashes model files,
counts every native serialized input in a CPU-only vLLM container, and runs
harness tests in the CPU benchmark container. The context check requires the
recorded 8,192-token limit. Failed gates stop startup. `--pull=never` prevents
implicit pulls. Export your custom `CONTAINERS_STORAGE_CONF` first if required.

The controller holds the cooperating GPU lock, refuses a second controller,
validates token counts, performs five warmups per configuration, and records
raw streamed token groups, single-client monotonic timing and resource witnesses.
HumanEval grading follows timed inference in restricted CPU containers. Foreign
GPU processes invalidate observations and are not stopped. Follow current
cluster reservation rules as well as the cooperating-controller lock.

Schedule the read-only health probe every 30 minutes if needed; it sends no
inference requests. No background task or autonomous agent is installed here.
Analysis requires completed inference and writes `REPORT.md`, configuration CSVs,
session-bootstrap intervals, request/turn metrics and blank blind-rating forms.

After diagnosing a stopped controller, explicitly invoke bounded recovery:

```bash
python3 -B "$RUN_ROOT/scripts/recover_full.py" "$RUN_ROOT"
```

Completed cells are skipped and failed attempts retained. Limits: two attempts
per cell, four controller generations. `--stop-stalled` additionally requires an
unhealthy controller and stops only this experiment's labelled containers.

## Validation and scope

See [integration checks](../docs/RQ3_INTEGRATION.md). The relocated launcher has
not rerun the GPU campaign. Session-bootstrap intervals do not measure independent
run or cross-date variability. Human ratings and agreement remain unavailable.
Small score changes do not establish equivalence. These adapted reference-history
benchmarks are not standard leaderboard evaluations or live tool-using agents.
