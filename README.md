# AdvOS Project — Group Mars (g1)

Containerized open-weight LLM inference on the shared NVIDIA A40 cluster.
Fall 2026, CS7/63201 Advanced Operating Systems.

## Research question

RQ3: how does KV-cache management affect time to first token and response
quality in multi-turn workloads with long system prompts? Our completed study
varies automatic prefix caching within vLLM across five models and four complete
benchmark source splits. Earlier turns use fixed reference answers.

**Team:** Andrew Trautzsch (Infrastructure & Container), Hao Zhou
(Inference & Benchmarking), Joao Vitor Macambira Donaton (Evaluation & Analysis).

## Start here

- [Full experiment and reproduction commands](rq3/README.md)
- [Compact five-model results and metric definitions](rq3/results/README.md)
- [Sampled workload generator](benchmark-data/README.md)
- [Evaluator interfaces and scoring rules](evaluators/README.md)
- [Framework usage](FRAMEWORK_README.md)
- [Integration validation and provenance](docs/RQ3_INTEGRATION.md)

The full experiment retains all 541 IFEval questions; the sampled generator's
reference-bank pool contains 540. They are distinct workload entry points.

## Repository layout

| Directory | Role |
| --- | --- |
| `benchmark-data/` | Frozen datasets, system prompts, sampled workloads and IFEval checkers |
| `evaluators/` | GSM8K, BBH, HumanEval and IFEval scoring |
| `scripts/` | Serving/client wrappers, streaming measurement, functional grading and GPU lock |
| `rq3/` | Full preparation, frozen controller, monitoring, analysis and compact results |
| `tests/` | Offline scoring, streaming, token accounting and bounded-retry checks |
| `docker/`, `quadlet/` | Benchmark image and serving configurations |
| `docs/` | Setup/framework documentation; older milestone notes describe historical provisioning |

## CPU-only checks

Build or use the benchmark image, without passing a GPU device:

```bash
podman build -f docker/Dockerfile.benchmark -t localhost/aos-benchmark:2.0 .
podman run --rm --pull=never --network=none --userns=keep-id \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/workspace:ro" --workdir /workspace \
  --entrypoint python3 localhost/aos-benchmark:2.0 \
  -B -m unittest discover -s tests -v
```

HumanEval execution tests require a container-test opt-in; ordinary scoring
and streaming tests do not execute generated model programs. See the evaluator
README for the grading sandbox.

Rebuild the campaign summary without containers or a GPU:

```bash
python3 -B rq3/summarize_results.py --output /tmp/aos-rq3-summary
```

## Operating constraints

Use rootless containers, published CDI devices, allocated GPU/port reservations
and the cluster's current storage rules. Do not change driver state. The project
lock coordinates cooperating controllers; witnesses detect other GPU users.
Weights, caches and new experiment outputs belong outside Git. Prepare model
access and local images separately before starting a full run.

There is one independent run per configuration; human ratings are pending.
Automatic scores do not establish quality equivalence or cross-date stability.
The primary controlled comparison is OFF versus ON within each model.
