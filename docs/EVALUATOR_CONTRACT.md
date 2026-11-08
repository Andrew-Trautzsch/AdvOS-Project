# Evaluator contract

The benchmark harness deliberately does not hard-code benchmark-specific prompting/scoring. Every run supplies an evaluator with `--evaluator-file`.

An evaluator must define:

```python
def build_prompt(item):
    return "prompt sent to the model"

# OR, for multi-message/chat prompts:
def build_messages(item):
    return [
        {"role": "user", "content": "..."}
    ]


def get_gold(item):
    return item["gold_answer"]


def evaluate(item, model_answer):
    return {
        "extracted_answer": "...",
        "correct": True,  # False, or "" if intentionally unscored
    }
```

Optional benchmark-specific request fields are allowed:

```python
def extra_request_fields(item):
    return {
        "stop": ["..."],
    }
```

## Rules

1. Follow the benchmark's official scoring/checking protocol whenever one exists.
2. Do not edit `run_bench.py` for one workload. Put workload-specific logic in the evaluator.
3. Keep evaluator and dataset under the project root so the Docker benchmark client can read them.
4. Metadata records SHA-256 hashes of both the dataset and evaluator used in each run.
5. Core experimental controls (`model`, `messages`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, streaming) cannot be overridden by `extra_request_fields` or `--extra-request-json`.
6. Scoring occurs **after the timed inference phase**, so evaluator CPU time is excluded from latency/throughput.
7. `evaluate()` receives the final normal response text (`model_answer`), not hidden/separated reasoning text. Reasoning content, when returned by the engine, is stored separately as `reasoning_answer` for analysis.
8. Do not execute arbitrary model-generated programs directly inside the normal evaluator. For HumanEval/MBPP or similar code-execution benchmarks, save the generation first and evaluate code later in a restricted test environment.
