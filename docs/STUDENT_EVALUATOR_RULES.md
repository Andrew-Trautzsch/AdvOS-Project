# Student evaluator rules

The package intentionally includes only `evaluators/gsm8k.py` as a complete example.

For your assigned benchmark:
1. Read the official benchmark evaluation method.
2. Normalize the assigned benchmark data to JSONL under `bench/`.
3. Implement the evaluator contract in a new file under `evaluators/`.
4. Manually test the prompt/extractor/checker on at least 10 known examples before a full sweep.
5. Run a small smoke/pilot and confirm `Request errors: 0`, `Evaluation errors: 0`, and no unexpected truncation.
6. Pass your evaluator using `--evaluator-file evaluators/<your_file>.py`.
7. Do not modify the generic `run_bench.py` merely to support your benchmark.
8. Freeze the evaluator and dataset before headline measurements; the metadata hashes them automatically.

For code-generation workloads, do not directly execute generated code inside the normal benchmark evaluator. Use a separate restricted code-testing stage after generation.
