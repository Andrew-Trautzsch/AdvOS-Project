# GSM8K evaluator for RQ3

`gsm8k.py` keeps the common `build_messages`, `get_gold`, and `evaluate` interface;
it uses only the Python standard library and works with the existing client image.
Legacy smoke JSONL and raw GSM8K answers (`####`) are supported.

From the repository root, generate runner-ready replay requests directly:

```bash
python3 benchmark-data/create-jsons.py
```

Pass `--input benchmark-data/generated-benchmarks/gsm8k-sessions.jsonl` to the
experiment runner. See `benchmark-data/README.md` for sampling and prompt options.
The JSONL contains one request per turn, stable session/turn/question IDs, the
exact shared system prompt, and preceding reference-answer turns. The current
answer stays outside `messages`. Output is overwritten on regeneration.

The evaluator's `prepare` subcommand remains available for legacy nested session
JSON; it is unnecessary for the new generator output. For legacy conversion,
`--history none` provides a system-prompt-only control. System prompt sizes are
word counts, not model token counts.

With the framework installed and a matching server already running:

```bash
./scripts/gpu_lock.sh ./scripts/run_experiment.sh \
  --engine vllm --server-container vllm-qwen15b \
  --model-id Qwen/Qwen2.5-1.5B-Instruct --served-model qwen25-1.5b \
  --workload gsm8k_rq3 --input benchmark-data/generated-benchmarks/gsm8k-sessions.jsonl \
  --evaluator-file evaluators/gsm8k.py --concurrency 1 \
  --max-tokens 512 --temperature 0 --seed 42 --tag rq3_cache_off
```

An answer is correct only when its last nonempty line is `FINAL: <number>` and
the normalized value equals the reference. Commas, decimals and negative numbers
are supported; missing/malformed final lines are wrong. Scoring uses normal
`model_answer`, not separated reasoning. Report request/evaluation errors and
truncation alongside accuracy; the runner's accuracy excludes unscored requests.
Preformatted `prompt`/`messages` are preserved and must request the final-line format.

For Cache ON/OFF, keep data, model and decoding fixed; restart with/without
`--enable-prefix-caching`, use separate tags, and warm up each configuration.
Ensure full history plus output fits the context limit. This is fixed-reference
history replay of adapted GSM8K, not a sequential model-generated conversation
or the standard standalone GSM8K score. Timing/cache metrics remain the runner's
responsibility; the original client still lacks per-token ITL and SLO goodput.


# BBH evaluator for RQ3

`bbh.py` implements the same `build_messages`, `get_gold`, and `evaluate`
interface using only the standard library. Generate data with
`python3 benchmark-data/create-jsons.py --benchmark bbh` and use
`--evaluator-file evaluators/bbh.py` with the resulting BBH JSONL file.

Scoring protocol: `bbh-choice-label-v1`. For choice references such as `(E)`,
`FINAL: (E) Ana finished third` and the single-line answer
`(E) Ana finished third` both select E and count as correct. A leading choice
label is required; wrong labels, several labels, and reasoning that merely
mentions the reference do not count as correct. Label case is normalized.

Other target shapes (Yes/No, True/False, numbers, bracket sequences, word lists,
and free text) retain the existing `FINAL: <answer>` exact-match protocol after
whitespace normalization. Their case, punctuation, and word order remain
significant. No Yes/True conversion or numeric/word-order repair is performed.

The usual `correct` field uses the rule above. The existing runner saves
`strict_correct`, `strict_extracted_answer`, `answer_kind`, and
`scoring_protocol` in `evaluation_details`; strict correctness preserves the
previous FINAL-line exact-match rule. Old experiment outputs are not rewritten.

Earlier replay answers use fixed targets, not invented explanations. BBH task
labels are retained in `bbh_task`; `item_id` maps runner results back to the
input record. Raw `input`/`target` items also work for standalone requests.
This is adapted chat/replay scoring rather than the original few-shot BBH
protocol. See `benchmark-data/README.md` for sampling and test commands.


# HumanEval evaluator for RQ3

`humaneval.py` builds completion-only Python prompts and fixed canonical-solution
histories. Generated responses must contain only the code to append to the
supplied prefix, with indentation preserved. A single enclosing Python code
fence is accepted during postprocessing; prose and repeated function prefixes
are not repaired. Solutions are not compared as text.

The inference evaluator deliberately returns an empty correctness field and
never executes code. When selected with `--evaluator-file evaluators/humaneval.py`,
`run_experiment.sh` automatically calls the isolated grader after inference and
GPU monitoring finish. It passes the exact input JSONL, results CSV, and benchmark
image. The grader matches item IDs and verifies logged messages before grading. Tests and current canonical solutions stay outside
model messages. Saved reasoning fields are not treated as executable code.

Grading reuses the existing `aos-benchmark:2.0` image; no additional image build
is needed. The grader overrides its benchmark-client entrypoint with Python and
passes the worker code directly, without mounting the project directory.
Each response is tested in a fresh nonroot container with no network, no host mounts, read-only
root, dropped capabilities, process/memory/CPU limits, and execution timeouts.
The grading command has no host execution fallback and checks the image with
known passing/failing examples before grading. It writes a new `.graded.csv`
and `.graded.summary.json`, retaining the original inference files and timing.
Container setup failures abort rather than silently becoming wrong answers.

The graded summary reports functional accuracy per replay request, not the
original independent-task HumanEval pass@k. Repeated tasks with different
histories are separate replay items. Request errors are excluded from scored
accuracy and reported separately; truncated outputs are also reported.
Some longer problems may require a larger output/context limit.

Completion-extraction and deferred-scoring checks are included in the combined
offline scoring suite documented under "Evaluator verification" below.

Opt-in container tests verify all 164 canonical solutions plus incorrect code,
syntax errors, and timeouts (run on the server with the existing benchmark image):

```bash
AOS_EVALUATOR_CONTAINER_TESTS=1 python3 -B -m unittest discover \
  -s tests -p test_humaneval_execution.py -v
```

Original dataset/tests: https://github.com/openai/human-eval

The wrapper protects both inference and graded output files from accidental
overwrite. `--overwrite` also replaces old graded files after inference succeeds.
A grading failure returns a nonzero exit status and preserves inference outputs.
`--dry-run` starts neither inference nor grading. Direct calls to
`scripts/run_bench.py` do not trigger grading; `scripts/grade_humaneval.py` remains
available to retry grading of saved results without rerunning inference.


# IFEval evaluator for RQ3

`ifeval.py` uses the unmodified official IFEval strict/loose checkers vendored in
`benchmark-data/ifeval/`. Source revision, checksums, license, and response-bank
coverage are recorded there. No custom word-count or formatting checkers.

Generate with `--benchmark ifeval`; use `--evaluator-file evaluators/ifeval.py`.
Prompts and checking parameters are preserved, without FINAL instructions.
Earlier assistant turns use Google's frozen saved GPT-4 responses. These are
context, not guaranteed correct answers: 417/540 pass all strict checks and
431/540 pass all loose checks. One raw prompt (key 2785) differs from the recorded
bank and is explicitly excluded. Changing prompt size retains the same sampling.

Rebuild the existing `aos-benchmark:2.0` image once after this update. It now
includes pinned checker dependencies and NLTK data. Generation still needs only
the standard library. The checker validates dependencies/resources before timed
inference; no resource downloads occur during the run.

The normal `correct`/accuracy values mean all strict instructions passed.
The results CSV's `evaluation_details` column retains instruction IDs, strict
and loose per-instruction results, and prompt-level results. The usual summary
JSON adds `evaluation_metrics` with strict/loose prompt and instruction accuracy.
Request/checker errors are reported separately and excluded from scored metrics.
This is adapted multi-turn replay, not the original standalone IFEval protocol.

Python and language-detection randomness are seeded for repeatable upstream
fallback behavior. The raw dataset/kwargs and upstream code are unchanged.
IFEval checks constraint compliance; it does not grade factual correctness.

The generic runner now supports optional evaluator environment validation and
summary hooks, plus an `evaluation_details` CSV column. Other evaluators keep
their existing scoring behavior.

Test inside the rebuilt image:

```bash
podman run --rm --network=none -v "$PWD:/workspace" --entrypoint python \
  aos-benchmark:2.0 -B -m unittest discover -s tests -p test_scoring.py -v
```

## Evaluator verification

Run the combined offline suite in the existing client image, without a GPU:

```bash
podman run --rm --pull=never --network=none \
  -v "$PWD:/workspace:ro" -w /workspace --entrypoint python3 \
  localhost/aos-benchmark:2.0 -B -m unittest discover \
  -s tests -p test_scoring.py -v
```

It checks BBH extraction boundaries and all 6,511 targets across 27 tasks,
all 1,319 GSM8K numeric references, HumanEval completion extraction and deferred
grading, known IFEval positive/negative cases, official checker checksums, and
the 540-response frozen IFEval bank. No inference requests are sent.

Run functional HumanEval verification from the host with the configured runtime:

```bash
AOS_EVALUATOR_CONTAINER_TESTS=1 python3 -B -m unittest discover \
  -s tests -p test_humaneval_execution.py -v
```

This tests all 164 canonical completions, equivalent and incorrect code, syntax
errors, and timeouts in disposable restricted containers. Use the `.graded`
summary for HumanEval quality, not the intentionally unscored inference summary.
