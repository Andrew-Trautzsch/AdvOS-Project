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

The last nonempty response line must be `FINAL: <answer>`. The answer is compared
to the reference after whitespace normalization only; case, punctuation, and
word order remain significant. Missing or malformed final lines count as wrong.
This supports all target shapes in the downloaded BBH data, without reducing
answers to numbers or searching the reasoning for a matching reference.

Earlier replay answers use fixed targets, not invented explanations. BBH task
labels are retained in `bbh_task`; `item_id` maps runner results back to the
input record. Raw `input`/`target` items also work for standalone requests.
This is adapted chat/replay scoring rather than the original few-shot BBH
protocol. See `benchmark-data/README.md` for sampling and test commands.
