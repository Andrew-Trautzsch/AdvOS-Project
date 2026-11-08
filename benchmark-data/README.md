# Benchmarking data for experiments

`system-prompts.json` contains four system prompt sizes: small, medium, large,
and verylarge. Sizes are measured in words; actual token counts depend on the
model tokenizer. `raw-benchmarks/` contains the original GSM8K, BBH, IFEval, and
HumanEval datasets. Currently, generation supports GSM8K only.

## Generate runnable GSM8K data

From the repository root:

```bash
python3 benchmark-data/create-jsons.py \
  --num-sets 25 \
  --min-subset-size 5 \
  --max-subset-size 10 \
  --system-prompt-size small
```

These are the defaults. Sampling uses `--seed 42` by default. Each set samples
questions without replacement; questions may recur across sets. Changing the
system prompt size does not change the sampled questions for a given seed.
Use `--input`, `--system-prompts`, or `--output` to override file paths.

The output is `benchmark-data/generated-benchmarks/gsm8k-sessions.jsonl`,
replacing the old nested session JSON format. An existing output is overwritten
only after successful conversion. No separate `prepare` command is needed.
The generator imports conversion logic from `evaluators/gsm8k.py`, so keep it
inside this repository.

## Fixed-history replay format

Each line is a complete JSON object representing one inference request. Lines
are ordered by session, then turn. Five questions produce five requests with
progressively longer histories. The following example is expanded for readability;
the actual file has one object per line:

```json
{
  "item_id": "gsm8k-session-001__t02__gsm8k-42",
  "session_id": "gsm8k-session-001",
  "turn": 2,
  "question_id": "gsm8k-42",
  "source_index": 42,
  "system_prompt_size": "small",
  "system_prompt_word_count": 98,
  "sampling_seed": 42,
  "history_policy": "reference",
  "task": "gsm8k",
  "messages": [
    {"role": "system", "content": "...selected system prompt..."},
    {"role": "user", "content": "...question 1 and final-answer instructions..."},
    {"role": "assistant", "content": "...reference solution...\nFINAL: 4"},
    {"role": "user", "content": "...question 2 and final-answer instructions..."}
  ],
  "gold_answer": "12",
  "evaluation": {
    "type": "numeric-answer",
    "reference-answer": "12",
    "reference-solution": "... #### 12"
  }
}
```

Only `messages` is sent to the model. The current answer and reference solution
remain outside messages for grading. Earlier assistant messages contain fixed
reference solutions ending in `FINAL: <number>`. Actual generated responses are
saved by the runner and do not change subsequent requests. This is synthetic
multi-turn history replay, not a live agentic conversation.

Pass this file directly to `scripts/run_experiment.sh` using
`--input benchmark-data/generated-benchmarks/gsm8k-sessions.jsonl` and
`--evaluator-file evaluators/gsm8k.py`. The evaluator requires the last nonempty
response line to be `FINAL: <number>`; the generator adds that instruction to
every question. For an ordered cache pilot, use concurrency 1 and preserve file
order. Use identical input data across cache configurations.
