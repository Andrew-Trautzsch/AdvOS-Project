# Benchmark data

We randomly sample question sets without replacement within each set. Each set becomes a fixed-history multi-turn replay, WITH
a system prompt, followed by questions and preceding reference answers. Each JSONL line
is one request. the current answer is kept outside the messages for grading.

Here are some examples of how to generate the json files to be run by the evaluator.

(basically, num-sets controls how many "sessions" of conversation, and min/max-subset-size control the range for how many turns the conversation will have. The
system prompt size is also editable. Currently system prompts are predefined in `benchmark-data/system-prompts.json`)

## GSM8K

```bash
python3 benchmark-data/create-jsons.py \
  --benchmark gsm8k \
  --num-sets 25 \
  --min-subset-size 5 \
  --max-subset-size 10 \
  --system-prompt-size small \
  --seed 42
```

## BBH

```bash
python3 benchmark-data/create-jsons.py \
  --benchmark bbh \
  --num-sets 25 \
  --min-subset-size 5 \
  --max-subset-size 10 \
  --system-prompt-size small \
  --seed 42
```

## HumanEval

```bash
python3 benchmark-data/create-jsons.py \
  --benchmark humaneval \
  --num-sets 25 \
  --min-subset-size 5 \
  --max-subset-size 10 \
  --system-prompt-size small \
  --seed 42
```

Earlier turns use canonical code completions. Current solutions and tests remain
outside messages. The experiment wrapper automatically grades functional
correctness after timed inference; see `docs/TEMP-HOW-TO-RUN.md`.

## IFEval

```bash
python3 benchmark-data/create-jsons.py \
  --benchmark ifeval \
  --num-sets 25 \
  --min-subset-size 5 \
  --max-subset-size 10 \
  --system-prompt-size small \
  --seed 42
```

Earlier turns use Google's saved responses, not gold answers. Sampling uses the
540 prompts with exact response-bank matches; key 2785 is explicitly skipped.
New responses are scored with the official instruction checkers.

Outputs are saved to `benchmark-data/generated-benchmarks/<benchmark>-sessions.jsonl`.
System prompt sizes are `small`, `medium`, `large`, and `verylarge`.
Use the same seed to keep sampled questions identical across prompt sizes.
