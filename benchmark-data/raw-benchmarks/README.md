# Raw benchmark datasets

Run from the project root with Python 3 (no packages required):

```sh
python3 raw-benchmarks/download.py
```

The initial download was blocked by DNS/network restrictions in the assistant's
execution environment. The dataset files are not included until this command
succeeds.

| Output | Evaluation set | Records | Prompt field |
| --- | --- | ---: | --- |
| `gsm8k.json` | GSM8K test split | 1,319 | `question` |
| `bbh.json` | BBH, all 27 task files | 6,511 | `input` |
| `ifeval.json` | IFEval released input set | 541 | `prompt` |
| `humaneval.json` | HumanEval released problem set | 164 | `prompt` |

Each file is a JSON array of records. Original fields, including reference
answers and evaluation metadata, are preserved. BBH's per-task files are
combined into one array with an added `task` field identifying the source task.
Source JSONL is converted to JSON; HumanEval is also decompressed.

Only the prompt field should be sent as model input. Other fields can include
answers, solutions, tests, or instruction checking metadata. HumanEval prompts
are Python completion prefixes. No system prompts, chat templates, few-shot
examples, or other text are added.

The downloader checks record counts and nonempty prompt fields before writing
each dataset. After all downloads succeed, `manifest.json` records source URLs,
counts, prompt fields, and SHA-256 checksums of the saved JSON files. URLs track
upstream branches; preserve the downloaded files and manifest for reproducible
experiments.

Official sources and their licensing information:

- GSM8K: https://github.com/openai/grade-school-math
- BBH: https://github.com/suzgunmirac/BIG-Bench-Hard
- IFEval: https://github.com/google-research/google-research/tree/master/instruction_following_eval
- HumanEval: https://github.com/openai/human-eval
