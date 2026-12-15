#!/usr/bin/env python3
"""Sample GSM8K, BBH, HumanEval, or IFEval sets and write runner-ready fixed-reference-history JSONL.

Each line is one request. Previous answers are fixed references; the current
answer stays outside messages for grading. No model inference is performed.
"""

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from evaluators import bbh, gsm8k, humaneval, ifeval


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_gsm8k(path):
    """Normalize a raw GSM8K JSON array or JSONL file without changing questions."""
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
    else:
        records = read_json(path)
    if not isinstance(records, list) or not records:
        raise ValueError("GSM8K input must be a nonempty JSON array or JSONL file")

    questions = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"GSM8K record {index} must be an object")
        question = record.get("question")
        answer = record.get("answer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"GSM8K record {index} has no question text")
        if not isinstance(answer, str) or "####" not in answer:
            raise ValueError(f"GSM8K record {index} has no answer with a #### final-answer marker")
        final_answer = answer.rsplit("####", 1)[1].strip()
        if not final_answer:
            raise ValueError(f"GSM8K record {index} has an empty final answer")
        questions.append({
            "question-id": f"gsm8k-{index}",
            "source-index": index,
            "prompt-text": question,
            "evaluation": {
                "type": "numeric-answer",
                "reference-answer": final_answer,
                "reference-solution": answer,
            },
        })
    return questions


def parse_bbh(path):
    """Read the flattened BBH release, retaining original source indices."""
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
    else:
        records = read_json(path)
    if not isinstance(records, list) or not records:
        raise ValueError("BBH input must be a nonempty JSON array or JSONL file")
    questions = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"BBH record {index} must be an object")
        for field in ("task", "input", "target"):
            if not isinstance(record.get(field), str) or not record[field].strip():
                raise ValueError(f"BBH record {index} needs nonempty {field}")
        task = record["task"]
        questions.append({
            "question-id": f"bbh-{task}-{index}", "source-index": index,
            "bbh-task": task, "prompt-text": record["input"],
            "evaluation": {"type": "exact-match", "reference-answer": record["target"]},
        })
    return questions


def parse_humaneval(path):
    """Preserve code indentation and keep solutions/tests outside model messages."""
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
    else:
        records = read_json(path)
    if not isinstance(records, list) or not records:
        raise ValueError("HumanEval input must be a nonempty JSON array or JSONL file")
    questions, seen = [], set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"HumanEval record {index} must be an object")
        evaluation = {"type": "python-tests", **{
            key: record.get(key) for key in
            ("task_id", "prompt", "canonical_solution", "test", "entry_point")}}
        humaneval.get_evaluation({"evaluation": evaluation})
        if record["task_id"] in seen:
            raise ValueError(f"Duplicate HumanEval task_id: {record['task_id']}")
        seen.add(record["task_id"])
        questions.append({
            "question-id": record["task_id"], "source-index": index,
            "prompt-text": record["prompt"], "evaluation": evaluation,
        })
    return questions


def parse_ifeval(path):
    """Use exact recorded responses for history; never invent reference answers."""
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        records = read_json(path)
    if not isinstance(records, list) or not records:
        raise ValueError("IFEval input must be a nonempty JSON array or JSONL file")
    bank = ifeval.load_reference_responses()
    questions, seen, skipped = [], set(), []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"IFEval record {index} must be an object")
        evaluation = {"type":"instruction-following", **{key:record.get(key)
            for key in ("key", "prompt", "instruction_id_list", "kwargs")}}
        ifeval.get_evaluation({"evaluation":evaluation})
        key = record["key"]
        if key in seen:
            raise ValueError(f"Duplicate IFEval key: {key}")
        seen.add(key)
        if record["prompt"] not in bank:
            skipped.append(key)
            continue
        questions.append({"question-id":f"ifeval-{key}", "source-index":index,
            "prompt-text":record["prompt"], "reference-response":bank[record["prompt"]],
            "evaluation":evaluation})
    if skipped:
        print(f"IFEval: skipped {len(skipped)} prompts without exact recorded responses: {skipped}", file=sys.stderr)
    if not questions:
        raise ValueError("No IFEval prompts match the fixed response bank")
    return questions


def select_system_prompt(path, size):
    entries = read_json(path)
    if not isinstance(entries, list):
        raise ValueError("System prompts file must be a JSON array")
    matches = [entry for entry in entries
               if isinstance(entry, dict) and entry.get("system-prompt-size") == size]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one system prompt with size '{size}', found {len(matches)}")
    text = matches[0].get("prompt-text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"System prompt '{size}' has no prompt-text")
    return {"system-prompt-size": size, "word-count": len(text.split()), "prompt-text": text}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", choices=("gsm8k", "bbh", "humaneval", "ifeval"), default="gsm8k",
                        help="Dataset adapter (default: gsm8k)")
    parser.add_argument("--num-sets", type=int, default=25,
                        help="Number of conversation sets (default: 25)")
    parser.add_argument("--min-subset-size", type=int, default=5,
                        help="Minimum questions per set, inclusive (default: 5)")
    parser.add_argument("--max-subset-size", type=int, default=10,
                        help="Maximum questions per set, inclusive (default: 10)")
    parser.add_argument("--system-prompt-size", choices=("small", "medium", "large", "verylarge"),
                        default="small", help="System prompt to select (default: small)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Sampling seed (default: 42)")
    parser.add_argument("--input", type=Path,
                        help="Raw JSON/JSONL path (default: raw-benchmarks/<benchmark>.json)")
    parser.add_argument("--system-prompts", type=Path, default=ROOT / "system-prompts.json",
                        help="System prompts JSON path")
    parser.add_argument("--output", type=Path,
                        help="Output JSONL path (overwritten if it exists)")
    args = parser.parse_args()
    if args.input is None:
        args.input = ROOT / f"raw-benchmarks/{args.benchmark}.json"
    if args.output is None:
        args.output = ROOT / f"generated-benchmarks/{args.benchmark}-sessions.jsonl"
    if args.num_sets < 1:
        parser.error("--num-sets must be at least 1")
    if not 1 <= args.min_subset_size <= args.max_subset_size:
        parser.error("Require 1 <= --min-subset-size <= --max-subset-size")
    if args.output.suffix.lower() != ".jsonl":
        parser.error("--output must end in .jsonl")
    return parser, args


def main():
    parser, args = arguments()
    try:
        if args.output.resolve() in (args.input.resolve(), args.system_prompts.resolve()):
            raise ValueError("Output must not overwrite either input file")
        evaluator = {"gsm8k": gsm8k, "bbh": bbh, "humaneval": humaneval, "ifeval": ifeval}[args.benchmark]
        adapter = {"gsm8k": parse_gsm8k, "bbh": parse_bbh, "humaneval": parse_humaneval, "ifeval": parse_ifeval}
        questions = adapter[args.benchmark](args.input)
        system_prompt = select_system_prompt(args.system_prompts, args.system_prompt_size)
        if args.max_subset_size > len(questions):
            raise ValueError(f"Maximum subset size {args.max_subset_size} exceeds the "
                             f"{len(questions)} available questions")

        rng = random.Random(args.seed)
        sessions = []
        for index in range(args.num_sets):
            count = rng.randint(args.min_subset_size, args.max_subset_size)
            turns = [{"turn": turn, **question}
                     for turn, question in enumerate(rng.sample(questions, count), start=1)]
            sessions.append({"session-id": f"{args.benchmark}-session-{index + 1:03d}",
                             "turn-count": count, "turns": turns})

        result = {
            "benchmark": args.benchmark,
            "sampling-seed": args.seed,
            "num-sets": args.num_sets,
            "min-subset-size": args.min_subset_size,
            "max-subset-size": args.max_subset_size,
            "system-prompt": system_prompt,
            "sessions": sessions,
        }
        # Use the evaluator's conversion so prompt instructions and reference
        # histories stay consistent with scoring. Materialize before writing:
        # invalid input must not leave a partially generated workload.
        items = list(evaluator.prepare_items(result, history="reference"))
        for item in items:
            item["task"] = args.benchmark
            item["gold_answer"] = evaluator.get_gold(item)
            item["sampling_seed"] = args.seed
            item["system_prompt_word_count"] = system_prompt["word-count"]
        lines = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                             dir=args.output.parent, delete=False) as output:
                temporary = Path(output.name)
                output.write(lines)
            temporary.replace(args.output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))

    total = sum(session["turn-count"] for session in sessions)
    print(f"Created {len(sessions)} sets with {total} replay requests total "
          f"({args.min_subset_size}–{args.max_subset_size} per set).")
    print(f"System prompt: {args.system_prompt_size}; seed: {args.seed}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
