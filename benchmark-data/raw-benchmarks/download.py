"""Download evaluation datasets as JSON arrays using only Python's standard library."""

import gzip
import hashlib
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


OUT = Path(__file__).resolve().parent
BBH_TASKS = """
boolean_expressions causal_judgement date_understanding disambiguation_qa
dyck_languages formal_fallacies geometric_shapes hyperbaton
logical_deduction_five_objects logical_deduction_seven_objects
logical_deduction_three_objects movie_recommendation multistep_arithmetic_two
navigate object_counting penguins_in_a_table reasoning_about_colored_objects
ruin_names salient_translation_error_detection snarks sports_understanding
temporal_sequences tracking_shuffled_objects_five_objects
tracking_shuffled_objects_seven_objects tracking_shuffled_objects_three_objects
web_of_lies word_sorting
""".split()


def fetch(url):
    request = Request(url, headers={"User-Agent": "aos-benchmark-downloader"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def jsonl(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def write_json(name, value):
    target = OUT / name
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def download(name):
    if name == "gsm8k":
        urls = ["https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"]
        rows = jsonl(fetch(urls[0]))
        field, expected = "question", 1319
    elif name == "bbh":
        urls, rows = [], []
        for task in BBH_TASKS:
            url = f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/{task}.json"
            urls.append(url)
            examples = json.loads(fetch(url))["examples"]
            rows.extend({"task": task, **example} for example in examples)
        field, expected = "input", 6511
        assert len({row["task"] for row in rows}) == 27
    elif name == "ifeval":
        urls = ["https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/data/input_data.jsonl"]
        rows = jsonl(fetch(urls[0]))
        field, expected = "prompt", 541
    elif name == "humaneval":
        urls = ["https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"]
        rows = jsonl(gzip.decompress(fetch(urls[0])))
        field, expected = "prompt", 164
    else:
        raise ValueError(name)

    if len(rows) != expected:
        raise ValueError(f"{name}: expected {expected} records, received {len(rows)}")
    if not all(isinstance(row.get(field), str) and row[field].strip() for row in rows):
        raise ValueError(f"{name}: missing or empty {field} field")
    checksum = write_json(f"{name}.json", rows)
    print(f"Saved {name}.json: {len(rows):,} records", flush=True)
    return {"records": len(rows), "prompt_field": field, "sources": urls, "sha256": checksum}


def main():
    manifest, failures = {}, []
    for name in ("gsm8k", "bbh", "ifeval", "humaneval"):
        try:
            manifest[f"{name}.json"] = download(name)
        except (URLError, OSError, ValueError, KeyError, AssertionError) as error:
            failures.append(name)
            print(f"FAILED {name}: {error}", flush=True)
    if failures:
        raise SystemExit("Download incomplete; rerun when network access is available. Failed: " + ", ".join(failures))
    write_json("manifest.json", manifest)


if __name__ == "__main__":
    main()
