#!/usr/bin/env python3
"""Freeze the complete RQ3 matrix without loading weights or sending requests."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
MODEL_FILE = Path(__file__).with_name("models.json")
COUNTS = {"gsm8k": 1319, "bbh": 6511, "humaneval": 164, "ifeval": 541}
BUDGETS = {"gsm8k": 512, "bbh": 512, "humaneval": 1024, "ifeval": 2048}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n")


def build_inputs(repo, root):
    """Retain every source index exactly once per input variant, including remainders."""
    sys.path.insert(0, str(repo))
    from evaluators import bbh, gsm8k, humaneval, ifeval
    spec = importlib.util.spec_from_file_location("rq3_generator", repo / "benchmark-data/create-jsons.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    systems = {r["system-prompt-size"]: r for r in generator.read_json(repo / "benchmark-data/system-prompts.json")}
    inputs, samples, coverage, missing_reference, hashes = {}, {}, {}, [], {}
    for name, expected_count in COUNTS.items():
        source = repo / "benchmark-data/raw-benchmarks" / (name + ".json")
        raw = json.loads(source.read_text())
        if len(raw) != expected_count:
            raise ValueError(f"The frozen {name} split must contain {expected_count} records")
        hashes[name] = sha(source)
        evaluator = {"gsm8k": gsm8k, "bbh": bbh, "humaneval": humaneval, "ifeval": ifeval}[name]
        singletons = []
        if name == "ifeval":
            bank = ifeval.load_reference_responses()
            pool = []
            for index, record in enumerate(raw):
                evaluation = {"type": "instruction-following", **{k: record[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")}}
                ifeval.get_evaluation({"evaluation": evaluation})
                item = {"question-id": f"ifeval-{record['key']}", "source-index": index,
                        "prompt-text": record["prompt"], "evaluation": evaluation}
                if record["prompt"] in bank:
                    item["reference-response"] = bank[record["prompt"]]
                    pool.append(item)
                else:
                    singletons.append(item)
                    missing_reference.append({"source_index": index, "key": record["key"],
                                              "policy": "Independent one-turn session without invented reference history"})
        else:
            pool = getattr(generator, "parse_" + name)(source)
        assert sorted(x["source-index"] for x in pool + singletons) == list(range(len(raw)))
        random.Random(42).shuffle(pool)
        groups = [pool[i:i + 5] for i in range(0, len(pool), 5)]
        sessions, isolated = [], []
        for index, group in enumerate(groups + [[item] for item in singletons], 1):
            entry = {"session-id": name + "-session-" + str(index).zfill(5), "turn-count": len(group),
                     "turns": [{**row, "turn": turn} for turn, row in enumerate(group, 1)]}
            (isolated if index > len(groups) else sessions).append(entry)
        samples[name] = {"requests_per_cell": len(raw), "source_records": len(raw),
                         "eligible_records": len(raw), "excluded_records": 0,
                         "sessions": len(sessions) + len(isolated), "turns_per_full_session": 5,
                         "session_lengths": dict(Counter(v["turn-count"] for v in sessions + isolated)),
                         "source_sha256": sha(source), "max_tokens": BUDGETS[name],
                         "singleton_missing_reference_records": len(isolated)}
        for size in ("small", "verylarge"):
            data = {"benchmark": name, "system-prompt": systems[size], "sessions": sessions}
            prepared = list(evaluator.prepare_items(data))
            if isolated:
                prepared.extend(evaluator.prepare_items({**data, "sessions": isolated}, history="none"))
            assert sorted(v["source_index"] for v in prepared) == list(range(len(raw)))
            for history in ("recent", "full"):
                key = name + "_" + size + "_" + history
                path = root / "workspace/inputs" / (key + ".jsonl")
                with path.open("x") as target:
                    for original in prepared:
                        row = dict(original)
                        messages = row["messages"]
                        if history == "recent":
                            messages = [messages[0]] + messages[1:-1][-2:] + [messages[-1]]
                        row["messages"] = messages
                        row["history_window_exchanges"] = 1 if history == "recent" else 4
                        assert evaluator.build_messages(row) == messages
                        target.write(json.dumps(row, ensure_ascii=True) + "\n")
                inputs[key] = {"dataset": name, "system_prompt_size": size, "history": history,
                               "relative_input": "workspace/inputs/" + key + ".jsonl",
                               "requests": len(raw), "max_tokens": BUDGETS[name], "sha256": sha(path)}
                coverage[key] = {"raw_records": len(raw), "prepared_records": len(prepared),
                                 "all_source_indices_present_once": True, "excluded_records": 0,
                                 "input_sha256": sha(path)}
    save(root / "records/source-hashes.json", hashes)
    save(root / "records/full-coverage.json", {"raw_counts": COUNTS, "total_unique_source_records": sum(COUNTS.values()),
                                             "scored_requests": sum(COUNTS.values()) * 16,
                                             "input_files": coverage, "ifeval_missing_reference": missing_reference})
    return inputs, samples


def main():
    models = json.loads(MODEL_FILE.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(models))
    parser.add_argument("--output", type=Path, required=True, help="New experiment directory outside the Git checkout")
    parser.add_argument("--hf-cache", type=Path, required=True, help="Hugging Face cache root containing hub/")
    parser.add_argument("--vllm-cache", type=Path, required=True)
    parser.add_argument("--vllm-image", default="docker.io/vllm/vllm-openai:v0.29.0", help="Already installed local image")
    parser.add_argument("--benchmark-image", default="localhost/aos-benchmark:2.0")
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.is_relative_to(REPO):
        parser.error("Keep generated experiments outside the Git checkout")
    if not 1024 <= args.port <= 65535 or args.gpu < 0:
        parser.error("Invalid port or GPU index")
    model = dict(models[args.model])
    expected_files = model.pop("expected_files_sha256")
    root.mkdir(parents=True, exist_ok=False)
    for name in ("workspace/inputs", "workspace/results", "workspace/tests", "scripts", "analysis_tools",
                 "analysis", "records", "cells", "metrics", "traces", "witness", "server"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for name in ("scripts", "evaluators"):
        shutil.copytree(REPO / name, root / "workspace" / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(REPO / "benchmark-data", root / "workspace/benchmark-data",
                    ignore=shutil.ignore_patterns("generated-benchmarks", "__pycache__", "*.pyc"))
    for name in ("test_scoring.py", "test_formal_client.py", "test_ascii_records.py", "test_recovery.py", "test_native_terminal_tokens.py"):
        shutil.copy2(REPO / "tests" / name, root / "workspace/tests" / name)
    for name in ("run_full.py", "formal_witness.py", "check_context.py", "verify_model.py", "health_probe.py", "recover_full.py", "launch.py"):
        shutil.copy2(REPO / "rq3" / name, root / "scripts" / name)
    for name in ("analyze_full.py", "collect_rq3_details.py", "analyze.py"):
        shutil.copy2(REPO / "rq3" / name, root / "analysis_tools" / name)
    inputs, samples = build_inputs(REPO, root)
    cells = [{"cell_id": key + "_c" + str(c), "input_key": key, "concurrency": c, "requests": v["requests"]}
             for key, v in inputs.items() for c in (1, 4)]
    schedule = list(cells)
    random.Random(42).shuffle(schedule)
    hf = args.hf_cache.resolve()
    relative_model = Path("hub") / ("models--" + model["model_id"].replace("/", "--")) / "snapshots" / model["model_revision"]
    protocol = json.loads((REPO / "rq3/results/qwen3_8b/protocol.json").read_text())
    config = {k: protocol[k] for k in ("dtype", "gpu_memory_utilization", "host_memory_limit", "host_cpu_limit",
                                      "temperature", "top_p", "top_k", "min_p", "enable_thinking", "replicate_seeds",
                                      "system_prompts", "slo", "cache_order", "cache_isolation")}
    config.update(model, schema_version=1, plan_id=root.name, root=str(root), workspace=str(root / "workspace"),
                  host=socket.getfqdn(), created_utc=datetime.now(timezone.utc).isoformat(),
                  source_commit=subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
                  hf_cache_path=str(hf), host_model_path=str(hf / relative_model),
                  container_model_path=str(Path("/root/.cache/huggingface") / relative_model),
                  vllm_cache_path=str(args.vllm_cache.resolve()), vllm_image=args.vllm_image,
                  benchmark_image=args.benchmark_image, gpu=args.gpu, port=args.port, samples=samples, inputs=inputs,
                  cells=cells, schedule_cells=schedule, measurement_cells=64, formal_requests=136560,
                  planned_unscored_warmup_requests=320, warmup_requests_per_cell=5, repetitions=1,
                  max_model_len=8192, offline_context_check_passed=False, max_attempts_per_cell=2,
                  max_controller_generations=4)
    save(root / "config.json", config)
    save(root / "status.json", {"status": "preparing", "completed_cells": 0,
                               "completed_scored_requests": 0, "planned_scored_requests": 136560})
    save(root / "records/model-sha256.json", {"model_id": model["model_id"], "revision": model["model_revision"], "files": expected_files})
    sources = [p for folder in ("scripts", "analysis_tools", "workspace") for p in (root / folder).rglob("*")
               if p.is_file() and p.suffix in (".py", ".sh")]
    save(root / "records/execution-source-sha256.json", {str(p.relative_to(root)): sha(p) for p in sorted(sources)})
    print(json.dumps({"root": str(root), "model": model["model_id"], "measurement_cells": 64,
                      "scored_requests": 136560, "inference_started": False}, indent=2))


if __name__ == "__main__":
    main()
