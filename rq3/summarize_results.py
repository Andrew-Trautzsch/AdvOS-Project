#!/usr/bin/env python3
"""Rebuild compact campaign tables (and an optional plot) from committed metrics."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    count = sum(int(x["requests"]) for x in rows)
    seconds = sum(float(x["duration_s"]) for x in rows)
    return {"accuracy": sum(int(x["correct"]) for x in rows) / count,
            "ttft_ms": sum(float(x["mean_ttft_ms"]) * int(x["requests"]) for x in rows) / count,
            "reuse": sum(int(x["cached_prompt_tokens"]) for x in rows) / sum(int(x["prompt_tokens"]) for x in rows),
            "quality_goodput": sum(float(x["quality_goodput_req_s"]) * float(x["duration_s"]) for x in rows) / seconds,
            "throughput": count / seconds}


def rebuild(results, output, plot=False):
    output.mkdir(parents=True, exist_ok=True)
    index = json.loads((results / "index.json").read_text())
    summary, quality, heats = [], [], []
    for model in index:
        rows = read_csv(results / model["key"] / "run_metrics.csv")
        pairs = read_csv(results / model["key"] / "paired_comparisons.csv")
        assert len(rows) == 64 and len(pairs) == 32
        assert sum(int(x["requests"]) for x in rows) == 136560
        assert all(x["measurement_valid"] == "True" for x in rows)
        arms = {a: aggregate([x for x in rows if x["cache"] == a]) for a in ("off", "on")}
        prompts = {p: {a: aggregate([x for x in rows if x["cache"] == a and x["system_prompt_size"] == p])
                       for a in ("off", "on")} for p in ("small", "verylarge")}
        gain = lambda before, after: 100 * (after / before - 1)
        reduction = lambda before, after: 100 * (1 - after / before)
        summary.append({"model": model["model"], "scored_requests": 136560,
                        "controller_hours": round(model["controller_elapsed_s"] / 3600, 2),
                        "short_ttft_reduction_percent": round(reduction(prompts["small"]["off"]["ttft_ms"], prompts["small"]["on"]["ttft_ms"]), 2),
                        "long_ttft_reduction_percent": round(reduction(prompts["verylarge"]["off"]["ttft_ms"], prompts["verylarge"]["on"]["ttft_ms"]), 2),
                        "long_reused_tokens_percent": round(100 * prompts["verylarge"]["on"]["reuse"], 2),
                        "faster_pairs": sum(float(x["mean_ttft_reduction_percent"]) > 0 for x in pairs),
                        "throughput_gain_percent": round(gain(arms["off"]["throughput"], arms["on"]["throughput"]), 2),
                        "quality_goodput_gain_percent": round(gain(arms["off"]["quality_goodput"], arms["on"]["quality_goodput"]), 2)})
        for ds in ("gsm8k", "bbh", "humaneval", "ifeval"):
            scores = {a: aggregate([x for x in rows if x["cache"] == a and x["dataset"] == ds]) for a in ("off", "on")}
            quality.append({"model": model["model"], "dataset": ds,
                            "accuracy_off_percent": round(100 * scores["off"]["accuracy"], 3),
                            "accuracy_on_percent": round(100 * scores["on"]["accuracy"], 3),
                            "change_percentage_points": round(100 * (scores["on"]["accuracy"] - scores["off"]["accuracy"]), 3)})
        heat = []
        for p in ("small", "verylarge"):
            for h in ("recent", "full"):
                for c in (1, 4):
                    selected = [x for x in rows if x["system_prompt_size"] == p and x["history"] == h and int(x["concurrency"]) == c]
                    pooled = {a: aggregate([x for x in selected if x["cache"] == a]) for a in ("off", "on")}
                    heat.append(reduction(pooled["off"]["ttft_ms"], pooled["on"]["ttft_ms"]))
        heats.append(heat)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "quality.csv", quality)
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import TwoSlopeNorm
        fig, ax = plt.subplots(figsize=(10, 3.35), layout="constrained")
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
        chart = ax.imshow(heats, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-25, vcenter=0, vmax=80), aspect="auto")
        ax.set_yticks(range(5), ["Qwen3-8B", "Llama-3.1-8B", "Mistral-7B", "Gemma-3-4B", "Phi-4-mini"])
        ax.set_xticks(range(8), ["Recent\nc1", "Recent\nc4", "Full\nc1", "Full\nc4"] * 2)
        ax.set_title("Short system prompt (98 words)                 Long system prompt (1,855 words)", fontsize=10, pad=12)
        ax.axvline(3.5, color="white", linewidth=3)
        for i, row in enumerate(heats):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="white" if value > 48 else "#172b3a", fontsize=9)
        fig.colorbar(chart, ax=ax, label="Mean TTFT reduction (%)", pad=.02)
        fig.savefig(output / "ttft_factor_effects.png", dpi=180)
        plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    rows = rebuild(args.results, args.output, args.plot)
    print(f"Rebuilt {len(rows)} model summaries and 20 quality rows; no inference requests sent.")
