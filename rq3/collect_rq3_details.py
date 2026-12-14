#!/usr/bin/env python3
"""Derive RQ3 metrics from completed records without issuing inference requests."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics


def truth(value):
    return str(value).lower() in ('true', '1', 'yes')


def quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    x = (len(values) - 1) * p
    low = int(x)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (x - low)


def counter(path, name):
    values = [float(line.rsplit(' ', 1)[-1]) for line in path.read_text().splitlines()
              if line.startswith(name + '{')]
    return sum(values) if values else None


def write_csv(path, values):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
args = parser.parse_args()
root = args.root
assert json.loads((root / 'status.json').read_text())['status'] == 'complete'
summary = json.loads((root / 'analysis/summary.json').read_text())
details = []
turns = []
for base in sorted(summary['runs'], key=lambda v: v['tag']):
    tag = base['tag']
    run = json.loads((root / 'cells' / tag / 'run.json').read_text())
    suffix = '.graded.csv' if base['dataset'] == 'humaneval' else '.csv'
    with (root / 'workspace/results' / (tag + suffix)).open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == base['requests']
    assert sum(truth(v['correct']) for v in rows) == base['correct']
    assert sum(truth(v['slo_met']) and truth(v['correct']) for v in rows) == round(base['quality_goodput_req_s'] * base['duration_s'])
    identity = {k: base[k] for k in ['tag', 'dataset', 'system_prompt_size', 'history', 'concurrency', 'cache']}
    record = {**identity, 'requests': len(rows), 'duration_s': base['duration_s'],
              'slo_met_requests': sum(truth(v['slo_met']) for v in rows),
              'quality_slo_met_requests': sum(truth(v['slo_met']) and truth(v['correct']) for v in rows),
              'input_tokens': sum(int(v['prompt_tokens']) for v in rows),
              'output_tokens': sum(int(v['output_tokens']) for v in rows)}
    for metric in ['ttft_ms', 'tpot_ms', 'latency_ms']:
        values = [float(v[metric]) for v in rows if v[metric]]
        record[metric + '_count'] = len(values)
        record[metric + '_mean'] = statistics.mean(values)
        for q, label in [(.5, 'p50'), (.9, 'p90'), (.99, 'p99')]:
            record[metric + '_' + label] = quantile(values, q)
    for name in ['vllm:prefix_cache_queries_total', 'vllm:prefix_cache_hits_total', 'vllm:num_preemptions_total']:
        before = counter(root / 'metrics' / (tag + '_before.prom'), name)
        after = counter(root / 'metrics' / (tag + '_after.prom'), name)
        assert before is not None and after is not None and after >= before
        record[name.split(':')[1] + '_delta'] = after - before
    queries = record['prefix_cache_queries_total_delta']
    record['engine_token_hit_rate'] = record['prefix_cache_hits_total_delta'] / queries if queries else None
    first = min(int(v['t_mono_ns']) for v in rows)
    last = max(int(v['t_end_mono_ns']) for v in rows)
    # Limit host/GPU statistics to in-flight inference, excluding warm-up and code grading.
    gpu = defaultdict(list)
    psi = defaultdict(list)
    foreign = 0
    samples = 0
    available = []
    swap_used = []
    throttle_samples = 0
    first_sample = last_sample = None
    with (root / 'witness' / (tag + '.jsonl')).open() as f:
        for line in f:
            sample = json.loads(line)
            if not first <= sample['t_mono_ns'] <= last:
                continue
            samples += 1
            first_sample = first_sample or sample
            last_sample = sample
            foreign += bool(sample['foreign_gpu_pids'])
            if not sample['gpu_csv'].startswith('unavailable:'):
                vals = next(csv.reader(sample['gpu_csv'].splitlines()))
                parsed = dict(zip(sample['gpu_csv_fields'], [v.strip() for v in vals]))
                for k in ['memory.used', 'utilization.gpu', 'power.draw', 'temperature.gpu']:
                    try:
                        gpu[k].append(float(parsed[k]))
                    except (ValueError, KeyError):
                        pass
                # Preserve the raw bitmask for interpretation; nonzero is not automatically invalid.
                try:
                    throttle_samples += int(parsed['clocks_event_reasons.active'], 0) != 0
                except (ValueError, KeyError):
                    pass
            for resource in ['cpu', 'memory', 'io']:
                m = re.search(r'^some avg10=([0-9.]+)', sample['pressure'][resource], re.M)
                if m:
                    psi[resource].append(float(m.group(1)))
            mem = {m.group(1): int(m.group(2)) for m in re.finditer(r'^(\w+):\s+(\d+)', sample['meminfo'], re.M)}
            available.append(mem['MemAvailable'] / 1024)
            swap_used.append((mem['SwapTotal'] - mem['SwapFree']) / 1024)
    assert samples > 0
    record.update(witness_samples=samples, foreign_gpu_samples=foreign,
                  active_clock_event_samples=throttle_samples,
                  inference_window_peak_gpu_memory_mib=max(gpu['memory.used']),
                  inference_window_mean_gpu_utilization_percent=statistics.mean(gpu['utilization.gpu']),
                  inference_window_mean_gpu_power_w=statistics.mean(gpu['power.draw']),
                  inference_window_min_available_host_memory_mib=min(available),
                  inference_window_max_swap_used_mib=max(swap_used))
    for resource in ['cpu', 'memory', 'io']:
        record[resource + '_psi_some_avg10_mean_percent'] = statistics.mean(psi[resource])
        record[resource + '_psi_some_avg10_p95_percent'] = quantile(psi[resource], .95)
    a = [int(v) for v in first_sample['cpu_stat'][0].split()[1:9]]
    b = [int(v) for v in last_sample['cpu_stat'][0].split()[1:9]]
    delta = [y - x for x, y in zip(a, b)]
    total = sum(delta)
    record['host_cpu_busy_percent'] = 100 * (total - delta[3] - delta[4]) / total if total else None
    record['host_cpu_iowait_percent'] = 100 * delta[4] / total if total else None
    eval_metrics = run['summary'].get('evaluation_metrics', {})
    for k in ['strict_instruction_accuracy', 'loose_prompt_accuracy', 'loose_instruction_accuracy', 'scored_instructions']:
        record['ifeval_' + k] = eval_metrics.get(k)
    details.append(record)
    by_turn = defaultdict(list)
    for row in rows:
        by_turn[int(row['turn'])].append(row)
    for turn, values in sorted(by_turn.items()):
        n = len(values)
        prompt_tokens = sum(int(v['prompt_tokens']) for v in values)
        turns.append({**identity, 'turn': turn, 'requests': n,
                      'correct': sum(truth(v['correct']) for v in values),
                      'truncated': sum(v['finish_reason'] == 'length' for v in values),
                      'mean_ttft_ms': statistics.mean(float(v['ttft_ms']) for v in values),
                      'mean_input_tokens': prompt_tokens / n,
                      'cached_prompt_tokens': sum(int(v['cached_prompt_tokens']) for v in values),
                      'prompt_tokens': prompt_tokens})
    print(json.dumps({'completed_detail': tag, 'requests': len(rows), 'witness_samples': samples}), flush=True)
assert len(details) == 64 and sum(v['requests'] for v in details) == 136560
assert sum(v['requests'] for v in turns) == 136560
write_csv(root / 'analysis/rq3_request_metrics.csv', details)
write_csv(root / 'analysis/rq3_by_turn.csv', turns)
payload = {'generated_utc': datetime.now(timezone.utc).isoformat(),
           'method': 'Read-only derivation from selected completed CSVs, before/after engine counters, and witness samples within first request admission to last response completion.',
           'quantiles': 'Linear interpolation of sorted request values; never average per-run quantiles to produce a pooled quantile.',
           'engine_hit_rate': 'Delta prefix_cache_hits_total / delta prefix_cache_queries_total; both are token counters, not request hit rates. Undefined for the disabled cache with zero queries.',
           'witness_statistics': 'Sample means and maxima within the measured in-flight request window. PSI uses Linux some avg10 values. Host statistics can include unrelated CPU activity.',
           'runs': details, 'turns': turns}
(root / 'analysis/rq3_details.json').write_text(json.dumps(payload, indent=2, ensure_ascii=True) + '\n')
print(json.dumps({'detail_rows': len(details), 'turn_rows': len(turns), 'requests': 136560}), flush=True)
