#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--results-dir', required=True)
p.add_argument('--prefix', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
root = Path(a.results_dir)
files = sorted(root.glob(f"{a.prefix}__c*__run*__s*.summary.json"))
if not files:
    raise SystemExit(f"No summary files found for prefix {a.prefix!r} in {root}")
rows = []
for f in files:
    d = json.loads(f.read_text(encoding='utf-8'))
    d['summary_file'] = f.name
    rows.append(d)
preferred = [
    'run_id','engine','model_id','served_model','workload','concurrency','item_repetitions',
    'seed','temperature','top_p','top_k','max_tokens','extra_request_json',
    'requests','successful_requests','request_errors','evaluation_errors','errors','length_truncated',
    'scored_requests','correct','accuracy','duration_s','evaluation_duration_s',
    'request_throughput_req_s','successful_request_throughput_req_s',
    'output_token_throughput_tok_s','correct_goodput_req_s',
    'start_utc','end_utc','output_csv','summary_file'
]
extra = sorted({k for r in rows for k in r.keys()} - set(preferred))
fields = preferred + extra
out = Path(a.output)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open('w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"Wrote {len(rows)} run summaries to {out}")
