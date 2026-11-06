#!/usr/bin/env python3
import csv
import math
import sys
from collections import Counter


def q(vals, p):
    vals = sorted(vals)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


if len(sys.argv) != 2:
    raise SystemExit(f"Usage: {sys.argv[0]} RESULT.csv")
with open(sys.argv[1], newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

print(f"Rows: {len(rows)}")
request_errors = sum(bool(r.get('error', '').strip()) for r in rows)
evaluation_errors = sum(bool(r.get('evaluation_error', '').strip()) for r in rows)
scored = [r for r in rows if r.get('correct', '').strip() != '']
correct = sum(r.get('correct', '').strip().lower() in {'true', '1', 'yes'} for r in scored)
finish = Counter(r.get('finish_reason', '').strip() or '(blank)' for r in rows)

print(f"Request errors: {request_errors}")
print(f"Evaluation errors: {evaluation_errors}")
print(f"Length-truncated: {finish.get('length', 0)}")
print(f"Finish reasons: {dict(finish)}")
if scored:
    print(f"Correct: {correct}/{len(scored)}")
    print(f"Accuracy: {correct/len(scored):.4f}")
else:
    print("Accuracy: N/A")
for col in ['latency_ms', 'ttft_ms', 'tpot_ms']:
    vals = []
    for r in rows:
        try:
            vals.append(float(r[col]))
        except (KeyError, ValueError, TypeError):
            pass
    if vals:
        print(f"{col}: p50={q(vals,.50):.2f} | p95={q(vals,.95):.2f} | p99={q(vals,.99):.2f} ms")
