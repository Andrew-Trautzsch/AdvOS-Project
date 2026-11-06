#!/usr/bin/env python3
import csv, re, statistics, sys
if len(sys.argv)!=2:
    raise SystemExit(f"Usage: {sys.argv[0]} GPU.csv")

def num(x):
    if x is None: return None
    m=re.search(r'[-+]?\d+(?:\.\d+)?',x)
    return float(m.group()) if m else None

with open(sys.argv[1],newline='',encoding='utf-8') as f:
    rows=list(csv.DictReader(f, skipinitialspace=True))
print(f"GPU samples: {len(rows)}")
for key,label in [
    ('utilization.gpu [%]','GPU util %'),
    ('utilization.memory [%]','GPU memory util %'),
    ('memory.used [MiB]','VRAM used MiB'),
    ('power.draw [W]','Power W'),
    ('temperature.gpu','Temperature C')]:
    if rows and key in rows[0]:
        vals=[num(r.get(key)) for r in rows]; vals=[v for v in vals if v is not None]
        if vals:
            print(f"{label}: mean={statistics.fmean(vals):.2f} | max={max(vals):.2f}")
