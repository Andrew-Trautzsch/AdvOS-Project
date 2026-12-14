#!/usr/bin/env python3
"""Derive configuration and request metrics from a completed experiment; no inference."""
import argparse
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
args = parser.parse_args()
root = args.root.resolve()
for name in ("analyze_full.py", "collect_rq3_details.py"):
    subprocess.run([sys.executable, "-B", str(root / "analysis_tools" / name), str(root)], check=True)
print("Analysis complete. Read REPORT.md and analysis/; human rating templates remain unfilled.")
