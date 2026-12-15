#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
python3 - "$ROOT" <<'PY'
import ast
from pathlib import Path
import sys
root = Path(sys.argv[1])
paths = [path for name in ("scripts", "evaluators", "rq3", "tests")
         for path in (root / name).glob("*.py")]
for path in paths:
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
print(f"Python syntax checked: {len(paths)} files.")
PY
for script in "$ROOT"/scripts/*.sh; do
  bash -n "$script"
done
echo "Static validation passed."
