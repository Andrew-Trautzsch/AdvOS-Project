"""Opt-in functional grading checks in disposable nonroot CPU containers."""
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import grade_humaneval as grader


@unittest.skipUnless(os.environ.get("AOS_EVALUATOR_CONTAINER_TESTS") == "1", "Container tests require explicit opt-in")
class HumanEvalExecution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = os.environ.get("AOS_GRADING_RUNTIME", "podman")
        cls.image = os.environ.get("BENCH_IMAGE", "localhost/aos-benchmark:2.0")
        grader.preflight(cls.runtime, cls.image, 3.0)

    def test_all_164_canonical_completions(self):
        rows = json.loads((ROOT / "benchmark-data/raw-benchmarks/humaneval.json").read_text())
        self.assertEqual(len(rows), 164)
        for row in rows:
            with self.subTest(task_id=row["task_id"]):
                result = grader.run_case(row, row["canonical_solution"], self.runtime, self.image, 3.0)
                self.assertEqual(result["status"], "passed", result)

    def test_known_failures_and_equivalent_code(self):
        item = {"prompt": "def add_one(x):\n", "entry_point": "add_one",
                "test": "def check(candidate):\n    assert candidate(1) == 2\n    assert candidate(-1) == 0\n"}
        cases = [
            ("    return x + 1\n", "passed"),
            ("    return 1 + x\n", "passed"),
            ("    print('output is ignored')\n    return x + 1\n", "passed"),
            ("    return 0\n", "failed"),
            ("    return x - 1\n", "failed"),
            ("    raise ValueError('failure')\n", "failed"),
            ("    raise SystemExit(0)\n", "failed"),
            ("    return (\n", "syntax_error"),
            ("\n", "syntax_error"),
            ("    while True:\n        pass\n", "timeout"),
        ]
        for completion, expected in cases:
            with self.subTest(expected=expected, completion=completion):
                result = grader.run_case(item, completion, self.runtime, self.image, 0.5)
                self.assertEqual(result["status"], expected, result)


if __name__ == "__main__":
    unittest.main()
