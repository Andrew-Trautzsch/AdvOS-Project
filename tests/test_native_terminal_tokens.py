"""Native EOS handling must retain usage counts without fabricating token times."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.formal_client import trace_metrics


class NativeTerminalTests(unittest.TestCase):
    def test_all_five_model_stop_sets(self):
        stops = [(151645,), (128001, 128008, 128009), (2,), (1, 106), (200020, 199999)]
        for ids in stops:
            for eos in ids:
                with self.subTest(ids=ids, eos=eos):
                    groups = [{"t_mono_ns": 100_000_000, "token_ids": [123]},
                              {"t_mono_ns": 200_000_000, "token_ids": [456, eos]}]
                    metric = trace_metrics(groups, 0, 250_000_000, 3, ids)
                    self.assertTrue(metric["itl_measurement_valid"])
                    self.assertEqual(metric["observed_output_tokens"], 3)
                    self.assertEqual(metric["terminal_tokens_excluded_from_itl"], 1)
                    self.assertEqual(metric["itl_ms"], [100.0])
                    self.assertEqual(metric["tpot_ms"], 50.0)
