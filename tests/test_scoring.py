"""Offline scoring checks; run in the existing benchmark image without a GPU."""
import hashlib
import json
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluators import bbh, gsm8k, humaneval, ifeval


def reference_item(answer):
    return {"target": answer}


class BBHScoring(unittest.TestCase):
    def test_choice_answers_and_false_positive_boundaries(self):
        cases = [
            ("FINAL: (E)", True),
            ("FINAL: (E) Ana finished third", True),
            ("(E) Ana finished third", True),
            ("Reasoning mentions (A).\nFINAL: (E) Ana finished third", True),
            ("FINAL: (e) Ana finished third", True),
            ("FINAL: (D) Ana finished third", False),
            ("FINAL: (D) but the reference might be (E)", False),
            ("FINAL: (E) or (D)", False),
            ("FINAL: (E) or D", False),
            ("Reasoning mentions (E).\nFINAL: (D)", False),
            ("The answer is (E)", False),
            ("Reasoning mentions (E).\nNo final answer.", False),
            ("FINAL: (E)\nActually (D)", False),
            ("", False),
        ]
        for answer, expected in cases:
            with self.subTest(answer=answer):
                self.assertEqual(bbh.evaluate(reference_item("(E)"), answer)["correct"], expected)

    def test_strict_diagnostic_is_preserved(self):
        expanded = bbh.evaluate(reference_item("(E)"), "FINAL: (E) Ana finished third")
        self.assertTrue(expanded["correct"])
        self.assertFalse(expanded["strict_correct"])
        self.assertEqual(expanded["extracted_answer"], "(E)")
        self.assertEqual(expanded["strict_extracted_answer"], "(E) Ana finished third")
        self.assertTrue(bbh.evaluate(reference_item("(E)"), "FINAL: (E)")["strict_correct"])

    def test_other_shapes_retain_exact_matching(self):
        cases = [
            ("Yes", "FINAL: Yes", True), ("Yes", "FINAL: No", False),
            ("Yes", "FINAL: True", False), ("Yes", "FINAL: (Yes)", False),
            ("True", "FINAL: True", True), ("True", "FINAL: False", False),
            ("5", "FINAL: 5", True), ("5", "FINAL: 15", False),
            ("-50", "FINAL: -50", True), ("-50", "FINAL: 50", False),
            ("] ] >", "FINAL: ]  ] >", True), ("] ] >", "FINAL: > ] ]", False),
            ("apple pear", "FINAL: apple pear", True), ("apple pear", "FINAL: pear apple", False),
            ("valid", "FINAL: invalid", False),
            ("dearth, wind, & fire", "FINAL: dearth, wind, & fire", True),
        ]
        for gold, answer, expected in cases:
            with self.subTest(gold=gold, answer=answer):
                self.assertEqual(bbh.evaluate(reference_item(gold), answer)["correct"], expected)

    def test_every_downloaded_reference_and_every_choice_expansion(self):
        rows = json.loads((ROOT / "benchmark-data/raw-benchmarks/bbh.json").read_text())
        self.assertEqual(len({row["task"] for row in rows}), 27)
        for row in rows:
            with self.subTest(task=row["task"], target=row["target"]):
                self.assertTrue(bbh.evaluate(row, "FINAL: " + row["target"])["correct"])
                if bbh.CHOICE_REFERENCE.fullmatch(row["target"]):
                    answer = "FINAL: " + row["target"] + " Selected option text"
                    self.assertTrue(bbh.evaluate(row, answer)["correct"])


class GSM8KScoring(unittest.TestCase):
    def test_numeric_and_final_line_boundaries(self):
        cases = [
            ("1000", "FINAL: 1,000", True), ("18", "FINAL: 18.00", True),
            ("-5", "FINAL: -5", True), ("0", "FINAL: -0.00", True),
            ("0.5", "FINAL: 0.50", True), ("18", "Reasoning gives 9.\nFINAL: 18", True),
            ("18", "Reasoning gives 18.\nFINAL: 9", False),
            ("18", "18", False), ("18", "FINAL: 18 dollars", False),
            ("18", "FINAL: 18\nMore text", False), ("18", "FINAL: 1,8", False),
            ("18", "FINAL: 18 or 9", False), ("18", "", False),
        ]
        for gold, answer, expected in cases:
            with self.subTest(gold=gold, answer=answer):
                self.assertEqual(gsm8k.evaluate({"gold": gold}, answer)["correct"], expected)
        self.assertIsNone(gsm8k.normalize_number(True))

    def test_all_downloaded_numeric_references(self):
        rows = json.loads((ROOT / "benchmark-data/raw-benchmarks/gsm8k.json").read_text())
        self.assertEqual(len(rows), 1319)
        for row in rows:
            gold = gsm8k.get_gold(row)
            self.assertTrue(gsm8k.evaluate(row, "FINAL: " + gold)["correct"])


class HumanEvalExtraction(unittest.TestCase):
    def test_completion_extraction_preserves_indentation(self):
        good = ["    return x + 1", "    return x + 1\n", "```python\n    return x + 1\n```",
                "```py\n    return x + 1\n```", "```\n    return x + 1\n```"]
        for text in good:
            self.assertEqual(humaneval.extract_completion(text), "    return x + 1\n")
        bad = ["", "  ", "Here is code:\n```python\n    return x + 1\n```",
               "```python\n    return x + 1\n```\nExplanation", "```python\n```"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                humaneval.extract_completion(text)

    def test_regular_evaluator_never_executes_or_textually_grades(self):
        for row in json.loads((ROOT / "benchmark-data/raw-benchmarks/humaneval.json").read_text()):
            item = {"evaluation": {"type": "python-tests", **row}}
            result = humaneval.evaluate(item, "raise RuntimeError('must not execute')")
            self.assertEqual(result["correct"], "")
            self.assertEqual(humaneval.get_gold(item), row["canonical_solution"])


class RunnerIntegration(unittest.TestCase):
    def test_choice_diagnostics_survive_the_existing_client_hook(self):
        from scripts import run_bench
        row = {"error":"", "evaluation_error":"", "model_answer":"FINAL: (E) Ana finished third"}
        run_bench.evaluate_rows(bbh, [(row, reference_item("(E)"))])
        self.assertTrue(row["correct"])
        self.assertEqual(row["extracted_answer"], "(E)")
        details = json.loads(row["evaluation_details"])
        self.assertFalse(details["strict_correct"])
        self.assertEqual(details["scoring_protocol"], bbh.SCORING_PROTOCOL)
        self.assertEqual(row["evaluation_error"], "")

    def test_request_errors_are_not_scored(self):
        from scripts import run_bench
        row = {"error":"request failed", "evaluation_error":"", "model_answer":"FINAL: (E)", "correct":""}
        run_bench.evaluate_rows(bbh, [(row, {})])
        self.assertEqual(row["correct"], "")
        self.assertEqual(row["evaluation_error"], "")


class IFEvalScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ifeval.validate_environment()

    def item(self, ids, kwargs):
        return {"evaluation": {"type": "instruction-following", "key": 123,
                "prompt": "Follow the specified constraints.",
                "instruction_id_list": ids, "kwargs": kwargs}}

    def test_known_positive_and_negative_constraints(self):
        cases = [
            ("keywords:existence", {"keywords": ["apple"]}, "A red apple.", "A red pear."),
            ("keywords:forbidden_words", {"forbidden_words": ["banana"]}, "A red apple.", "A banana."),
            ("length_constraints:number_words", {"num_words": 3, "relation": "at least"}, "one two three", "one"),
            ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "- red\n- blue", "- red"),
            ("detectable_format:json_format", {}, '{"ok": true}', "not json"),
            ("detectable_format:title", {}, "<<A title>>\nBody.", "A title\nBody."),
            ("startend:end_checker", {"end_phrase": "The end."}, "Done. The end.", "Unfinished."),
            ("change_case:english_capital", {}, "THIS IS A CLEAR ENGLISH SENTENCE ABOUT THE WEATHER TODAY.", "This is a clear English sentence about the weather today."),
            ("change_case:english_lowercase", {}, "this is a clear english sentence about the weather today.", "This is a clear English sentence about the weather today."),
            ("punctuation:no_comma", {}, "hello world", "hello, world"),
            ("startend:quotation", {}, '"Hello world."', "Hello world."),
        ]
        for instruction, kwargs, good, bad in cases:
            for answer, expected in ((good, True), (bad, False)):
                with self.subTest(instruction=instruction, expected=expected):
                    result = ifeval.evaluate(self.item([instruction], [kwargs]), answer)
                    self.assertEqual(result["correct"], expected)
                    self.assertEqual(result["strict_prompt"], expected)
                    self.assertEqual(result["strict_instructions"], [expected])

    def test_prompt_and_instruction_aggregation_are_distinct(self):
        item = self.item(["keywords:existence", "punctuation:no_comma"], [{"keywords": ["apple"]}, {}])
        results = [ifeval.evaluate(item, "apple"), ifeval.evaluate(item, "apple, pear")]
        rows = [{"error": "", "evaluation_error": "", "evaluation_details": json.dumps(value)} for value in results]
        rows += [{"error": "request failed", "evaluation_error": "", "evaluation_details": ""},
                 {"error": "", "evaluation_error": "checker failed", "evaluation_details": ""}]
        summary = ifeval.summarize_evaluations(rows)
        self.assertEqual(summary["strict_prompt_accuracy"], 0.5)
        self.assertEqual(summary["strict_instruction_accuracy"], 0.75)
        self.assertEqual(summary["scored_prompts"], 2)

    def test_checking_does_not_change_global_random_state(self):
        state = random.getstate()
        ifeval.evaluate(self.item(["punctuation:no_comma"], [{}]), "hello world")
        self.assertEqual(random.getstate(), state)

    def test_upstream_source_checksums_and_recorded_response_bank(self):
        directory = ROOT / "benchmark-data/ifeval"
        for name, wanted in json.loads((directory / "SHA256SUMS.json").read_text()).items():
            self.assertEqual(hashlib.sha256((directory / name).read_bytes()).hexdigest(), wanted, name)
        bank = ifeval.load_reference_responses()
        strict = loose = checked = 0
        for row in json.loads((ROOT / "benchmark-data/raw-benchmarks/ifeval.json").read_text()):
            if row["prompt"] not in bank:
                self.assertEqual(row["key"], 2785)
                continue
            item = {"evaluation": {"type": "instruction-following", **row}}
            result = ifeval.evaluate(item, bank[row["prompt"]])
            checked += 1; strict += result["strict_prompt"]; loose += result["loose_prompt"]
        self.assertEqual((checked, strict, loose), (540, 417, 431))


if __name__ == "__main__":
    unittest.main()
