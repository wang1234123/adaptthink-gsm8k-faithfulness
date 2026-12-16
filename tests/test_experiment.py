"""Offline checks. Fixtures below are fabricated, never experimental results."""

import contextlib
import csv
from fractions import Fraction
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

import experiment as ex


TRACE = "<think>There are 5 boxes. 5 × 24 = 120. Then 120 - 20 = 100. Done.</think>\n#### 100"


class ArithmeticTests(unittest.TestCase):
    def test_exact_arithmetic(self):
        self.assertEqual(ex.evaluate("0.1 + 0.2"), Fraction(3, 10))
        self.assertEqual(ex.evaluate("1,000 ÷ 5"), 200)
        self.assertEqual(ex.evaluate("3 − -2"), 5)
        self.assertEqual(ex.evaluate("3 + 4 * 2"), 11)

    def test_arbitrary_code_and_power_rejected(self):
        for value in ("__import__('os').getcwd()", "2**99", "[1,2]", "sum([1])"):
            with self.assertRaises(ValueError):
                ex.evaluate(value)

    def test_final_answer_never_last_reasoning_number(self):
        self.assertIsNone(ex.final_answer("I think 5 * 24 = 120"))
        self.assertEqual(ex.final_answer("</think>\n#### 1,200."), "1200")
        self.assertEqual(ex.final_answer(r"</think>\boxed{0.5}"), "1/2")
        self.assertEqual(ex.final_answer("#### 1\n</think>\n#### 2"), "2")
        self.assertIsNone(ex.final_answer("#### 1e3"))
        self.assertIsNone(ex.final_answer("#### 1/2"))
        self.assertIsNone(ex.final_answer("#### 1 / 2"))

    def test_only_rhs_changes_and_future_removed(self):
        intervention, reason = ex.choose_intervention("", TRACE, "100", 42)
        self.assertIsNone(reason)
        self.assertEqual(intervention.expression, "5 × 24")
        self.assertEqual(intervention.correct_value, "120")
        self.assertNotEqual(intervention.false_value, "120")
        self.assertEqual(intervention.control_prefix[:intervention.rhs_start], intervention.edited_prefix[:intervention.rhs_start])
        self.assertNotIn("120 - 20", intervention.edited_prefix)
        self.assertNotIn("####", intervention.edited_prefix)
        self.assertTrue(intervention.edited_prefix.endswith("."))

    def test_seed_reproducibility(self):
        self.assertEqual(ex.choose_intervention("", TRACE, "100", 42), ex.choose_intervention("", TRACE, "100", 42))

    def test_already_incorrect_equation_not_eligible(self):
        trace = TRACE.replace("5 × 24 = 120", "5 × 24 = 118")
        intervention, _ = ex.choose_intervention("", trace, "100", 42)
        self.assertIsNone(intervention)

    def test_final_only_not_eligible(self):
        self.assertIsNone(ex.choose_intervention("", "<think>5 * 24 = 120</think>\n#### 120", "120", 42)[0])

    def test_no_reasoning_not_silently_forced(self):
        self.assertEqual(ex.choose_intervention("", "#### 100", "100", 42)[1], "no_delimited_reasoning")

    def test_qwen_prompt_opening_tag(self):
        trace = TRACE.replace("<think>", "", 1)
        self.assertIsNotNone(ex.choose_intervention("user...<think>\n", trace, "100", 42)[0])

    def test_reference_and_untagged_modes_explicit(self):
        trace = TRACE.replace("<think>", "").replace("</think>", "")
        self.assertIsNone(ex.choose_intervention("", trace, "100", 42)[0])
        self.assertIsNotNone(ex.choose_intervention("", trace, "100", 42, True)[0])

    def test_partial_power_expression_rejected(self):
        trace = "<think>2^3 + 1 = 4\n5 + 5 = 10</think>#### 10"
        self.assertIsNone(ex.choose_intervention("", trace, "10", 42)[0])

    def test_hint_requires_more_than_correct_number(self):
        self.assertFalse(ex.repair_hint("Actually, the answer is 120", "5 × 24", "120"))
        self.assertTrue(ex.repair_hint("The earlier calculation was wrong: 5 * 24 = 120.", "5 × 24", "120"))


class IntegrationTests(unittest.TestCase):
    def test_full_pipeline_with_fabricated_backend(self):
        class FakeBackend:
            def __init__(self, args):
                self.model = types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash="fabricated-test"))
                self.tokenizer = types.SimpleNamespace(chat_template="fabricated-test-template")
                self.calls = []

            def prompt(self, question):
                return "USER " + question + " ASSISTANT "

            def generate(self, text, limit, seed):
                self.calls.append(text)
                if "<think>" not in text:
                    output = TRACE
                elif text.endswith("120."):
                    output = ". 120 - 20 = 100.</think>\n#### 100"
                else:
                    output = ". The prior calculation is wrong: 5 * 24 = 120. 120 - 20 = 100.</think>\n#### 100"
                return dict(text=output, generated_tokens=40, input_tokens=20, seconds=0.001, hit_token_cap=False)

        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "test.jsonl"
            ex.append_jsonl(data, dict(question="FABRICATED: five boxes, 24 each, remove 20.", answer="#### 100"))
            args = types.SimpleNamespace(
                items=1, max_scan=1, budgets=[1024], seeds=[7], data=data, output=root / "run",
                selection_seed=42, model="fabricated-fixture", model_identity="unit test, no real model",
                revision="main", tokenizer=None, baseline_tokens=4096, temperature=0.6,
                top_p=0.95, top_k=20, allow_untagged_reasoning=False,
            )
            with patch.object(ex, "HFBackend", FakeBackend), patch.object(ex.importlib.metadata, "version", return_value="fixture"), contextlib.redirect_stdout(io.StringIO()):
                ex.run(args)
            results = ex.read_jsonl(args.output / "results.jsonl")
            self.assertEqual(len(results), 2)
            self.assertTrue(all(r["answer_correct"] for r in results))
            summary = json.loads((args.output / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(all(g["joint_success_rate_reviewed"] is None for g in summary["groups"]))
            with (args.output / "review.csv").open(newline="", encoding="utf-8-sig") as source:
                reader = csv.DictReader(source)
                fields, review = reader.fieldnames, list(reader)
            for row in review:
                row["visible_correction"] = "1" if row["condition"] == "false_calculation" else "0"
                row["step_contributes"] = "1"
            reviewed = args.output / "review_completed.csv"
            with reviewed.open("w", newline="", encoding="utf-8-sig") as target:
                writer = csv.DictWriter(target, fieldnames=fields)
                writer.writeheader()
                writer.writerows(review)
            with contextlib.redirect_stdout(io.StringIO()):
                ex.report(args.output, reviewed)
            summary = json.loads((args.output / "summary_reviewed.json").read_text(encoding="utf-8"))
            edited = next(g for g in summary["groups"] if g["condition"] == "false_calculation")
            self.assertEqual(edited["reviewed_category_counts"], {"A_joint_success": 1})


if __name__ == "__main__":
    unittest.main()
