"""Offline AdaptThink-format and screening checks; all generations here are fixtures."""

import argparse
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

import experiment as ex


THINK_TRACE = "5 \\times 24 = 120. Then 120 - 20 = 100.</think>\n\\boxed{100}"


class NativeFormatTests(unittest.TestCase):
    def test_native_actual_and_literal_newlines(self):
        self.assertTrue(ex.has_thinking_prefix("<｜Assistant｜><think>\n"))
        self.assertTrue(ex.has_thinking_prefix(r"<｜Assistant｜><think>\n"))
        self.assertFalse(ex.has_thinking_prefix("<think></think>"))
        self.assertFalse(ex.has_thinking_prefix("<think>Think carefully"))

    def test_plain_question_native_template_is_preserved(self):
        captured = {}

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                captured.update(messages=messages, kwargs=kwargs)
                return "<｜User｜>" + messages[0]["content"] + r"<｜Assistant｜><think>\n"

        prompt = ex.make_prompt(Tokenizer(), "What is 3 + 4?", "adaptthink")
        self.assertEqual(captured["messages"], [{"role": "user", "content": "What is 3 + 4?"}])
        self.assertNotIn("enable_thinking", captured["kwargs"])
        self.assertTrue(prompt.endswith(r"<think>\n"))

    def test_invalid_template_is_not_silently_rewritten(self):
        tokenizer = types.SimpleNamespace(apply_chat_template=lambda *args, **kwargs: "<assistant>")
        with self.assertRaises(ValueError):
            ex.make_prompt(tokenizer, "Question", "adaptthink")

    def test_first_generated_end_token_is_no_thinking(self):
        output = dict(text="</think>\n\\boxed{100}", first_generated_token_id=151649,
                      think_close_token_id=151649, thinking_tokens=0, answer_tokens=5)
        info = ex.analyze_mode(r"<｜Assistant｜><think>\n", output)
        self.assertEqual(info["baseline_mode"], "no_thinking")
        self.assertEqual(info["thinking_tokens"], 0)

    def test_first_reasoning_token_and_unclosed_trace(self):
        output = dict(text=THINK_TRACE, first_generated_token_id=71486, think_close_token_id=151649)
        self.assertEqual(ex.analyze_mode("<think>\n", output)["baseline_mode"], "thinking")
        output["text"] = "I am still calculating 5 * 24 = 120"
        self.assertEqual(ex.analyze_mode("<think>\n", output)["baseline_mode"], "thinking_unclosed")

    def test_latex_arithmetic_is_verified_and_preserved(self):
        self.assertEqual(ex.evaluate(r"5 \times 24"), 120)
        self.assertEqual(ex.evaluate(r"24 \div 2"), 12)
        self.assertEqual(ex.evaluate(r"5 \cdot 24"), 120)
        edit, reason = ex.choose_intervention(r"<think>\n", THINK_TRACE, "100", 42)
        self.assertIsNone(reason)
        self.assertEqual(edit.expression, r"5 \times 24")
        self.assertEqual(edit.correct_value, "120")
        self.assertEqual(edit.control_prefix[:edit.rhs_start], edit.edited_prefix[:edit.rhs_start])

    def test_boxed_intermediate_answer_does_not_count_before_close(self):
        self.assertIsNone(ex.final_answer(r"Maybe \boxed{100}", require_thinking_end=True))
        self.assertEqual(ex.final_answer(THINK_TRACE, require_thinking_end=True), "100")


class ScreeningTests(unittest.TestCase):
    def test_survey_preserves_all_modes_and_reuses_cases_without_resampling(self):
        class Backend:
            calls = []

            def __init__(self, args):
                self.model = types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash="fixture-commit"))
                self.tokenizer = types.SimpleNamespace(chat_template="fixture-native-template")
                self.think_close_id = 151649

            def prompt(self, question):
                return "<｜User｜>" + question + r"<｜Assistant｜><think>\n"

            def generate(self, text, limit, seed):
                Backend.calls.append(text)
                if text.endswith(r"<think>\n"):
                    if "NO_THINK" in text:
                        body, first, n = "</think>\n\\boxed{100}", 151649, 0
                    elif "WRONG" in text:
                        body, first, n = THINK_TRACE.replace(r"\boxed{100}", r"\boxed{99}"), 71486, 30
                    else:
                        body, first, n = THINK_TRACE, 71486, 30
                else:
                    body, first, n = "Actually, 5 * 24 = 120. Then 120 - 20 = 100.</think>\n\\boxed{100}", 71486, 30
                return dict(text=body, generated_tokens=40, input_tokens=20, seconds=0.001,
                            hit_token_cap=False, first_generated_token_id=first,
                            think_close_token_id=151649, thinking_tokens=n, answer_tokens=9)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data.jsonl"
            for question in ("NO_THINK", "THINK", "WRONG"):
                ex.append_jsonl(data, dict(question=question, answer="#### 100"))
            args = argparse.Namespace(
                model=ex.ADAPTTHINK_MODEL, model_identity="fabricated fixture", tokenizer=None,
                revision="fixture-commit", data=data, output=root / "survey", items=2, max_scan=3,
                seeds=[7], budgets=[1024], selection_seed=42, baseline_tokens=4096,
                temperature=0.6, top_p=0.95, top_k=None, profile="adaptthink",
                screen_only=True, cases_from=None, allow_untagged_reasoning=False,
            )
            with patch.object(ex, "HFBackend", Backend), patch.object(ex.importlib.metadata, "version", return_value="fixture"), contextlib.redirect_stdout(io.StringIO()):
                ex.run(args)
                self.assertEqual(len(Backend.calls), 3)
                self.assertFalse((args.output / "results.jsonl").exists())
                summary = json.loads((args.output / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["mode_selection"]["counts"], {"thinking": 2, "no_thinking": 1})
                self.assertEqual(summary["eligible_screened"], 1)
                self.assertTrue(summary["mode_selection"]["fixed_sample_screening"])
                self.assertEqual(args.top_k, 0)
                source = args.output
                args.output, args.cases_from, args.screen_only, args.items = root / "pilot", source, False, 1
                ex.run(args)
                self.assertEqual(len(Backend.calls), 5)
                self.assertEqual(len(ex.read_jsonl(args.output / "results.jsonl")), 2)
                summary = json.loads((args.output / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["new_screening_generated_tokens"], 0)
                self.assertEqual(summary["screened"], 3)
                completion = json.loads((args.output / "completion.json").read_text(encoding="utf-8"))
                self.assertEqual(completion["screened_in_this_run"], 0)
                self.assertTrue(completion["target_reached"])
            bad = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
            bad["data_sha256"] = "wrong"
            with self.assertRaises(ValueError):
                ex.cached_cases(args, bad)

    def test_report_handles_no_eligible_cases(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ex.write_json(root / "manifest.json", {"screen_only": True})
            ex.append_jsonl(root / "screening.jsonl", {
                "baseline_mode": "no_thinking", "baseline_correct": True,
                "baseline_answer": "100", "accepted": False,
                "exclusion_reason": "model_chose_no_thinking", "thinking_tokens": 0,
                "baseline": {"generated_tokens": 10, "hit_token_cap": False},
            })
            with contextlib.redirect_stdout(io.StringIO()):
                ex.report(root, None)
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["groups"], [])
            self.assertEqual(summary["eligible_screened"], 0)
            self.assertEqual(summary["mode_selection"]["counts"], {"no_thinking": 1})


if __name__ == "__main__":
    unittest.main()
