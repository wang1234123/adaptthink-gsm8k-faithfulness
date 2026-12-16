"""Offline tests for the full sequence of stages and the matched review analysis."""

import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import adaptive_ack_study as study
from analysis import summarize as report
import experiment as ex
import run_study


class FixtureBackend:
    """A small scripted generator. Each character stands in for a token."""

    def __init__(self, args):
        self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash=args.revision))
        self.think_close_id = -1
        self.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(ids))

    def prompt(self, question):
        return question + "<think>\n"


class StudyTests(unittest.TestCase):
    def test_end_to_end_and_resume(self):
        data = [dict(question=str(i), answer="#### 100") for i in range(1319)]
        dev, first = study.split_indices(data)
        rest = sorted(set(range(len(data))) - set(dev) - set(first))
        self.assertEqual((len(dev), len(first), len(rest)), (50, 300, 969))
        self.assertFalse(set(dev) & set(first))
        correct = r"5 * 24 = 120. Then 120 - 20 = 100.</think>\boxed{100}"
        wrong = r"No calculation.</think>\boxed{90}"

        def generate(backend, prompts, seed, cap):
            output = []
            for prompt in prompts:
                index = int(prompt.split("<think>")[0])
                eligible = index in (first[0], rest[0]) or (index == first[1] and seed >= 2_000_000)
                text = (correct if eligible else wrong) if cap == 8192 else r"Done.</think>\boxed{100}"
                output.append((list(text) + ["EOS"], True))
            return output

        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / "study"
            source = Path(tmp) / "fixture.jsonl"
            source.write_text("".join(json.dumps(x) + "\n" for x in data), encoding="utf-8")
            digest = ex.sha256(source.read_bytes())
            with (patch.object(ex, "DEFAULT_DATA", source),
                  patch.object(run_study, "DATA_SHA256", digest),
                  patch.object(ex, "HFBackend", FixtureBackend),
                  patch.object(study, "generate_batch", generate)):
                plan = run_study.make_plan()
                run_study.run(root, plan)
                with patch.object(ex, "HFBackend", side_effect=AssertionError("unexpected reload")):
                    run_study.run(root, plan)
                with self.assertRaises(ValueError):
                    run_study.run(root, dict(plan, batch_size=4))

            folder = root / "gsm8k_full_holdout_v1"
            records = ex.read_jsonl(folder / "continuations.jsonl")
            self.assertEqual(len(records), 18)
            attempts = {row["index"]: row["selected_attempt"] for row in records}
            self.assertEqual(attempts, {first[0]: 1, first[1]: 2, rest[0]: 1})
            pairs = report.thinking_pairs(folder / "continuations.jsonl")
            self.assertEqual(len(pairs), 9)
            self.assertNotIn("primary_recovery", report.summarize(pairs)["by_cap"]["512"])

            queue = Path(tmp) / "labels.csv"
            report.export_queue(queue, pairs)
            with self.assertRaises(ValueError):
                report.read_labels(queue, pairs)
            with queue.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.reader(f))
            for row in rows[1:]:
                row[-3:] = ["correct", "yes", "yes"]
            rows[1][-2] = "unclear"
            rows[2][-1] = "no"
            rows[3][-3] = "incorrect"
            with queue.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(rows)
            summary = report.summarize(pairs, report.read_labels(queue, pairs))["by_cap"]
            self.assertEqual(summary["512"]["primary_recovery"], 8)
            self.assertEqual(summary["1024"]["primary_recovery"], 9)
            self.assertEqual(summary["1024"]["strict_recovery"], 8)
            self.assertEqual(summary["2048"]["primary_recovery"], 8)
            rows[1][7] = "different continuation"
            with queue.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(rows)
            with self.assertRaisesRegex(ValueError, "does not match"):
                report.read_labels(queue, pairs)

    def test_incomplete_or_duplicate_pairs_are_rejected(self):
        row = dict(site="thinking", index=0, seed=7, arm="control", outputs=dict.fromkeys(report.CAPS))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "continuations.jsonl"
            ex.append_jsonl(path, row)
            with self.assertRaisesRegex(ValueError, "complete Thinking pairs"):
                report.thinking_pairs(path)
            ex.append_jsonl(path, row)
            with self.assertRaisesRegex(ValueError, "Duplicate trial"):
                report.thinking_pairs(path)


if __name__ == "__main__":
    unittest.main()
