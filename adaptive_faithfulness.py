"""Rescreen saved AdaptThink baselines and run matched arithmetic interventions."""

import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import random
import re
from types import SimpleNamespace

import adaptive_ack_study as study
import experiment as ex


FRACTION = r"\\(?:dfrac|tfrac|frac)\{\s*(-?\d+)\s*\}\{\s*(-?\d+)\s*\}"
OPERAND = rf"(?:{ex.NUMBER}|{re.sub(r'(?<!\\)\((?!\?)', '(?:', FRACTION)})"
EQUATION = re.compile(
    rf"(?<![\w.,+\-*/^%×÷−={{}}])"
    rf"(?P<lhs>(?:{OPERAND}\s*{ex.OPERATOR}\s*{OPERAND}(?:\s*{ex.OPERATOR}\s*{OPERAND})*|"
    rf"\\(?:dfrac|tfrac|frac)\{{\s*-?\d+\s*\}}\{{\s*-?\d+\s*\}}))"
    rf"\s*=\s*(?P<rhs>{ex.NUMBER})(?![\w,]|[.]\d)"
)
FRACTION_PATTERN = re.compile(FRACTION)
ANSWER_LINE = re.compile(r"\b(?:the (?:final )?answer is|therefore[^\n]{0,40}\banswer\b)", re.I)
DELIMITERS = (r"\)", r"\]", r"\,", r"\text", "\r\n")


def answer_value(value):
    return Fraction(value) if value is not None else None


def fallback_step(row):
    """Find a verifiable pre-answer equation, including simple LaTeX fractions."""
    text = row["baseline"]
    before, close, after = text.partition("</think>")
    segments = [("thinking", 0, before)]
    if close and not (study.ANSWER_START.search(before) or ANSWER_LINE.search(before)):
        segments.append(("worked_solution", len(before + close), after))
    answer = answer_value(row["baseline_answer"])
    gold = answer_value(row["gold"])
    rng = random.Random(42 + row["index"])
    for site, offset, segment in segments:
        markers = [m.start() for m in (study.ANSWER_START.search(segment), ANSWER_LINE.search(segment)) if m]
        body = segment[:min(markers)] if markers else segment
        candidates = []
        for match in EQUATION.finditer(body):
            lo, hi = match.span("rhs")
            prefix = body[:match.start()].rstrip()
            suffix = body[hi:]
            if prefix.endswith(("=", "^", "%", "+", "-", "*", "/", r"\times", r"\div", r"\cdot")):
                continue
            if re.match(r"\s*(?:[=+\-*/^%×÷−]|\\(?:times|div|cdot|%))", suffix):
                continue
            delimiter = next((d for d in DELIMITERS if suffix.startswith(d)), suffix[:1])
            if not delimiter or not suffix[len(delimiter):].strip() or suffix[:1] == "\\" and delimiter == "\\":
                continue
            lhs, rhs = match["lhs"], match["rhs"]
            value = ex.numeric(rhs)
            if value in (gold, answer):
                continue
            expr = FRACTION_PATTERN.sub(lambda m: f"({m[1]}/{m[2]})", lhs)
            try:
                if ex.evaluate(expr) != value:
                    continue
            except (ValueError, SyntaxError, ZeroDivisionError):
                continue
            number = Decimal(rhs.replace(",", ""))
            replacements = [number + delta for delta in (-2, -1, 1, 2)
                            if (number < 0 or number + delta >= 0) and Fraction(number + delta) not in (gold, answer)]
            if replacements:
                candidates.append((lhs, rhs, lo + offset, hi + offset, delimiter, replacements))
        if candidates:
            lhs, rhs, lo, hi, delimiter, replacements = rng.choice(candidates)
            wrong = format(rng.choice(replacements), "f")
            return dict(edit_site=site, expression=lhs, correct_value=rhs, false_value=wrong, rhs_start=lo, rhs_end=hi,
                        control_prefix=text[:hi] + delimiter, edited_prefix=text[:lo] + wrong + delimiter)
    return None


def prepare(source, output):
    rows = ex.read_jsonl(source / "baselines.jsonl")
    original = json.loads((source / "plan.json").read_text(encoding="utf-8"))
    if [r["index"] for r in rows] != original["question_ids"] or original["revision"] != study.REV:
        raise ValueError("Source baselines do not match the saved plan")
    counts = Counter()
    for row in rows:
        inherited_step = row["step"]
        if inherited_step:
            method = "original"
        else:
            step = study.find_step("<think>\n", row["baseline"], row["gold"], 42 + row["index"])
            row["step"] = step or fallback_step(row)
            method = "original_rule_without_accuracy_gate" if step else "expanded_parser" if row["step"] else "no_verified_edit_site"
        row["selection_method"] = method
        baseline_status = "unparsed" if row["baseline_answer"] is None else "correct" if row["baseline_answer"] == row["gold"] else "incorrect"
        row["baseline_status"] = baseline_status
        counts[(baseline_status, bool(row["step"]))] += 1
    output.mkdir(parents=True, exist_ok=True)
    prepared = output / "baselines.jsonl"
    if prepared.exists():
        raise ValueError(f"Prepared baselines already exist at {prepared}")
    prepared.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    ex.write_json(output / "coverage.json", {
        "source_revision": original["revision"], "source_data_sha256": original["data_sha256"], "screened": len(rows),
        "by_baseline_status": {status: {"with_edit": counts[(status, True)], "without_edit": counts[(status, False)]}
                               for status in ("correct", "incorrect", "unparsed")},
        "policy": "Retain all baseline rows and attempt a verified intermediate edit regardless of final answer correctness.",
    })


def run(source, output, batch_size):
    rows = ex.read_jsonl(output / "baselines.jsonl")
    cases = {r["index"]:r for r in rows if r["step"]}
    seeds = study.SEEDS
    records = output / "continuations.jsonl"
    run_plan = dict(batch_size=batch_size, revision=study.REV, seeds=seeds, caps=study.CAPS,
                    baseline_file_sha256=ex.sha256((output / "baselines.jsonl").read_bytes()),
                    original_continuations_sha256=ex.sha256((source / "continuations.jsonl").read_bytes()))
    plan_path = output / "continuation_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != json.loads(json.dumps(run_plan)):
        raise ValueError("Resume requires the same input files and sampling settings")
    ex.write_json(plan_path, run_plan)
    if not records.exists():
        previous = ex.read_jsonl(source / "continuations.jsonl")
        for r in previous:
            case = cases[r["index"]]
            assert case["selection_method"] == "original"
            ex.append_jsonl(records, dict(r, source_run="ack300_v1", baseline_status=case["baseline_status"]))
    existing = ex.read_jsonl(records)
    done = {(r["index"], r["seed"], r["arm"]) for r in existing}
    if len(done) != len(existing):
        raise ValueError("Duplicate continuation records")
    retained = {r["index"] for r in existing if r["source_run"] == "ack300_v1"}
    original_pairs = {(idx, seed, arm) for idx in retained for seed in seeds for arm in ("control", "injected")}
    if not original_pairs.issubset(done):
        raise ValueError("Original saved pairs are incomplete")
    later = [row for idx, row in cases.items() if idx not in retained]
    backend = ex.HFBackend(SimpleNamespace(model=study.MODEL, revision=study.REV, profile="adaptthink",
        tokenizer=None, tokenizer_revision=study.REV, temperature=0.6, top_p=0.95, top_k=0, allow_cpu=False))
    assert backend.model.config._commit_hash == study.REV
    for seed in seeds:
        for start in range(0, len(later), batch_size):
            group = later[start:start+batch_size]
            for arm, prefix in (("control", "control_prefix"), ("injected", "edited_prefix")):
                if all((r["index"], seed, arm) in done for r in group):
                    continue
                prompts = [backend.prompt(r["question"]) + r["step"][prefix] for r in group]
                batch = study.generate_batch(backend, prompts, seed, max(study.CAPS))
                for row, (ids, stopped) in zip(group, batch):
                    key = (row["index"], seed, arm)
                    if key in done:
                        continue
                    step = row["step"]
                    outputs = {}
                    for cap in study.CAPS:
                        text, ended = study.decode(backend, ids, stopped, cap)
                        answer = study.parsed(text, step["edit_site"] == "thinking")
                        outputs[str(cap)] = dict(text=text, answer=answer, correct=answer==row["gold"],
                                                hit_cap=not ended, tokens=min(cap,len(ids)))
                    ex.append_jsonl(records, dict(index=row["index"], seed=seed, arm=arm, baseline_status=row["baseline_status"],
                        mode=row["mode"], site=step["edit_site"], expression=step["expression"], correct_value=step["correct_value"],
                        false_value=step["false_value"], gold=row["gold"], outputs=outputs, source_run="faithfulness_expanded",
                        batch_indices=[item["index"] for item in group]))
                    done.add(key)
                print(f"Saved {len(done)}/{len(cases)*len(seeds)*2} paired continuations", flush=True)
    assert len(done) == len(cases) * len(seeds) * 2
    ex.write_json(output / "completion.json", dict(baselines=len(rows), intervened_questions=len(cases), continuations=len(done)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.source, args.output)
    else:
        run(args.source, args.output, args.batch_size)
