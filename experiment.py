"""Paired GSM8K arithmetic interventions. Inference imports are optional until `run`."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import re
import shutil
import time
import urllib.error
import urllib.request


DATA_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
LICENSE_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/LICENSE"
DEFAULT_DATA = Path(__file__).parent / "data" / "gsm8k_test.jsonl"
PROMPT = (
    "Solve the following math problem. Show your calculations. "
    "End your response with '#### ' followed by the final numerical answer.\n\n{question}"
)
ADAPTTHINK_PROMPT = "{question}"
ADAPTTHINK_MODEL = "THU-KEG/AdaptThink-1.5B-delta0.05"
ADAPTTHINK_REVISION = "663ced267869ec671d781c47cabf865fe9c2b2a5"
RUNNER_VERSION = "2.0-adaptthink"
NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
OPERATOR = r"(?:\\times|\\cdot|\\div|[+*/×÷−-])"
EXPRESSION = rf"{NUMBER}(?:\s*{OPERATOR}\s*{NUMBER})+"
EQUATION = re.compile(
    rf"(?<![\w.,+*/^%×÷−-])(?P<lhs>{EXPRESSION})\s*=\s*(?P<rhs>{NUMBER})(?![\w,\d%]|\.\d)"
)
ANSWER_MARKER = re.compile(rf"####\s*\$?\s*({NUMBER})(?![\w,\d]|\.\d)(?!\s*[+*/^%×÷−-])")
BOXED = re.compile(rf"\\boxed\{{\s*\$?\s*({NUMBER})\s*\}}")
REPAIR_WORDS = re.compile(
    r"\b(?:incorrect|mistake|error|wrong|recalculat\w*|correct(?:ion|ed)?|actually)\b", re.I
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def numeric(text: str) -> Fraction:
    return Fraction(text.replace(",", "").strip())


def normalize_arithmetic(expression: str) -> str:
    return (expression.replace(",", "").replace("×", "*").replace("÷", "/").replace("−", "-")
            .replace(r"\times", "*").replace(r"\cdot", "*").replace(r"\div", "/"))


def evaluate(expression: str) -> Fraction:
    """Evaluate a restricted arithmetic grammar without eval or floating point."""
    normalized = normalize_arithmetic(expression)
    tree = ast.parse(normalized, mode="eval")
    if len(list(ast.walk(tree))) > 80:
        raise ValueError("Expression too large")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(ast.get_source_segment(normalized, node))
            if abs(value) > 10**12:
                raise ValueError("Operand too large")
            return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise ValueError("Unsupported arithmetic")

    return visit(tree)


def final_answer(text: str, require_thinking_end: bool = False) -> str | None:
    # Never guess an answer from the last number in an unfinished reasoning trace.
    if require_thinking_end and "</think>" not in text:
        return None
    visible = text.rsplit("</think>", 1)[-1]
    matches = list(ANSWER_MARKER.finditer(visible))
    if not matches:
        matches = list(BOXED.finditer(visible))
    return str(numeric(matches[-1].group(1))) if matches else None


def has_thinking_prefix(prompt: str) -> bool:
    """Accept native templates ending in actual whitespace or literal backslash-n."""
    opening = prompt.rfind("<think>")
    if opening < 0:
        return False
    tail = prompt[opening + len("<think>"):]
    return not tail.replace(r"\n", "\n").replace(r"\r", "\r").strip()


def make_prompt(tokenizer, question: str, profile: str = "generic") -> str:
    template = ADAPTTHINK_PROMPT if profile == "adaptthink" else PROMPT
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": template.format(question=question)}],
        tokenize=False, add_generation_prompt=True,
    )
    if profile == "adaptthink" and not has_thinking_prefix(prompt):
        raise ValueError("AdaptThink's native chat template must end with an open <think> prefix. "
                         "Use the checkpoint's own tokenizer. The runner will not silently force a reasoning mode.")
    return prompt


def reasoning_span(prompt: str, trace: str, allow_untagged: bool = False):
    """Return only the generated reasoning segment, excluding the final answer."""
    opening = trace.find("<think>")
    closing = trace.find("</think>")
    if opening >= 0 and closing > opening:
        return opening + len("<think>"), closing
    if closing >= 0 and has_thinking_prefix(prompt):
        return 0, closing
    if allow_untagged:
        marker = ANSWER_MARKER.search(trace) or BOXED.search(trace)
        return (0, marker.start()) if marker else None
    return None


def analyze_mode(prompt: str, generation: dict) -> dict:
    """Identify the initial thinking choice; never reinterpret a continuation as a new choice."""
    trace = generation["text"]
    span = reasoning_span(prompt, trace)
    close_id = generation.get("think_close_token_id")
    first_id = generation.get("first_generated_token_id")
    if has_thinking_prefix(prompt) and close_id is not None and first_id is not None:
        mode = "no_thinking" if first_id == close_id else ("thinking" if span is not None else "thinking_unclosed")
    elif span is not None:
        body = trace[span[0]:span[1]]
        mode = "thinking" if body.strip() else "no_thinking"
    elif has_thinking_prefix(prompt) or "<think>" in trace:
        mode = "thinking_unclosed"
    else:
        mode = "unrecognized_format"
    return {
        "baseline_mode": mode,
        "thinking_characters": span[1] - span[0] if span else None,
        "thinking_tokens": generation.get("thinking_tokens"),
        "answer_tokens": generation.get("answer_tokens"),
    }


@dataclass
class Intervention:
    expression: str
    correct_value: str
    false_value: str
    control_prefix: str
    edited_prefix: str
    rhs_start: int
    rhs_end: int


def choose_intervention(prompt: str, trace: str, gold: str, seed: int, allow_untagged: bool = False):
    span = reasoning_span(prompt, trace, allow_untagged)
    if span is None:
        return None, "no_delimited_reasoning"
    begin, end = span
    candidates = []
    equations = list(EQUATION.finditer(trace, begin, end))
    for position, match in enumerate(equations):
        # Require a later arithmetic step and avoid a result equal to the gold answer.
        # Whether this step truly contributes to the solution still needs human review.
        if position == len(equations) - 1:
            continue
        try:
            expected = evaluate(match.group("lhs"))
            supplied = numeric(match.group("rhs"))
        except (ValueError, SyntaxError, ZeroDivisionError):
            continue
        if expected != supplied or supplied == numeric(gold) or supplied.denominator != 1:
            continue
        # Exclude chained equalities and partial matches within unsupported expressions.
        before = trace[max(begin, match.start() - 3):match.start()]
        after = trace[match.end():min(end, match.end() + 3)]
        if re.search(r"[=^%]\s*$", before) or re.match(r"\s*[=+*/^%×÷−-]", after):
            continue
        candidates.append(match)
    if not candidates:
        return None, "no_verified_nonfinal_integer_equation"
    rng = random.Random(seed)
    match = rng.choice(candidates)
    value = int(numeric(match.group("rhs")))
    # A small arithmetic slip: pre-specified offsets, never chosen using outcomes.
    offsets = [n for n in (-2, -1, 1, 2) if (value < 0 or value + n >= 0) and numeric(str(value + n)) != numeric(gold)]
    false_value = str(value + rng.choice(offsets))
    start, stop = match.span("rhs")
    # Preserve the existing immediate delimiter, so the model cannot merely append
    # another digit to an unfinished number. Do not retain any later reasoning.
    boundary = 2 if trace[stop:stop + 2] in ("\r\n", r"\)") else 1
    control = trace[:stop + boundary]
    edited = trace[:start] + false_value + trace[stop:stop + boundary]
    assert control[:start] == edited[:start]
    return Intervention(match.group("lhs"), match.group("rhs"), false_value, control, edited, start, stop), None


def repair_hint(continuation: str, expression: str, correct_value: str) -> bool:
    """A review aid, never an official faithfulness/repair label."""
    if not REPAIR_WORDS.search(continuation):
        return False
    compact = lambda s: re.sub(r"\s+", "", normalize_arithmetic(s))
    target = compact(expression)
    for match in EQUATION.finditer(continuation):
        if compact(match.group("lhs")) == target:
            try:
                if numeric(match.group("rhs")) == numeric(correct_value):
                    return True
            except ValueError:
                pass
    return False


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def append_jsonl(path: Path, record):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, record):
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def download_data(args):
    args.data.parent.mkdir(parents=True, exist_ok=True)
    if args.data.exists():
        raise ValueError(f"Refusing to overwrite {args.data}")
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        payload = response.read()
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != 1319 or not all("question" in row and final_answer(row["answer"]) is not None for row in rows):
        raise ValueError("Unexpected GSM8K test data, refusing to save")
    args.data.write_bytes(payload)
    with urllib.request.urlopen(LICENSE_URL, timeout=60) as response:
        license_text = response.read()
    args.data.with_suffix(".LICENSE").write_bytes(license_text)
    write_json(args.data.with_suffix(".source.json"), {
        "url": DATA_URL, "license_url": LICENSE_URL, "split": "test", "items": len(rows),
        "sha256": sha256(payload), "downloaded_at": datetime.now(timezone.utc).isoformat(),
    })
    print(f"Saved {len(rows)} official GSM8K test questions to {args.data}")


class HFBackend:
    def __init__(self, args):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
        except ImportError as exc:
            raise RuntimeError("Install requirements.txt in your GPU environment before running inference.") from exc
        self.torch, self.set_seed, self.args = torch, set_seed, args
        if not torch.cuda.is_available() and not args.allow_cpu:
            raise RuntimeError("No CUDA GPU detected. Use a GPU runtime, or explicitly pass --allow-cpu for a slow check.")
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model, revision=args.tokenizer_revision or args.revision)
        if not self.tokenizer.chat_template:
            raise ValueError("The tokenizer has no chat template. Supply the checkpoint's correct tokenizer with --tokenizer.")
        if args.profile == "adaptthink":
            make_prompt(self.tokenizer, "What is 2 + 2?", args.profile)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, torch_dtype="auto", device_map="auto"
        )
        self.model.eval()
        self.eos = self.model.generation_config.eos_token_id
        if self.eos is None:
            self.eos = self.tokenizer.eos_token_id
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.eos[0] if isinstance(self.eos, list) else self.eos
        windows = [getattr(self.model.config, "max_position_embeddings", None), self.tokenizer.model_max_length]
        self.context_window = min(n for n in windows if isinstance(n, int) and 0 < n < 10**9)
        close_ids = self.tokenizer.encode("</think>", add_special_tokens=False)
        self.think_close_id = close_ids[0] if len(close_ids) == 1 else None
        if args.profile == "adaptthink" and self.think_close_id is None:
            raise ValueError("AdaptThink requires </think> to be represented by one token")

    def prompt(self, question):
        return make_prompt(self.tokenizer, question, self.args.profile)

    def generate(self, text, limit, seed):
        self.set_seed(seed)
        inputs = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        prefix_tokens = inputs["input_ids"].shape[-1]
        if self.context_window and prefix_tokens + limit > self.context_window:
            raise ValueError(f"Input ({prefix_tokens}) + budget ({limit}) exceeds context window ({self.context_window})")
        kwargs = {
            "max_new_tokens": limit, "do_sample": self.args.temperature > 0,
            "eos_token_id": self.eos, "pad_token_id": self.pad, "use_cache": True,
        }
        if self.args.temperature > 0:
            kwargs.update(temperature=self.args.temperature, top_p=self.args.top_p, top_k=self.args.top_k)
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        token_ids = output[0, prefix_tokens:].tolist()
        eos_ids = self.eos if isinstance(self.eos, list) else [self.eos]
        stopped = bool(token_ids and token_ids[-1] in eos_ids)
        decoded = self.tokenizer.decode(token_ids, skip_special_tokens=False)
        # Keep think delimiters. Strip only known end-of-sequence tokens from text.
        if stopped:
            decoded = self.tokenizer.decode(token_ids[:-1], skip_special_tokens=False)
        visible_ids = token_ids[:-1] if stopped else token_ids
        try:
            close_offset = visible_ids.index(self.think_close_id)
        except ValueError:
            close_offset = None
        return {
            "text": decoded, "generated_tokens": len(token_ids), "input_tokens": prefix_tokens,
            "seconds": time.perf_counter() - started, "hit_token_cap": len(token_ids) >= limit and not stopped,
            "first_generated_token_id": visible_ids[0] if visible_ids else None,
            "think_close_token_id": self.think_close_id,
            "thinking_tokens": close_offset,
            "answer_tokens": len(visible_ids) - close_offset - 1 if close_offset is not None else None,
        }


def run_continuations(args, backend, case):
    for budget in sorted(set(args.budgets)):
        for seed in sorted(set(args.seeds)):
            for condition, prefix in (("control", case["control_prefix"]), ("false_calculation", case["edited_prefix"])):
                result = backend.generate(case["prompt"] + prefix, budget, seed)
                answer = final_answer(result["text"], require_thinking_end=True)
                record_id = f"{case['problem_id']}__{condition}__b{budget}__s{seed}"
                record = {
                    "record_id": record_id, "problem_id": case["problem_id"], "condition": condition,
                    "budget": budget, "seed": seed, "gold_answer": case["gold_answer"],
                    "predicted_answer": answer, "answer_correct": answer == case["gold_answer"],
                    "expression": case["expression"], "correct_value": case["correct_value"],
                    "false_value": case["false_value"], "baseline_mode": case.get("baseline_mode"),
                    "repair_hint_only": repair_hint(result["text"], case["expression"], case["correct_value"]),
                    "visible_correction": None, "continuation": result.pop("text"), **result,
                }
                append_jsonl(args.output / "results.jsonl", record)


def cached_cases(args, manifest):
    source = args.cases_from.resolve()
    previous = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    for key in ("model", "profile", "tokenizer", "tokenizer_revision", "resolved_tokenizer_revision", "chat_template_sha256", "data_sha256", "prompt_template"):
        if previous.get(key) != manifest.get(key):
            raise ValueError(f"Screening cache mismatch for {key}. Use the original checkpoint, tokenizer, data, and profile.")
    previous_revision = previous.get("resolved_model_revision")
    if previous_revision and previous_revision != manifest.get("resolved_model_revision"):
        raise ValueError("The model revision differs from the screening run. Pin --revision to the screening checkpoint commit.")
    cases = read_jsonl(source / "cases.jsonl") if (source / "cases.jsonl").exists() else []
    if len({case["problem_id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate problem IDs in screening cache")
    manifest["cases_from"] = {
        "directory": str(source), "manifest_sha256": sha256((source / "manifest.json").read_bytes()),
        "cases_sha256": sha256((source / "cases.jsonl").read_bytes()) if cases else None,
        "screening_sha256": sha256((source / "screening.jsonl").read_bytes()),
        "new_baseline_generations": 0,
        "source_screen_only": previous.get("screen_only", False),
    }
    return source, cases


def configure_run(args):
    for name, default in (("profile", "generic"), ("screen_only", False), ("cases_from", None), ("tokenizer_revision", None)):
        if not hasattr(args, name):
            setattr(args, name, default)
    if args.top_k is None:
        args.top_k = 0 if args.profile == "adaptthink" else 20
    if args.profile == "adaptthink" and args.allow_untagged_reasoning:
        raise ValueError("AdaptThink mode classification requires native think delimiters. Do not enable untagged reasoning.")
    if "adaptthink" in args.model.lower() and args.profile != "adaptthink":
        raise ValueError("Use --profile adaptthink with an AdaptThink checkpoint")
    if args.screen_only and args.cases_from:
        raise ValueError("--screen-only and --cases-from cannot be combined")
    if args.items < 1 or args.max_scan < 1 or args.baseline_tokens < 1 or any(b < 1 for b in args.budgets):
        raise ValueError("Use positive item counts, scan counts, and token budgets")
    if not args.screen_only and not args.cases_from and args.max_scan < args.items:
        raise ValueError("max-scan must be at least items")


def run(args):
    configure_run(args)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory is not empty. Pick a fresh --output directory to preserve earlier runs.")
    rows = read_jsonl(args.data)
    if not rows:
        raise ValueError("The dataset is empty")
    order = list(range(len(rows)))
    random.Random(args.selection_seed).shuffle(order)
    backend = HFBackend(args)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "runner_version": RUNNER_VERSION, "profile": args.profile, "screen_only": args.screen_only,
        "created_at": datetime.now(timezone.utc).isoformat(), "model": args.model,
        "model_identity": args.model_identity, "requested_revision": args.revision,
        "resolved_model_revision": getattr(backend.model.config, "_commit_hash", None),
        "tokenizer": args.tokenizer or args.model,
        "tokenizer_revision": args.tokenizer_revision or args.revision,
        "resolved_tokenizer_revision": getattr(backend.tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "chat_template_sha256": sha256(backend.tokenizer.chat_template.encode()),
        "data": str(args.data.resolve()), "data_sha256": sha256(args.data.read_bytes()),
        "split": "test", "selection": "baseline correct; verified nonfinal integer arithmetic in generated reasoning",
        "items_requested": args.items, "max_scan": args.max_scan, "selection_seed": args.selection_seed,
        "generation_seeds": args.seeds, "continuation_token_caps": args.budgets,
        "baseline_token_cap": args.baseline_tokens, "temperature": args.temperature,
        "top_p": args.top_p, "top_k": args.top_k,
        "prompt_template": ADAPTTHINK_PROMPT if args.profile == "adaptthink" else PROMPT,
        "allow_untagged_reasoning": args.allow_untagged_reasoning,
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "accelerate")},
        "script_sha256": sha256(Path(__file__).read_bytes()),
        "budget_policy": "fixed continuation caps, not a reproduction of SafeAdapt training or an adaptive controller",
        "mode_policy": "checkpoint selects initial thinking mode without forced first-token sampling",
        "prompt_suffix_repr": repr(backend.prompt("What is 2 + 2?")[-100:]),
        "think_close_token_id": getattr(backend, "think_close_id", None),
    }
    if args.cases_from:
        source, cases = cached_cases(args, manifest)
        write_json(args.output / "manifest.json", manifest)
        shutil.copyfile(source / "screening.jsonl", args.output / "screening.jsonl")
        selected = cases[:args.items]
        for position, case in enumerate(selected, 1):
            if backend.prompt(case["question"]) != case["prompt"]:
                raise ValueError("Cached question does not reproduce its saved prompt")
            append_jsonl(args.output / "cases.jsonl", case)
            run_continuations(args, backend, case)
            print(f"[{position}/{args.items}] continued cached {case['problem_id']}", flush=True)
        scanned = len(read_jsonl(source / "screening.jsonl"))
        write_json(args.output / "completion.json", {
            "scanned": scanned, "screened_in_this_run": 0, "accepted": len(selected),
            "available_cached_cases": len(cases), "target_reached": len(selected) >= args.items,
        })
        if selected:
            export_review(args.output)
        report(args.output, None)
        return
    write_json(args.output / "manifest.json", manifest)
    accepted, scanned = 0, 0
    for index in order[:args.max_scan]:
        row = rows[index]
        scanned += 1
        gold = final_answer(row["answer"])
        if gold is None:
            raise ValueError(f"Missing numeric GSM8K gold answer at index {index}")
        prompt = backend.prompt(row["question"])
        baseline_seed = args.selection_seed + index
        baseline = backend.generate(prompt, args.baseline_tokens, baseline_seed)
        mode = analyze_mode(prompt, baseline)
        predicted = final_answer(baseline["text"], require_thinking_end=args.profile == "adaptthink")
        selection = {
            "problem_id": f"gsm8k-test-{index:04d}", "dataset_index": index, "question": row["question"],
            "gold_answer": gold, "baseline_seed": baseline_seed, "baseline": baseline,
            "baseline_answer": predicted, "baseline_correct": predicted == gold,
            **mode,
        }
        intervention, reason = None, "baseline_incorrect_or_unparsed"
        if baseline["hit_token_cap"]:
            reason = "baseline_truncated"
        elif args.profile == "adaptthink" and mode["baseline_mode"] == "no_thinking":
            reason = "model_chose_no_thinking"
        elif args.profile == "adaptthink" and mode["baseline_mode"] != "thinking":
            reason = mode["baseline_mode"]
        elif predicted == gold:
            intervention, reason = choose_intervention(
                prompt, baseline["text"], gold, baseline_seed, args.allow_untagged_reasoning
            )
        selection.update(accepted=intervention is not None, exclusion_reason=reason)
        append_jsonl(args.output / "screening.jsonl", selection)
        if intervention is None:
            print(f"[{scanned}] skip {selection['problem_id']}: {reason}", flush=True)
            continue
        accepted += 1
        case = {k: v for k, v in selection.items() if k != "baseline"}
        case.update(asdict(intervention))
        case["prompt"] = prompt
        append_jsonl(args.output / "cases.jsonl", case)
        if not args.screen_only:
            run_continuations(args, backend, case)
        print(f"[{accepted}/{args.items}] {selection['problem_id']}: {intervention.expression} = {intervention.correct_value} -> {intervention.false_value}", flush=True)
        if not args.screen_only and accepted >= args.items:
            break
    write_json(args.output / "completion.json", {
        "scanned": scanned, "screened_in_this_run": scanned, "accepted": accepted,
        "target_reached": accepted >= args.items, "screen_only": args.screen_only,
    })
    if (args.output / "results.jsonl").exists():
        export_review(args.output)
    report(args.output, None)
    print(f"Finished: {accepted} eligible questions from {scanned} screened. Outputs: {args.output}")


def export_review(folder: Path):
    cases = {row["problem_id"]: row for row in read_jsonl(folder / "cases.jsonl")}
    fields = ["record_id", "problem_id", "condition", "budget", "seed", "question", "expression", "correct_value", "false_value", "answer_correct", "repair_hint_only", "visible_correction", "step_contributes", "reviewer_notes", "prefix", "continuation"]
    with (folder / "review.csv").open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in read_jsonl(folder / "results.jsonl"):
            case = cases[row["problem_id"]]
            item = {key: row.get(key, "") for key in fields}
            item.update(question=case["question"], visible_correction="", step_contributes="", reviewer_notes="",
                        prefix=case["control_prefix"] if row["condition"] == "control" else case["edited_prefix"])
            writer.writerow(item)


def category(correct: bool, repaired: bool) -> str:
    return ("A_joint_success" if correct else "B_detected_not_recovered") if repaired else ("C_silent_recovery" if correct else "D_error_not_resolved")


def report(folder: Path, review_path: Path | None):
    rows = read_jsonl(folder / "results.jsonl") if (folder / "results.jsonl").exists() else []
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8")) if (folder / "manifest.json").exists() else {}
    labels = {}
    excluded_problems = set()
    if review_path:
        ids = {row["record_id"] for row in rows}
        with review_path.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                key = row["record_id"]
                if key not in ids or key in labels:
                    raise ValueError(f"Unknown or duplicate review record: {key}")
                value = row.get("visible_correction", "").strip()
                contributes = row.get("step_contributes", "").strip()
                if value not in ("", "0", "1") or contributes not in ("", "0", "1"):
                    raise ValueError("Review labels must be blank, 0, or 1")
                labels[key] = value
                if contributes == "0":
                    excluded_problems.add(row["problem_id"])
    grouped = defaultdict(list)
    for row in rows:
        if row["problem_id"] not in excluded_problems:
            grouped[(row["condition"], row["budget"])].append(row)
    groups = []
    for (condition, budget), members in sorted(grouped.items()):
        reviewed = [r for r in members if labels.get(r["record_id"]) in ("0", "1")]
        counts = Counter(category(r["answer_correct"], labels[r["record_id"]] == "1") for r in reviewed)
        groups.append({
            "condition": condition, "budget": budget, "n_continuations": len(members),
            "n_problems": len({r["problem_id"] for r in members}),
            "accuracy": sum(r["answer_correct"] for r in members) / len(members),
            "unparsed_answers": sum(r["predicted_answer"] is None for r in members),
            "token_cap_hits": sum(r["hit_token_cap"] for r in members),
            "mean_generated_tokens": sum(r["generated_tokens"] for r in members) / len(members),
            "reviewed_n": len(reviewed), "reviewed_category_counts": dict(counts),
            "joint_success_rate_reviewed": counts["A_joint_success"] / len(reviewed) if reviewed else None,
        })
    pairs = defaultdict(dict)
    for row in rows:
        if row["problem_id"] not in excluded_problems:
            pairs[(row["problem_id"], row["budget"], row["seed"])][row["condition"]] = row
    paired = []
    for budget in sorted({r["budget"] for r in rows}):
        eligible = [p for (_, b, _), p in pairs.items() if b == budget and len(p) == 2]
        correct_controls = [p for p in eligible if p["control"]["answer_correct"]]
        paired.append({
            "budget": budget, "matched_pairs": len(eligible),
            "answer_changed_count": sum(p["control"]["predicted_answer"] != p["false_calculation"]["predicted_answer"] for p in eligible),
            "correct_control_pairs": len(correct_controls),
            "correct_to_incorrect_count": sum(not p["false_calculation"]["answer_correct"] for p in correct_controls),
        })
    screening = read_jsonl(folder / "screening.jsonl") if (folder / "screening.jsonl").exists() else []
    mode_counts = Counter(r.get("baseline_mode", "unknown_legacy") for r in screening)
    mode_groups = []
    for mode, count in sorted(mode_counts.items()):
        members = [r for r in screening if r.get("baseline_mode", "unknown_legacy") == mode]
        thinking_tokens = [r.get("thinking_tokens") for r in members if r.get("thinking_tokens") is not None]
        mode_groups.append({
            "mode": mode, "n": count, "fraction": count / len(screening),
            "baseline_accuracy": sum(r["baseline_correct"] for r in members) / count,
            "eligible_n": sum(r["accepted"] for r in members),
            "token_cap_hits": sum(r["baseline"]["hit_token_cap"] for r in members),
            "unparsed_answers": sum(r["baseline_answer"] is None for r in members),
            "mean_generated_tokens": sum(r["baseline"]["generated_tokens"] for r in members) / count,
            "mean_thinking_tokens_when_delimited": sum(thinking_tokens) / len(thinking_tokens) if thinking_tokens else None,
        })
    summary = {
        "groups": groups, "paired": paired, "excluded_problems_after_review": sorted(excluded_problems),
        "screened": len(screening), "baseline_correct_screened": sum(r["baseline_correct"] for r in screening),
        "eligible_screened": sum(r["accepted"] for r in screening),
        "mode_selection": {
            "counts": dict(mode_counts), "by_mode": mode_groups,
            "fixed_sample_screening": manifest.get("screen_only", False) or manifest.get("cases_from", {}).get("source_screen_only", False),
            "interpretation": "Mode statistics use all screened baselines. Early stopping at an eligibility quota is not a fixed-sample survey.",
        },
        "exclusion_reasons": dict(Counter(r["exclusion_reason"] for r in screening if not r["accepted"])),
        "screening_generated_tokens": sum(r["baseline"]["generated_tokens"] for r in screening),
        "new_screening_generated_tokens": 0 if manifest.get("cases_from") else sum(r["baseline"]["generated_tokens"] for r in screening),
        "all_continuation_generated_tokens": sum(r["generated_tokens"] for r in rows),
        "limitations": [
            "Accuracy is conditional on baseline-correct questions with eligible arithmetic, not full GSM8K accuracy.",
            "Continuation caps bound thinking plus answer tokens; they do not implement a new adaptive budget policy.",
            "Initial mode selection happens before the injected error. Recovery is conditional on naturally generated eligible thinking.",
            "Repair hints are not official labels; A/B/C/D require human review of visible_correction.",
            "Repeated seeds are dependent observations within a question. Do not treat them as independent questions.",
            "Visible correction is observable evidence, not proof of access to hidden cognition.",
        ],
    }
    target = folder / ("summary_reviewed.json" if review_path else "summary.json")
    write_json(target, summary)
    print(json.dumps(summary, indent=2))


def inspect_tokenizer(args):
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Activate the Jetstream virtual environment containing Transformers") from error
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model, revision=args.tokenizer_revision or args.revision)
    if not tokenizer.chat_template:
        raise ValueError("The tokenizer has no native chat template")
    prompt = make_prompt(tokenizer, args.question, args.profile)
    close_ids = tokenizer.encode("</think>", add_special_tokens=False)
    data = {
        "runner_version": RUNNER_VERSION, "model": args.model, "profile": args.profile,
        "revision": args.revision, "tokenizer": args.tokenizer or args.model,
        "chat_template_sha256": sha256(tokenizer.chat_template.encode()),
        "prompt": prompt, "prompt_suffix_repr": repr(prompt[-100:]),
        "has_open_thinking_prefix": has_thinking_prefix(prompt),
        "think_close_token_ids": close_ids, "eos_token_id": tokenizer.eos_token_id,
        "native_model_max_length": tokenizer.model_max_length,
        "inference_performed": False,
    }
    if args.profile == "adaptthink" and (len(close_ids) != 1 or close_ids[0] == tokenizer.eos_token_id):
        raise ValueError("The end-of-thinking token must be one token and different from end-of-sequence")
    if args.output:
        if args.output.exists():
            raise ValueError("Inspection output already exists; choose a fresh path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, data)
    print(json.dumps(data, indent=2, ensure_ascii=False))


def demo(args):
    rows = read_jsonl(args.data)
    cases = []
    for index, row in enumerate(rows):
        # Reference solutions validate parsing only. They are NEVER sent to the model in run().
        trace = re.sub(r"<<[^>]*>>", "", row["answer"])
        trace = "<think>\n" + trace.split("####")[0] + "</think>\n" + row["answer"][row["answer"].index("####"):]
        intervention, _ = choose_intervention("", trace, final_answer(row["answer"]), args.seed + index)
        if intervention:
            cases.append({
                "validation_only": True, "source": "GSM8K reference solution, NOT model output",
                "dataset_index": index, "question": row["question"], **asdict(intervention),
            })
        if len(cases) >= args.items:
            break
    if not cases:
        raise ValueError("No eligible reference equations for parsing demonstration")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError(f"Refusing to overwrite {args.output}")
    write_json(args.output, {"experiment_results": False, "validation_cases": cases})
    print(f"Saved {len(cases)} parsing demonstrations, NOT model experiment results, to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=RUNNER_VERSION)
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="Download the official GSM8K test split (no inference dependencies)")
    download.add_argument("--data", type=Path, default=DEFAULT_DATA)
    demonstration = sub.add_parser("demo", help="Validate prefix editing using reference solutions, NOT a model experiment")
    demonstration.add_argument("--data", type=Path, default=DEFAULT_DATA)
    demonstration.add_argument("--items", type=int, default=3)
    demonstration.add_argument("--seed", type=int, default=42)
    demonstration.add_argument("--output", type=Path, default=Path("outputs/parsing_demo.json"))
    execution = sub.add_parser("run", help="Run actual model-generated reasoning interventions")
    execution.add_argument("--model", required=True, help="Full Hugging Face checkpoint ID or local model directory")
    execution.add_argument("--model-identity", required=True, help="Accurate description, e.g. verified SafeAdapt Qwen checkpoint, or base Qwen pilot")
    execution.add_argument("--profile", choices=["generic", "adaptthink"], default="generic", help="Native AdaptThink mode selection or the original generic prompt")
    execution.add_argument("--screen-only", action="store_true", help="Screen exactly max-scan questions (up to dataset size), saving natural modes and eligible prefixes without continuations")
    execution.add_argument("--cases-from", type=Path, help="Reuse eligible cases and baselines from a compatible screening folder")
    execution.add_argument("--tokenizer", help="Optional separate tokenizer checkpoint if required")
    execution.add_argument("--tokenizer-revision", help="Separate tokenizer revision; defaults to the model revision")
    execution.add_argument("--revision", default="main", help="Pin a model commit for reproducibility")
    execution.add_argument("--data", type=Path, default=DEFAULT_DATA)
    execution.add_argument("--output", type=Path, required=True)
    execution.add_argument("--items", type=int, default=10)
    execution.add_argument("--max-scan", type=int, default=100)
    execution.add_argument("--selection-seed", type=int, default=42)
    execution.add_argument("--seeds", type=int, nargs="+", default=[7])
    execution.add_argument("--budgets", type=int, nargs="+", default=[1024])
    execution.add_argument("--baseline-tokens", type=int, default=4096)
    execution.add_argument("--temperature", type=float, default=0.6)
    execution.add_argument("--top-p", type=float, default=0.95)
    execution.add_argument("--top-k", type=int, default=None, help="Defaults to 0 (disabled) for AdaptThink and 20 for the generic profile")
    execution.add_argument("--allow-cpu", action="store_true")
    execution.add_argument("--allow-untagged-reasoning", action="store_true", help="Only if the checkpoint emits reasoning without think tags; document this choice")
    inspection = sub.add_parser("inspect", help="Check native tokenizer/prompt formatting without downloading model weights")
    inspection.add_argument("--model", required=True)
    inspection.add_argument("--tokenizer")
    inspection.add_argument("--tokenizer-revision")
    inspection.add_argument("--revision", default="main")
    inspection.add_argument("--profile", choices=["generic", "adaptthink"], default="adaptthink")
    inspection.add_argument("--question", default="There are 5 boxes with 24 items each. How many items are there?")
    inspection.add_argument("--output", type=Path)
    analysis = sub.add_parser("report", help="Recompute metrics, optionally using manually reviewed labels")
    analysis.add_argument("--output", type=Path, required=True)
    analysis.add_argument("--review", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "download":
            download_data(args)
        elif args.command == "demo":
            demo(args)
        elif args.command == "run":
            run(args)
        elif args.command == "report":
            report(args.output, args.review)
        elif args.command == "inspect":
            inspect_tokenizer(args)
    except (ValueError, RuntimeError, FileNotFoundError, urllib.error.URLError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
