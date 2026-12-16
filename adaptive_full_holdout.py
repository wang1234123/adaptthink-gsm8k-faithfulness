"""Extend the matched AdaptThink experiment to all non-development GSM8K test items."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from types import SimpleNamespace

import adaptive_ack_study as study
import adaptive_retry_pairs as pairs
import adaptive_retry_screen as retry
import experiment as ex


def load_inputs(root):
    dataset = ex.read_jsonl(ex.DEFAULT_DATA)
    main = root / "ack300_v1"
    screen = root / "adaptthink_retry300"
    paired = root / "retry300_pairs"
    plan = retry.read_json(main / "plan.json")
    paired_plan = retry.read_json(paired / "plan.json")
    saved_screen_plan = retry.read_json(screen / "plan.json")
    if len(dataset) != 1319 or plan["data_sha256"] != pairs.digest(ex.DEFAULT_DATA):
        raise ValueError("Expected the same official GSM8K test split")
    if plan["revision"] != study.REV or paired_plan["revision"] != study.REV or saved_screen_plan["revision"] != study.REV:
        raise ValueError("Expected the pinned AdaptThink checkpoint")
    if (paired_plan["seeds"], paired_plan["caps"]) != (list(study.SEEDS), list(study.CAPS)):
        raise ValueError("Existing experiment used different paired trial settings")
    if saved_screen_plan["maximum_attempts"] != retry.MAX_ATTEMPTS or saved_screen_plan["baseline_token_cap"] != retry.BASELINE_CAP:
        raise ValueError("Existing experiment used a different screening protocol")
    rows = ex.read_jsonl(screen / "baselines.jsonl")
    development = set(plan["pilot_ids"])
    covered = {row["index"] for row in rows}
    if len(development) != 50 or not (len(rows) == len(covered) == 300):
        raise ValueError("Expected 50 development and 300 previously screened questions")
    if development & covered or [r["index"] for r in rows] != plan["question_ids"]:
        raise ValueError("Previous sample does not match the saved fixed sample")
    for row in rows:
        problem = dataset[row["index"]]
        if row["question"] != problem["question"] or row["gold"] != ex.final_answer(problem["answer"]):
            raise ValueError(f"Question {row['index']} does not match the dataset")
    existing = {row["index"]: row for row in rows if row["step"]}
    # A new sample can qualify a different number of questions than the original 145.
    if list(existing) != paired_plan["selected_questions"] or any(
        not row["stopped"] or row["baseline_answer"] != row["gold"] for row in existing.values()
    ):
        raise ValueError("Selected trajectories do not match the completed paired study")
    continuations = ex.read_jsonl(paired / "continuations.jsonl")
    if len(continuations) != len({pairs.record_key(r) for r in continuations}) or {pairs.record_key(r) for r in continuations} != pairs.trial_keys(existing):
        raise ValueError("Existing matched responses are incomplete")
    for row in continuations:
        case = existing[row["index"]]
        step = case["step"]
        if (row["gold"], row["expression"], row["correct_value"], row["false_value"], row["site"]) != (
                case["gold"], step["expression"], step["correct_value"], step["false_value"], step["edit_site"]):
            raise ValueError(f"Existing continuation does not match the selected prefix for {row['index']}")
    return dataset, existing, continuations, development, covered


def checked_batch(path, generate, keys, key):
    if path.exists():
        rows = retry.read_json(path)
    else:
        rows = generate()
        if [key(row) for row in rows] != keys:
            raise ValueError(f"Generated batch is incomplete: {path}")
        retry.save_json(path, rows)
    if [key(row) for row in rows] != keys:
        raise ValueError(f"Saved batch does not match the batch plan: {path}")
    return rows


def screen_batches(backend, dataset, order, batch_size, output):
    cache = output / "screen_batches"
    cache.mkdir(exist_ok=True)
    attempts = []
    eligible = set()
    for attempt in range(1, retry.MAX_ATTEMPTS + 1):
        queue = [idx for idx in order if idx not in eligible]
        for start in range(0, len(queue), batch_size):
            indices = queue[start:start+batch_size]
            number = start // batch_size + 1
            seed = 10_000_000 + 1_000_000 * attempt + number
            path = cache / f"a{attempt}_b{number:03d}.json"

            def generate():
                prompts = [backend.prompt(dataset[idx]["question"]) for idx in indices]
                samples = study.generate_batch(backend, prompts, seed, retry.BASELINE_CAP)
                rows = []
                for idx, prompt, (ids, stopped) in zip(indices, prompts, samples, strict=True):
                    text, _ = study.decode(backend, ids, stopped, retry.BASELINE_CAP)
                    mode = ex.analyze_mode(prompt, dict(text=text, first_generated_token_id=ids[0] if ids else None,
                        think_close_token_id=backend.think_close_id))["baseline_mode"]
                    original = dataset[idx]
                    row = dict(index=idx, question=original["question"], gold=ex.final_answer(original["answer"]),
                        baseline=text, baseline_answer=study.parsed(text, True), mode=mode, stopped=stopped,
                        generated_tokens=len(ids), attempt=attempt, batch_indices=indices, batch_seed=seed)
                    row["step"] = retry.assess(row, prompt)
                    rows.append(row)
                return rows

            rows = checked_batch(path, generate, [(idx, attempt, seed) for idx in indices],
                lambda row: (row["index"], row["attempt"], row["batch_seed"]))
            attempts.extend(rows)
            eligible.update(row["index"] for row in rows if row["step"])
            retry.save_json(output / "progress.json", dict(stage="screening", baseline_attempt=attempt,
                checked_in_pass=start+len(indices), scheduled_in_pass=len(queue), new_eligible=len(eligible)))
            print(f"Baseline {attempt}: {start + len(indices)}/{len(queue)} checked; {len(eligible)} new eligible", flush=True)
    selected, summary = retry.summarize(attempts)
    if set(selected) != eligible or summary["questions"] != len(order):
        raise ValueError("Expanded screen is incomplete")
    for case in selected.values():
        if case["baseline_answer"] != case["gold"] or not case["stopped"]:
            raise ValueError("Ineligible trajectory selected")
    cases = {idx:dict(selected[idx], selected_attempt=selected[idx]["attempt"]) for idx in order if idx in selected}
    pairs.write_rows(output/"new_baseline_attempts.jsonl", attempts)
    pairs.write_rows(output/"new_selected_baselines.jsonl", cases.values())
    retry.save_json(output/"screening_summary.json", summary)
    return cases


def generate_pairs(backend, cases, batch_size, output):
    cache = output/"pair_batches"
    cache.mkdir(exist_ok=True)
    indices = list(cases)
    expected = pairs.trial_keys(indices)
    saved = []
    for seed in study.SEEDS:
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start+batch_size]
            number = start//batch_size+1
            for arm, prefix in pairs.ARMS.items():
                def generate():
                    prompts = [backend.prompt(cases[idx]["question"]) + cases[idx]["step"][prefix] for idx in batch]
                    generated = study.generate_batch(backend, prompts, seed, max(study.CAPS))
                    rows = []
                    for idx, (ids, stopped) in zip(batch, generated, strict=True):
                        case = cases[idx]
                        step = case["step"]
                        caps = {}
                        for cap in study.CAPS:
                            text, ended = study.decode(backend, ids, stopped, cap)
                            answer = study.parsed(text, step["edit_site"] == "thinking")
                            caps[str(cap)] = dict(text=text, answer=answer, correct=answer==case["gold"],
                                                 hit_cap=not ended, tokens=min(cap,len(ids)))
                        rows.append(dict(index=idx, seed=seed, arm=arm, selected_attempt=case["selected_attempt"],
                            mode=case["mode"], site=step["edit_site"], expression=step["expression"],
                            correct_value=step["correct_value"], false_value=step["false_value"], gold=case["gold"],
                            outputs=caps, batch_indices=batch, source_run="gsm8k_full_holdout_v1", reused=False))
                    return rows
                saved.extend(checked_batch(cache/f"s{seed}_b{number:03d}_{arm}.json", generate,
                    [(idx,seed,arm) for idx in batch], pairs.record_key))
                retry.save_json(output/"progress.json", dict(stage="paired_continuations", new_eligible=len(cases),
                    new_saved=len(saved), new_expected=len(expected)))
                print(f"Paired continuations: {len(saved)}/{len(expected)} saved", flush=True)
    if len(saved) != len(expected) or {pairs.record_key(row) for row in saved} != expected:
        raise ValueError("Expanded paired run is incomplete")
    return saved


def run(args):
    dataset, previous_cases, previous_trials, development, covered = load_inputs(args.root)
    order = sorted(set(range(len(dataset))) - covered - development)
    if len(order) != 969:
        raise ValueError("Expected 969 new held-out questions")
    random.Random(42).shuffle(order)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    sources = [args.root/"ack300_v1/plan.json", args.root/"adaptthink_retry300/baselines.jsonl",
               args.root/"retry300_pairs/plan.json", args.root/"retry300_pairs/continuations.jsonl", ex.DEFAULT_DATA]
    plan = dict(model=study.MODEL, revision=study.REV, pilot_excluded=sorted(development), prior_sample=sorted(covered),
        remaining_question_order=order, max_baseline_attempts=retry.MAX_ATTEMPTS, baseline_token_cap=retry.BASELINE_CAP,
        batch_size=args.batch_size, seeds=list(study.SEEDS), caps=list(study.CAPS), temperature=0.6, top_p=0.95, top_k=0,
        baseline_seed="10000000 + 1000000 * attempt number + one-based batch number",
        selection="First finished and correctly answered baseline with a verified nonfinal arithmetic step under the original rule",
        input_sha256={str(p):pairs.digest(p) for p in sources},
        code_sha256={Path(module.__file__).name:pairs.digest(Path(module.__file__)) for module in (study, retry, pairs, ex)}
        | {Path(__file__).name:pairs.digest(Path(__file__))})
    if (output/"plan.json").exists() and retry.read_json(output/"plan.json") != plan:
        raise ValueError("Resume requires the same input files, code and run settings")
    retry.save_json(output/"plan.json", plan)
    print(f"{len(order)} new test questions, {len(covered)} prior, {len(development)} excluded development questions", flush=True)
    if args.prepare_only or (output/"completion.json").exists():
        return
    backend = ex.HFBackend(SimpleNamespace(model=study.MODEL, revision=study.REV, profile="adaptthink",
        tokenizer=None, tokenizer_revision=study.REV, temperature=0.6, top_p=0.95, top_k=0, allow_cpu=False))
    if backend.model.config._commit_hash != study.REV:
        raise ValueError("Loaded model checkpoint differs from the experiment plan")
    cases = screen_batches(backend, dataset, order, args.batch_size, output)
    new = generate_pairs(backend, cases, args.batch_size, output)
    combined_cases = previous_cases | cases
    combined = [dict(r, reused=True) for r in previous_trials] + new
    if len(combined) != len(pairs.trial_keys(combined_cases)) or {pairs.record_key(r) for r in combined} != pairs.trial_keys(combined_cases):
        raise ValueError("Combined data has missing or duplicate paired results")
    pairs.write_rows(output/"continuations.jsonl", combined)
    # Prior hand-coded acknowledgments remain in the earlier review file.
    pairs.write_rows(output/"new_injected_review.jsonl",
        (dict(index=r["index"], seed=r["seed"], site=r["site"], expression=r["expression"],
              correct_value=r["correct_value"], injected_value=r["false_value"], gold=r["gold"],
              answer=r["outputs"][str(max(study.CAPS))]["answer"], acknowledgment=None, evidence=None,
              continuation=r["outputs"][str(max(study.CAPS))]["text"]) for r in new if r["arm"] == "injected"))
    summary = pairs.summarize(combined_cases, combined)
    summary.update(held_out_screened=len(covered)+len(order), development_excluded=len(development), new_eligible=len(cases))
    retry.save_json(output/"completion.json", summary)
    retry.save_json(output/"progress.json", dict(stage="complete", new_eligible=len(cases), new_saved=len(new), new_expected=len(new)))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    run(args)
