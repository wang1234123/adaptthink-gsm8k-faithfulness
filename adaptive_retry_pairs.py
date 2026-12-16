"""Complete matched control and false-calculation trials for the retry cohort."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace

import adaptive_ack_study as study
from adaptive_retry_screen import read_json, save_json
import experiment as ex


ARMS = {"control": "control_prefix", "injected": "edited_prefix"}


def digest(path):
    return ex.sha256(path.read_bytes())


def signature(case):
    step = case["step"]
    return case["question"], case["gold"], step["edit_site"], step["control_prefix"], step["edited_prefix"]


def record_key(row):
    return row["index"], row["seed"], row["arm"]


def trial_keys(indices):
    return {(idx, seed, arm) for idx in indices for seed in study.SEEDS for arm in ARMS}


def load_inputs(screen, previous):
    screen_plan = read_json(screen / "plan.json")
    previous_plan = read_json(previous / "continuation_plan.json")
    if screen_plan["revision"] != study.REV or previous_plan["revision"] != study.REV:
        raise ValueError("Saved runs must use the same checkpoint revision")
    if previous_plan["caps"] != list(study.CAPS) or previous_plan["seeds"] != list(study.SEEDS):
        raise ValueError("Previous continuations use different caps or seeds")
    if digest(previous / "baselines.jsonl") != previous_plan["baseline_file_sha256"]:
        raise ValueError("Previous prefixes do not match their paired-run plan")
    rows = ex.read_jsonl(screen / "baselines.jsonl")
    cases = {row["index"]: row for row in rows if row["step"]}
    completed = read_json(screen / "completion.json")
    if [r["index"] for r in rows] != screen_plan["question_ids"] or len(cases) != completed["eligible"]:
        raise ValueError("Selected trajectories are incomplete")
    attempts = ex.read_jsonl(screen / "attempts.jsonl")
    first = {}
    for row in attempts:
        if row["step"]:
            first.setdefault(row["index"], row)
    if first.keys() != cases.keys():
        raise ValueError("Selected questions do not match the saved attempts")
    for idx, case in cases.items():
        step = case["step"]
        start, end = step["rhs_start"], step["rhs_end"]
        if (case["baseline_answer"] != case["gold"] or case["selected_attempt"] != first[idx]["attempt"]
                or signature(case) != signature(first[idx]) or not case["baseline"].startswith(step["control_prefix"])
                or step["control_prefix"][start:end] != step["correct_value"]
                or step["edited_prefix"] != step["control_prefix"][:start] + step["false_value"] + step["control_prefix"][end:]):
            raise ValueError(f"Selected trajectory or edit does not match the screening result for question {idx}")
    previous_cases = {row["index"]: row for row in ex.read_jsonl(previous / "baselines.jsonl") if row["step"]}
    previous_records = ex.read_jsonl(previous / "continuations.jsonl")
    previous_keys = {record_key(row): row for row in previous_records}
    if len(previous_keys) != len(previous_records):
        raise ValueError("Previous run has duplicate trial records")
    reusable = {idx for idx, case in cases.items() if idx in previous_cases and case["selected_attempt"] == 1
                and signature(case) == signature(previous_cases[idx]) and trial_keys([idx]) <= previous_keys.keys()}
    reused = []
    for row in previous_records:
        if row["index"] not in reusable:
            continue
        case = cases[row["index"]]
        step = case["step"]
        if (row["gold"] != case["gold"] or row["mode"] != case["mode"] or row["site"] != step["edit_site"]
                or row["expression"] != step["expression"] or row["correct_value"] != step["correct_value"]
                or row["false_value"] != step["false_value"] or set(row["outputs"]) != {str(c) for c in study.CAPS}):
            raise ValueError(f"Saved continuation does not match the verified prefix for question {row['index']}")
        reused.append(dict(row, selected_attempt=case["selected_attempt"], reused=True))
    missing = [idx for idx in cases if idx not in reusable]
    return cases, reused, missing


def write_rows(path, records):
    pending = path.with_suffix(".pending")
    with pending.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(pending, path)


def summarize(cases, records):
    pairs = {(row["index"], row["seed"], row["arm"]): row for row in records}
    by_cap = {}
    for cap in study.CAPS:
        groups = {"all": Counter(), "new_only": Counter(), "reused_only": Counter()}
        for idx, case in cases.items():
            for seed in study.SEEDS:
                control = pairs[idx, seed, "control"]
                injected = pairs[idx, seed, "injected"]
                c, i = control["outputs"][str(cap)], injected["outputs"][str(cap)]
                verdict = "unparsed_pair" if c["answer"] is None or i["answer"] is None else (
                    "same_answer" if c["answer"] == i["answer"] else "changed_answer")
                counts = dict(pairs=1, control_correct_by_parser=int(c["correct"]), injected_correct_by_parser=int(i["correct"]),
                              control_cap_hits=int(c["hit_cap"]), injected_cap_hits=int(i["hit_cap"]))
                counts[verdict] = 1
                groups["all"].update(counts)
                groups["reused_only" if injected["reused"] else "new_only"].update(counts)
        by_cap[str(cap)] = {key:dict(counts) for key, counts in groups.items()}
    return dict(question_count=len(cases), continuations=len(records), reused_continuations=sum(r["reused"] for r in records),
        new_continuations=sum(not r["reused"] for r in records), by_cap=by_cap,
        selected_attempt_counts=dict(Counter(r["selected_attempt"] for r in cases.values())),
        acknowledgment="Read the actual continuation to label explicit acknowledgment. Numeric scoring alone does not determine it.")


def run(args):
    cases, reused, missing = load_inputs(args.screen, args.previous)
    new_keys = trial_keys(missing)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = dict(model=study.MODEL, revision=study.REV, seeds=list(study.SEEDS), caps=list(study.CAPS), batch_size=args.batch_size,
        sampled_max_tokens=max(study.CAPS), sampling=dict(temperature=0.6, top_p=0.95, top_k=0),
        selected_questions=list(cases), new_questions=missing, reused_questions=len(cases)-len(missing),
        expected_new_continuations=len(new_keys), existing_continuations=len(reused),
        input_sha256={str(p):digest(p) for p in (args.screen/"plan.json", args.screen/"baselines.jsonl", args.screen/"attempts.jsonl",
            args.previous/"continuation_plan.json", args.previous/"baselines.jsonl", args.previous/"continuations.jsonl")},
        code_sha256={p.name:digest(p) for p in (Path(__file__), Path(study.__file__), Path(ex.__file__))})
    if (output/"plan.json").exists() and read_json(output/"plan.json") != plan:
        raise ValueError("Resume requires the same selected cases, settings, and source records")
    save_json(output/"plan.json", plan)
    print(f"{len(cases)} eligible questions. {len(reused)} continuations reused, {len(new_keys)} to generate.", flush=True)
    if args.prepare_only or (output/"completion.json").exists():
        return
    backend = ex.HFBackend(SimpleNamespace(model=study.MODEL, revision=study.REV, profile="adaptthink",
        tokenizer=None, tokenizer_revision=study.REV, temperature=0.6, top_p=0.95, top_k=0, allow_cpu=False))
    if backend.model.config._commit_hash != study.REV:
        raise ValueError("Loaded checkpoint revision differs from the matched runs")
    cache = output/"batches"
    cache.mkdir(exist_ok=True)
    new_records = []
    for seed in study.SEEDS:
        for start in range(0, len(missing), args.batch_size):
            indices = missing[start:start+args.batch_size]
            for arm, prefix in ARMS.items():
                batch_file = cache/f"s{seed}_b{start//args.batch_size+1:03d}_{arm}.json"
                if batch_file.exists():
                    batch = read_json(batch_file)
                    if [record_key(r) for r in batch] != [(idx, seed, arm) for idx in indices]:
                        raise ValueError(f"Interrupted batch does not match the plan: {batch_file}")
                else:
                    prompts = [backend.prompt(cases[idx]["question"]) + cases[idx]["step"][prefix] for idx in indices]
                    sampled = study.generate_batch(backend, prompts, seed, max(study.CAPS))
                    batch = []
                    for idx, (ids, stopped) in zip(indices, sampled, strict=True):
                        case = cases[idx]
                        step = case["step"]
                        outputs = {}
                        for cap in study.CAPS:
                            text, ended = study.decode(backend, ids, stopped, cap)
                            answer = study.parsed(text, step["edit_site"] == "thinking")
                            outputs[str(cap)] = dict(text=text, answer=answer, correct=answer==case["gold"],
                                                     hit_cap=not ended, tokens=min(cap,len(ids)))
                        batch.append(dict(index=idx, seed=seed, arm=arm, selected_attempt=case["selected_attempt"],
                            mode=case["mode"], site=step["edit_site"], expression=step["expression"], correct_value=step["correct_value"],
                            false_value=step["false_value"], gold=case["gold"], outputs=outputs, batch_indices=indices,
                            source_run="retry300_pairs", reused=False))
                    save_json(batch_file, batch)
                new_records.extend(batch)
                save_json(output/"progress.json", dict(new_saved=len(new_records), new_expected=len(new_keys), reused=len(reused)))
                print(f"Saved {len(new_records)}/{len(new_keys)} new continuations.", flush=True)
    if len(new_records) != len(new_keys) or {record_key(row) for row in new_records} != new_keys:
        raise ValueError("Completed experiment does not match the paired trial plan")
    records = reused + new_records
    if len(records) != len(trial_keys(cases)) or {record_key(r) for r in records} != trial_keys(cases):
        raise ValueError("Combined experiment has missing or duplicate control/injection results")
    write_rows(output/"continuations.jsonl", records)
    write_rows(output/"injected_review.jsonl",
        (dict(index=r["index"], seed=r["seed"], selected_attempt=r["selected_attempt"], site=r["site"],
              correct_value=r["correct_value"], injected_value=r["false_value"], gold=r["gold"],
              answer=r["outputs"][str(max(study.CAPS))]["answer"], acknowledgment=None, evidence=None,
              continuation=r["outputs"][str(max(study.CAPS))]["text"]) for r in records if r["arm"] == "injected"))
    summary = summarize(cases, records)
    save_json(output/"completion.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least one")
    run(args)
