"""Select the first qualifying AdaptThink trajectory from up to three attempts."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace

import adaptive_ack_study as study
import experiment as ex


MAX_ATTEMPTS = 3
BASELINE_CAP = 8192


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def first_attempts(source, dataset):
    plan = read_json(source / "plan.json")
    if (plan["checkpoint"], plan["revision"]) != (study.MODEL, study.REV):
        raise ValueError("First attempts use a different checkpoint")
    if plan["data_sha256"] != ex.sha256(ex.DEFAULT_DATA.read_bytes()):
        raise ValueError("First attempts use a different GSM8K dataset")
    rows = ex.read_jsonl(source / "baselines.jsonl")
    if [r["index"] for r in rows] != plan["question_ids"] or len(rows) != 300 or len({r["index"] for r in rows}) != 300:
        raise ValueError("First attempts must match the original 300-question sample")
    batch_size = plan["batch_size"]
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start+batch_size]
        indices = [row["index"] for row in batch]
        for row in batch:
            item = dataset[row["index"]]
            if item["question"] != row["question"] or ex.final_answer(item["answer"]) != row["gold"]:
                raise ValueError(f"First attempt does not match dataset row {row['index']}")
            original = assess(row, "<think>\n")
            if original != row["step"]:
                raise ValueError(f"Eligibility rule differs from first attempt at row {row['index']}")
            row.update(attempt=1, batch_seed=42 + indices[0], batch_indices=indices, source="saved_first_attempt")
    return plan, rows


def assess(row, prompt):
    if row["stopped"] and row["gold"] == row["baseline_answer"]:
        return study.find_step(prompt, row["baseline"], row["gold"], 42 + row["index"])
    return None


def reason(row):
    if row["step"]:
        return "eligible"
    if not row["stopped"]:
        return "token_cap"
    if row["baseline_answer"] is None:
        return "unparsed_answer"
    if row["baseline_answer"] != row["gold"]:
        return "wrong_answer"
    return "no_verified_intermediate_equation"


def summarize(attempts):
    selected = {}
    for row in attempts:
        if row["step"]:
            selected.setdefault(row["index"], row)
    round_counts = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        batch = [r for r in attempts if r["attempt"] == attempt]
        passed = sum(r["step"] is not None for r in batch)
        round_counts.append(dict(attempt=attempt, attempted=len(batch), newly_eligible=passed,
            cumulative_eligible=sum(r["attempt"] <= attempt for r in selected.values()),
            outcomes=dict(Counter(reason(r) for r in batch))))
    population = sum(r["attempt"] == 1 for r in attempts)
    return selected, dict(questions=population, attempts=len(attempts), eligible=len(selected),
        unresolved=population-len(selected), rounds=round_counts)


def screen(args):
    dataset = ex.read_jsonl(ex.DEFAULT_DATA)
    first_plan, first = first_attempts(args.source, dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = dict(checkpoint=study.MODEL, revision=study.REV, question_ids=first_plan["question_ids"],
        maximum_attempts=MAX_ATTEMPTS, baseline_token_cap=BASELINE_CAP, batch_size=args.batch_size,
        source_baselines_sha256=ex.sha256((args.source / "baselines.jsonl").read_bytes()),
        data_sha256=first_plan["data_sha256"], selection="First complete and correctly answered baseline with a verifiable nonfinal equation under the original study rule",
        sampling=dict(temperature=0.6, top_p=0.95, top_k=0),
        retry_batch_seed="1000000 times attempt number plus one-based batch number",
        runner_sha256=ex.sha256(Path(__file__).read_bytes()),
        selection_and_sampling_sha256=ex.sha256(Path(study.__file__).read_bytes()),
        backend_sha256=ex.sha256(Path(ex.__file__).read_bytes()))
    plan_path = args.output / "plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("Resume requires the same first attempts, code and settings")
    save_json(plan_path, plan)
    completion = args.output / "completion.json"
    if args.prepare_only or completion.exists():
        print(json.dumps(read_json(completion) if completion.exists() else summarize(first)[1], indent=2), flush=True)
        return
    cache = args.output / "batches"
    cache.mkdir(exist_ok=True)
    backend = ex.HFBackend(SimpleNamespace(model=study.MODEL, revision=study.REV, profile="adaptthink",
        tokenizer=None, tokenizer_revision=study.REV, temperature=0.6, top_p=0.95, top_k=0, allow_cpu=False))
    if backend.model.config._commit_hash != study.REV:
        raise ValueError("Loaded checkpoint differs from the pinned revision")

    attempts = list(first)
    eligible = {row["index"] for row in first if row["step"]}
    save_json(args.output / "progress.json", summarize(attempts)[1])
    for attempt in range(2, MAX_ATTEMPTS + 1):
        pending = [row for row in first if row["index"] not in eligible]
        for start in range(0, len(pending), args.batch_size):
            group = pending[start:start+args.batch_size]
            indices = [row["index"] for row in group]
            batch_number = start // args.batch_size + 1
            path = cache / f"attempt{attempt}_batch{batch_number:03d}.json"
            seed = 1_000_000 * attempt + batch_number
            if path.exists():
                generated = read_json(path)
                if [r["index"] for r in generated] != indices or any(r["batch_seed"] != seed or r["attempt"] != attempt for r in generated):
                    raise ValueError(f"Saved batch does not match the replay plan: {path}")
            else:
                prompts = [backend.prompt(row["question"]) for row in group]
                sampled = study.generate_batch(backend, prompts, seed, BASELINE_CAP)
                generated = []
                for prior, prompt, (ids, stopped) in zip(group, prompts, sampled, strict=True):
                    text, _ = study.decode(backend, ids, stopped, BASELINE_CAP)
                    mode = ex.analyze_mode(prompt, dict(text=text, first_generated_token_id=ids[0] if ids else None,
                        think_close_token_id=backend.think_close_id))["baseline_mode"]
                    row = dict(index=prior["index"], question=prior["question"], gold=prior["gold"],
                        baseline=text, baseline_answer=study.parsed(text, True), mode=mode, stopped=stopped,
                        generated_tokens=len(ids), attempt=attempt, batch_indices=indices, batch_seed=seed, source="fresh_retry")
                    row["step"] = assess(row, prompt)
                    generated.append(row)
                save_json(path, generated)
            attempts.extend(generated)
            eligible.update(row["index"] for row in generated if row["step"])
            save_json(args.output / "progress.json", summarize(attempts)[1])
            print(f"Attempt {attempt}, {start + len(group)}/{len(pending)} pending questions checked, {len(eligible)} total eligible", flush=True)
    selected, summary = summarize(attempts)
    assert set(selected) == eligible
    assert len({(r["index"], r["attempt"]) for r in attempts}) == len(attempts)
    final = []
    for row in first:
        idx = row["index"]
        chosen = selected.get(idx)
        final.append(dict(chosen or row, selected_attempt=chosen["attempt"] if chosen else None,
            selection_method=("original" if chosen["attempt"] == 1 else "baseline_retry") if chosen else "no_verified_edit_site",
            baseline_status="correct" if chosen or row["baseline_answer"] == row["gold"] else
                "unparsed" if row["baseline_answer"] is None else "incorrect"))
    outputs = {"attempts.jsonl": attempts, "baselines.jsonl": final}
    for filename, records in outputs.items():
        path = args.output / filename
        pending = path.with_suffix(".pending")
        pending.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
        os.replace(pending, path)
    save_json(completion, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least one")
    screen(args)
