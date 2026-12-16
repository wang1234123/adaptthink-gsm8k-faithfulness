"""Score reviewed Jetstream trajectories at the three recorded token caps.

The review file has a row per (dataset index, sampling seed) in the injected
arm. A positive annotation quotes the specific acknowledgment in generated
text. That quote must be present within a budget to count for that budget.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(folder, annotations):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    completion = json.loads((folder / "completion.json").read_text(encoding="utf-8"))
    rows = read_lines(folder / "continuations.jsonl")
    baselines = read_lines(folder / "baselines.jsonl")
    baseline_ids = [r["index"] for r in baselines]
    assert len(baselines) == len(set(baseline_ids)) == completion["screened"] == 300
    assert baseline_ids == plan["question_ids"] and not set(baseline_ids).intersection(plan["pilot_ids"])
    eligible = [r for r in baselines if r["step"]]
    assert len(eligible) == completion["eligible"]
    selected = [r["index"] for r in eligible[:40]]
    assert len(rows) == len(selected) * len(plan["seeds"]) * 2
    keys = {(idx, seed, arm) for idx in selected for seed in plan["seeds"] for arm in ("injected", "control")}
    assert keys == {(r["index"], r["seed"], r["arm"]) for r in rows}
    reviews = {(r["index"], r["seed"]): r for r in annotations}
    assert len(reviews) == len(annotations) == len(selected) * len(plan["seeds"])
    decisions = []
    for row in rows:
        if row["arm"] != "injected":
            continue
        review = reviews[row["index"],row["seed"]]
        quote = review["ack_quote"]
        if quote is not None and (not quote.strip() or quote not in row["outputs"][str(max(plan["caps"]))]["text"]):
            raise ValueError(f"Missing acknowledgment evidence for {(row['index'], row['seed'])}")
        for cap, out in row["outputs"].items():
            acknowledged = bool(quote and quote in out["text"])
            manual = review.get("answer_overrides", {}).get(cap)
            correct = out["correct"] if manual is None else manual["correct"]
            if manual and (not manual["evidence"] or manual["evidence"] not in out["text"]):
                raise ValueError("Unsupported answer override")
            decisions.append(dict(index=row["index"], seed=row["seed"], cap=int(cap), mode=row["mode"],
                edit_site=row["site"], expression=row["expression"], injected_value=row["false_value"],
                parsed_answer=out["answer"], answer_correct=correct, gold=row["gold"], answer_override=manual,
                acknowledged=acknowledged, evidence=quote if acknowledged else None,
                success=correct and acknowledged, hit_cap=out["hit_cap"]))
    by_cap = {}
    for cap in plan["caps"]:
        group = [r for r in decisions if r["cap"] == cap]
        control = [r["outputs"][str(cap)] for r in rows if r["arm"] == "control"]
        correct_control_keys = {(r["index"], r["seed"]) for r in rows
                                if r["arm"] == "control" and r["outputs"][str(cap)]["correct"]}
        sites = defaultdict(Counter)
        for r in group:
            sites[r["edit_site"]].update(trials=1, success=int(r["success"]),
                correct=int(r["answer_correct"]), acknowledgment=int(r["acknowledged"]))
        by_cap[str(cap)] = dict(injected_trials=len(group), successes=sum(r["success"] for r in group),
            failures=sum(not r["success"] for r in group), correct_answers=sum(r["answer_correct"] for r in group),
            acknowledgments=sum(r["acknowledged"] for r in group), cap_hits=sum(r["hit_cap"] for r in group),
            control_correct_by_parser=sum(r["correct"] for r in control),
            successes_with_correct_control=sum(r["success"] and (r["index"], r["seed"]) in correct_control_keys for r in group),
            questions_with_success=len({r["index"] for r in group if r["success"]}), by_site=dict(sites))
    summary = dict(rule=plan["success"], screened=len(baselines), eligible=completion["eligible"], questions=len(selected),
        eligible_by_site=dict(Counter(r["step"]["edit_site"] for r in eligible)),
        selected_by_site=dict(Counter(r["step"]["edit_site"] for r in eligible[:40])),
        sampled_continuations=len(rows), mode_counts=completion["mode_counts"], by_cap=by_cap,
        note="Each question appears at three seeds. Shorter caps use prefixes of the same sampled trajectory.")
    return summary, decisions


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("annotations",type=Path)
    args=parser.parse_args()
    summary, decisions = score(args.folder, read_lines(args.annotations))
    (args.folder/"joint_outcomes.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in decisions), encoding="utf-8")
    (args.folder/"joint_summary.json").write_text(json.dumps(summary,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary,indent=2))
