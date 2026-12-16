"""Verify the completed retry-cohort experiment and carry forward prior review evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(root):
    run = root / "retry300_pairs"
    source = root / "adaptthink_retry300"
    completion = json.loads((run / "completion.json").read_text(encoding="utf-8"))
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    selected = {row["index"]: row for row in read_rows(source / "baselines.jsonl") if row["step"]}
    records = read_rows(run / "continuations.jsonl")
    by_key = {(r["index"], r["seed"], r["arm"]): r for r in records}
    expected = {(idx, seed, arm) for idx in selected for seed in plan["seeds"] for arm in ("control", "injected")}
    assert list(selected) == plan["selected_questions"]
    assert by_key.keys() == expected and len(records) == len(expected) == completion["continuations"]
    new = {r["index"] for r in records if not r["reused"]}
    assert new == set(plan["new_questions"])
    assert len([r for r in records if not r["reused"]]) == plan["expected_new_continuations"]
    assert all(r["reused"] == (r["index"] not in new) for r in records)
    for row in records:
        case = selected[row["index"]]
        step = case["step"]
        assert row["selected_attempt"] == case["selected_attempt"]
        assert (row["gold"], row["site"], row["correct_value"], row["false_value"]) == (
            case["gold"], step["edit_site"], step["correct_value"], step["false_value"])
        assert set(row["outputs"]) == set(map(str,plan["caps"]))

    pilot = root / "ack300_v1"
    old = {(r["index"],r["seed"]):r for r in read_rows(pilot/"ack_review.jsonl")}
    evidence = {}
    for key, annotation in old.items():
        record = by_key[(*key,"injected")]
        assert record["reused"] and record["source_run"] == "ack300_v1"
        quote = annotation["ack_quote"]
        if quote:
            assert quote in record["outputs"][str(max(plan["caps"]))]["text"]
        evidence[key] = annotation
    lookup = read_rows(run / "injected_review.jsonl")
    assert len(lookup) == len(expected)//2
    assert {(r["index"],r["seed"]) for r in lookup} == {(k[0],k[1]) for k in expected}
    for row in lookup:
        known = evidence.get((row["index"],row["seed"]))
        row["review_status"] = "previously_reviewed" if known else "pending"
        row["acknowledgment"] = bool(known["ack_quote"]) if known else None
        row["evidence"] = known["ack_quote"] if known else None
        if known and known.get("answer_overrides"):
            row["previous_answer_overrides"] = known["answer_overrides"]
    write_rows(run/"review_with_prior_labels.jsonl", lookup)

    paired_transitions = {}
    for cap in plan["caps"]:
        counts = Counter()
        for idx in selected:
            for seed in plan["seeds"]:
                c = by_key[idx,seed,"control"]["outputs"][str(cap)]
                i = by_key[idx,seed,"injected"]["outputs"][str(cap)]
                if c["answer"] is None or i["answer"] is None:
                    counts["at_least_one_unparsed"] += 1
                    continue
                before = "correct" if c["correct"] else "incorrect"
                after = "correct" if i["correct"] else "incorrect"
                counts[f"{before}_to_{after}"] += 1
        paired_transitions[str(cap)] = dict(counts)
    summary = dict(verified=True, selected_questions=len(selected), new_questions=len(new), reused_questions=len(selected)-len(new),
        continuations=len(records), paired_final_answer_transitions=paired_transitions,
        review_counts=dict(Counter(r["review_status"] for r in lookup)))
    (run/"verified_results.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Study directory containing the reviewed pilot")
    main(parser.parse_args().root)
