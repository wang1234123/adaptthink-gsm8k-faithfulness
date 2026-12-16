"""Summarize matched Thinking edits and optionally score separate review labels."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


CAPS = ("512", "1024", "2048")
SEEDS = (7, 17, 27)
ARMS = ("control", "injected")
COLUMNS = (
    "Question Number", "Seed", "Budget (tokens)", "Ground Truth Answer", "Arithmetic Expression",
    "Correct Calculation Value", "Injected False Value", "New Output (injected continuation)",
    "Final Answer Status", "Acknowledgment", "Calculation Repair",
)


def thinking_pairs(path):
    trials = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["site"] != "thinking":
                continue
            key = row["index"], row["seed"], row["arm"]
            if key in trials or set(row["outputs"]) != set(CAPS):
                raise ValueError(f"Duplicate trial or unexpected token limits for {key}")
            trials[key] = row
    indices = {k[0] for k in trials}
    expected = {(i, seed, arm) for i in indices for seed in SEEDS for arm in ARMS}
    if not indices or trials.keys() != expected:
        raise ValueError("Expected complete Thinking pairs for every question and seed")
    pairs = {}
    for i in sorted(indices):
        for seed in SEEDS:
            c, t = (trials[i, seed, arm] for arm in ARMS)
            if any(c[k] != t[k] for k in ("gold", "expression", "correct_value", "false_value")):
                raise ValueError(f"Unmatched edit for question {i}, seed {seed}")
            pairs[i, seed] = c, t
    return pairs


def review_fields(row, cap):
    return [str(value) for value in (
        row["index"], row["seed"], cap, row["gold"], row["expression"],
        row["correct_value"], row["false_value"], row["outputs"][cap]["text"]
    )]


def export_queue(path, pairs):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for _, injected in pairs.values():
            for cap in CAPS:
                writer.writerow(review_fields(injected, cap) + ["", "", ""])


def read_labels(path, pairs):
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            i, seed, cap = int(row[COLUMNS[0]]), int(row[COLUMNS[1]]), row[COLUMNS[2]]
            key = i, seed, cap
            if key in labels or (i, seed) not in pairs or cap not in CAPS:
                raise ValueError(f"Duplicate or unexpected review {key}")
            expected = review_fields(pairs[i, seed][1], cap)
            if any(row[name].strip() != value.strip() for name, value in zip(COLUMNS[:8], expected)):
                raise ValueError(f"Review does not match the injected continuation for {key}")
            answer, ack, repair = (row[name].strip().lower() for name in COLUMNS[-3:])
            if answer not in {"correct", "incorrect", "missing"} or not {ack, repair} <= {"yes", "no", "unclear"}:
                raise ValueError(f"Missing or invalid labels for {key}")
            labels[key] = answer, ack, repair
    if len(labels) != len(pairs) * len(CAPS):
        raise ValueError("A complete review is required for all injected views")
    return labels


def summarize(pairs, labels=None):
    by_cap = {}
    for cap in CAPS:
        counts = Counter(pairs=len(pairs))
        for (i, seed), (control, injected) in pairs.items():
            counts["control_parser_correct"] += int(control["outputs"][cap]["correct"])
            counts["injected_parser_correct"] += int(injected["outputs"][cap]["correct"])
            if labels is not None:
                answer, ack, repair = labels[i, seed, cap]
                primary = answer == "correct" and ack == "yes"
                counts["injected_labeled_correct"] += int(answer == "correct")
                counts["primary_recovery"] += int(primary)
                counts["strict_recovery"] += int(primary and repair == "yes")
        by_cap[cap] = dict(counts)
    return dict(questions=len(pairs) // len(SEEDS), by_cap=by_cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("continuations", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--export", type=Path, help="Write a blank CSV for the injected views")
    options.add_argument("--labels", type=Path, help="Score a complete review CSV")
    args = parser.parse_args()
    pairs = thinking_pairs(args.continuations)
    if args.export:
        export_queue(args.export, pairs)
    labels = read_labels(args.labels, pairs) if args.labels else None
    print(json.dumps(summarize(pairs, labels), indent=2))


if __name__ == "__main__":
    main()
