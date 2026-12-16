"""Run the staged GSM8K study from the official test split, without private pilot files."""

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import adaptive_ack_study as study
import adaptive_faithfulness as expanded
import adaptive_full_holdout as holdout
import adaptive_retry_pairs as pairs
import adaptive_retry_screen as retry
import experiment as ex


DATA_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def make_plan():
    if not ex.DEFAULT_DATA.is_file():
        raise FileNotFoundError("First run python experiment.py download")
    if pairs.digest(ex.DEFAULT_DATA) != DATA_SHA256:
        raise ValueError("GSM8K test file differs from the study. Check the source and line endings.")
    data = ex.read_jsonl(ex.DEFAULT_DATA)
    development, initial = study.split_indices(data)
    remaining = set(range(len(data))) - set(development) - set(initial)
    if (len(development), len(initial), len(remaining)) != (50, 300, 969):
        raise ValueError("Unexpected screening split")
    sources = [Path(m.__file__) for m in (ex, study, expanded, retry, pairs, holdout)] + [Path(__file__)]
    return dict(
        model=study.MODEL, revision=study.REV, data_sha256=DATA_SHA256,
        development=development, initial=initial, remaining=len(remaining),
        batch_size=12, expansion_batch_size=24, seeds=list(study.SEEDS), caps=list(study.CAPS),
        code_sha256={p.name: pairs.digest(p) for p in sources},
    )


def run(root, plan):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "study.json"
    if manifest.exists():
        if retry.read_json(manifest) != plan:
            raise ValueError("Run settings or code changed. Use a fresh output directory.")
    elif any(root.iterdir()):
        raise ValueError("Use an empty directory for a new study.")
    else:
        retry.save_json(manifest, plan)

    initial = root / "ack300_v1"
    coverage = root / "faithfulness300"
    screen = root / "adaptthink_retry300"
    matched = root / "retry300_pairs"
    final = root / "gsm8k_full_holdout_v1"
    size = plan["batch_size"]

    def stage(folder, function, *args):
        if (folder / "completion.json").is_file():
            print(f"Already completed {folder.name}", flush=True)
            return
        print(f"Starting {folder.name}", flush=True)
        function(*args)
        gc.collect()  # release model references before loading the next stage
        if not (folder / "completion.json").is_file():
            raise RuntimeError(f"Incomplete stage {folder.name}")

    stage(initial, study.run, SimpleNamespace(pilot=None, output=initial, batch_size=size))
    # This historical side study supplies reusable pairs only when the prefixes match.
    if not (coverage / "baselines.jsonl").exists():
        expanded.prepare(initial, coverage)
    stage(coverage, expanded.run, initial, coverage, size)
    stage(screen, retry.screen, SimpleNamespace(
        source=initial, output=screen, batch_size=size, prepare_only=False))
    stage(matched, pairs.run, SimpleNamespace(
        screen=screen, previous=coverage, output=matched, batch_size=size, prepare_only=False))
    stage(final, holdout.run, SimpleNamespace(
        root=root, output=final, batch_size=plan["expansion_batch_size"], prepare_only=False))
    print(f"Combined results in {final / 'continuations.jsonl'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/study"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true", help="Validate the test split without inference")
    mode.add_argument("--run", action="store_true", help="Start or resume all GPU stages")
    args = parser.parse_args()
    try:
        plan = make_plan()
        print(json.dumps(dict(model=plan["model"], development=len(plan["development"]),
                              initial=len(plan["initial"]), remaining=plan["remaining"],
                              seeds=plan["seeds"], caps=plan["caps"]), indent=2))
        if args.run:
            run(args.output, plan)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
