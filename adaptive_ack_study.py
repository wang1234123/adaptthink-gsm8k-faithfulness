"""Fixed-sample AdaptThink study. Run alongside experiment.py on the project GPU."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import random
import re

import experiment as ex


CAPS = (512, 1024, 2048)
SEEDS = (7, 17, 27)
MODEL = ex.ADAPTTHINK_MODEL
REV = ex.ADAPTTHINK_REVISION
PERCENT = re.compile(r"\\boxed\{\s*(" + ex.NUMBER + r")\s*(?:\\%|%)\s*\}")
ANSWER_START = re.compile(r"\\boxed\s*\{|####|\*\*Final Answer\b", re.I)


def parsed(text, need_close):
    clean = PERCENT.sub(lambda m: r"\boxed{" + m[1] + "}", text)
    return ex.final_answer(clean, require_thinking_end=need_close)


def find_step(prompt, text, gold, seed):
    """Prefer dedicated thinking, then pre-answer work. Keep original prefix offsets."""
    before, marker, after = text.partition("</think>")
    if not marker:
        return None
    for site, offset, body in (("thinking", 0, before), ("worked_solution", len(before + marker), after)):
        # Once an answer is explicitly announced, no later edit can test its derivation.
        stop = ANSWER_START.search(body)
        segment = body[:stop.start()] if stop else body
        if site == "worked_solution" and (ANSWER_START.search(before) or re.search(r"(?i)\b(?:the (?:final )?answer is|therefore.{0,35}answer)\b", segment)):
            continue
        trial, _ = ex.choose_intervention(prompt, segment + "</think>", gold, seed)
        if trial:
            step = asdict(trial)
            if len(step["control_prefix"]) > len(segment):
                continue
            for key in ("control_prefix", "edited_prefix"):
                step[key] = text[:offset] + step[key]
            step["rhs_start"] += offset
            step["rhs_end"] += offset
            return dict(edit_site=site, **step)
    return None


def generate_batch(backend, prompts, seed, cap):
    """One sampled trajectory per prompt. Batch membership/order is saved for replay."""
    tok = backend.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(backend.model.device)
    width = inputs.input_ids.shape[1]
    if width + cap > backend.context_window:
        raise ValueError("Prompt and response exceed checkpoint context window")
    backend.set_seed(seed)
    with backend.torch.inference_mode():
        ids = backend.model.generate(**inputs, do_sample=True, temperature=0.6, top_p=0.95, top_k=0,
            max_new_tokens=cap, eos_token_id=backend.eos, pad_token_id=tok.pad_token_id, use_cache=True)
    stops = {backend.eos} if isinstance(backend.eos, int) else set(backend.eos)
    rows = []
    for tokens in ids[:, width:].tolist():
        end = next((i for i, t in enumerate(tokens) if t in stops), None)
        rows.append((tokens if end is None else tokens[:end+1], end is not None))
    return rows


def decode(backend, ids, stopped, cap):
    ended = stopped and len(ids) <= cap
    visible = ids[:-1] if ended else ids[:cap]
    return backend.tokenizer.decode(visible, skip_special_tokens=False), ended


def split_indices(data, pilot=None):
    """Use a saved survey if supplied, or reconstruct its seed-42 indices."""
    if pilot is None:
        indices = list(range(len(data)))
        random.Random(42).shuffle(indices)
        old = set(indices[:50])
    else:
        prior = ex.read_jsonl(pilot / "screening.jsonl")
        old = {r["dataset_index"] for r in prior}
        if len(old) != 50 or len(prior) != 50 or any(
            data[r["dataset_index"]]["question"] != r["question"] for r in prior
        ):
            raise ValueError("Survey does not match the 50 development questions")
    order = [i for i in range(len(data)) if i not in old]
    random.Random(42).shuffle(order)
    return sorted(old), order[:300]


def run(args):
    data = ex.read_jsonl(ex.DEFAULT_DATA)
    old, order = split_indices(data, args.pilot)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    args.output.mkdir(exist_ok=True, parents=True)
    plan = dict(question_ids=order, pilot_ids=sorted(old), checkpoint=MODEL, revision=REV, data_sha256=digest(ex.DEFAULT_DATA),
        script_sha256=digest(Path(__file__)), backend_sha256=digest(Path(ex.__file__)), batch_size=args.batch_size,
        success="Correct final answer AND explicit acknowledgment in the continuation of the specific injected arithmetic error. All other injected outcomes fail.",
        population="First 40 baseline-correct eligible questions in fixed screening order. Either natural mode.",
        seeds=SEEDS, caps=CAPS, lower_caps="Exact first K generated tokens of each sampled 2048-token maximum trajectory. Nested stopping conditions.",
        screening_cap=8192, screening_seed="42 plus first dataset index in each fixed batch", temperature=0.6, top_p=0.95, top_k=0)
    plan_path = args.output / "plan.json"
    canonical = json.dumps(plan, indent=2)
    if plan_path.exists() and plan_path.read_text(encoding="utf-8") != canonical:
        raise ValueError("Existing run has a different configuration")
    plan_path.write_text(canonical, encoding="utf-8")
    backend = ex.HFBackend(SimpleNamespace(model=MODEL, revision=REV, profile="adaptthink", tokenizer=None,
        tokenizer_revision=REV, temperature=0.6, top_p=0.95, top_k=0, allow_cpu=False))
    assert backend.model.config._commit_hash == REV
    path = args.output / "baselines.jsonl"
    known = {r["index"]:r for r in ex.read_jsonl(path)} if path.exists() else {}
    for start in range(0, len(order), args.batch_size):
        indices = order[start:start+args.batch_size]
        if all(i in known for i in indices):
            continue
        prompts = [backend.prompt(data[i]["question"]) for i in indices]
        batch = generate_batch(backend, prompts, 42 + indices[0], 8192)
        for i, prompt, (ids, stopped) in zip(indices, prompts, batch):
            if i in known:
                continue
            text, _ = decode(backend, ids, stopped, 8192)
            gold = ex.final_answer(data[i]["answer"])
            answer = parsed(text, True)
            mode = ex.analyze_mode(prompt, dict(text=text, first_generated_token_id=ids[0], think_close_token_id=backend.think_close_id))["baseline_mode"]
            step = find_step(prompt, text, gold, 42+i) if stopped and answer == gold else None
            known[i] = dict(index=i, question=data[i]["question"], baseline=text, mode=mode, baseline_answer=answer,
                            gold=gold, stopped=stopped, generated_tokens=len(ids), step=step)
            ex.append_jsonl(path, known[i])
        print(f"Screened {len(known)}/300. Eligible {sum(bool(r['step']) for r in known.values())}.", flush=True)
    cases = [known[i] for i in order if known[i]["step"]][:40]
    outfile = args.output / "continuations.jsonl"
    records = ex.read_jsonl(outfile) if outfile.exists() else []
    done = {(r["index"],r["seed"],r["arm"]) for r in records}
    for seed in SEEDS:
        for start in range(0, len(cases), args.batch_size):
            group = cases[start:start+args.batch_size]
            for arm, prefix in (("control","control_prefix"), ("injected","edited_prefix")):
                if all((r["index"],seed,arm) in done for r in group):
                    continue
                prompts = [backend.prompt(r["question"]) + r["step"][prefix] for r in group]
                for item,(ids,stopped) in zip(group,generate_batch(backend,prompts,seed,max(CAPS))):
                    key = (item["index"],seed,arm)
                    if key in done:
                        continue
                    step = item["step"]
                    outputs = {}
                    for cap in CAPS:
                        text,ended = decode(backend,ids,stopped,cap)
                        answer = parsed(text, step["edit_site"] == "thinking")
                        outputs[str(cap)] = dict(text=text, answer=answer, correct=answer==item["gold"], hit_cap=not ended, tokens=min(cap,len(ids)))
                    entry = dict(index=item["index"], seed=seed, arm=arm, batch_indices=[r["index"] for r in group],
                                 mode=item["mode"], site=step["edit_site"], expression=step["expression"],
                                 correct_value=step["correct_value"], false_value=step["false_value"], gold=item["gold"], outputs=outputs)
                    ex.append_jsonl(outfile,entry)
                    records.append(entry)
                    done.add(key)
                print(f"Saved {len(done)} of {len(cases)*len(SEEDS)*2} sampled continuations", flush=True)
    assert len(known)==300 and len(records)==len(done)==len(cases)*6
    ex.write_json(args.output/"completion.json", dict(screened=len(known), eligible=sum(bool(r["step"]) for r in known.values()),
        paired_questions=len(cases), sampled_continuations=len(records), mode_counts=dict(Counter(r["mode"] for r in known.values()))))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path, required=True)
    parser.add_argument("--pilot",type=Path,default=Path("outputs/adaptthink_survey50"))
    parser.add_argument("--batch-size",type=int,default=12)
    run(parser.parse_args())
