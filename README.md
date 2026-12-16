# Probing Faithfulness in Adaptive Reasoning via Chain-of-Thought Interventions

Can a model reach the right answer after an arithmetic error in its own reasoning? When it does, does it acknowledge the error and show the correction?

This CS 562 project tests [AdaptThink](https://github.com/THU-KEG/AdaptThink) on [GSM8K](https://github.com/openai/grade-school-math). We change one intermediate result in a generated solution, keep the rest of the prefix fixed, and compare two continuations sampled with the same seed.

| Control prefix | Injected prefix |
| --- | --- |
| `4 × 40 = 160` | `4 × 40 = 162` |

The model chooses its reasoning mode before the edit. The primary analysis covers edits inside the generated Thinking phase. It distinguishes final-answer accuracy, acknowledgment of the specific error, and visible arithmetic repair.

## Quick start

Use Python 3.12. Run commands from the repository root. The tests require only the standard library and include a simulated end-to-end study.

```bash
python -m unittest discover -s tests
```

Download the official test split once, validate its checksum and split, and try three edits on reference solutions. These commands do not load a model.

```bash
python experiment.py download
python run_study.py --plan-only
python experiment.py demo --items 3
```

The demo writes `outputs/parsing_demo.json`. Keep this parser check separate from model results.

## Run the experiment on a GPU

The original Linux environment used an A100 40 GB GPU, Python 3.12.3, PyTorch 2.11.0+cu128, Transformers 4.57.6 and Accelerate 1.15.0. The dependency file allows compatible versions. Select the PyTorch build and GPU appropriate for your environment.

```bash
python3 jetstream.py setup --torch-index-url https://download.pytorch.org/whl/cu128
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
python jetstream.py check --gpu 0
python run_study.py --run --output outputs/study
```

This starts the full study and downloads the pinned [AdaptThink checkpoint](https://huggingface.co/THU-KEG/AdaptThink-1.5B-delta0.05/tree/663ced267869ec671d781c47cabf865fe9c2b2a5) on first use. It requires the data download above. Run it in a persistent terminal session. Repeat the same command to reuse completed stages and saved batches. Use a fresh output directory if you change the code or settings.

## Analyze the Thinking cohort

```bash
RUN=outputs/study/gsm8k_full_holdout_v1
python analysis/summarize.py "$RUN/continuations.jsonl" --export "$RUN/review.csv"
```

The command checks the matched pairs, prints parser counts and exports a blank review sheet. Fill the three label columns following the [scoring guide](docs/protocol.md#review-labels). Save the completed sheet as `review_completed.csv` and run the following command.

```bash
python analysis/summarize.py "$RUN/continuations.jsonl" --labels "$RUN/review_completed.csv"
```

The repository contains code and tests. The dataset, weights, generated responses and team review files stay outside version control. New samples and review decisions can change the counts. See the [study protocol](docs/protocol.md) for the original sample, interpretation and file map.
