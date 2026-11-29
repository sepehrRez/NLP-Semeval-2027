# Experiments: SemEval-2027 Task 2 (DiCo-NLI), Track 1

The code and results behind our CSCI 5832 paper, [`starter_kit/paper/main.tex`](../starter_kit/paper/main.tex). We fine-tune four pretrained encoders on Track 1 (English) and test two ways of making a model's answers for a pair and its swapped version agree:

- a consistency loss during training;
- swap-and-average at prediction time.

[`paper_notes.md`](paper_notes.md) explains every result in plain words.

## Who wrote what

- **The task organizers:**
  - the data, in [`final_data/`](../final_data/);
  - the official scorer, in [`evaluation_functions/`](../evaluation_functions/), which we use unchanged;
  - the training code in [`starter_kit/`](../starter_kit/), as of commit `9b38b44`;
  - the task description, in the top-level [`README.md`](../README.md).
- **Us:**
  - everything in this folder;
  - [`starter_kit/run_track1.sh`](../starter_kit/run_track1.sh) and the paper in [`starter_kit/paper/`](../starter_kit/paper/);
  - the changes to the starter kit listed below.
- **AI use:** we wrote this code with help from Claude (Anthropic), an AI assistant, through Claude Code. The paper's AI Disclosure section says what it did.

**Our changes to the starter kit:**

| File | Change |
|---|---|
| `main.py` | `--device` (Apple GPU, CUDA or CPU) and `--consistency_weight` options; falls back to the CPU for any operation the Apple GPU lacks |
| `src/trainer/trainer.py` | Device choice; a faster AdamW on the Apple GPU; determinism checks that only warn on the Apple GPU, which lacks deterministic versions of some operations; the consistency loss (`reversal_penalty`); every evaluation also runs each pair in swapped order and saves both orders' probabilities (`probabilities_*.csv`) for swap-and-average |
| `src/trainer/helpers/dataset_generator.py` | Holds each pair's swapped version next to the original |
| `src/trainer/helpers/model.py` | Loads weights in 32-bit precision; pads each batch to its longest pair instead of 128 tokens (same results, faster) |

With `--consistency_weight 0`, the default, the consistency loss is off. That is how the baselines were trained.

## Setup

From the repository root, run `uv sync`. This uses Python 3.12 and the dependencies in [`pyproject.toml`](../pyproject.toml); we ran PyTorch 2.15.0 and Transformers 5.24.1. All runs used a MacBook Air with an Apple M4 (10-core GPU, 24 GB). On Apple Silicon, make sure `uv` is the native arm64 build.

## Reproduce everything, in order

Run these from the repository root. `caffeinate -is` keeps a Mac awake during the long runs. The run scripts skip finished runs, so you can re-run one to resume it.

| Step | Command | Time | Writes |
|---|---|---|---|
| 1. Validation split | `uv run python experiments/make_split.py` | seconds | `experiments/data/` |
| 2. Baselines | `uv run python experiments/baselines.py` | seconds | `results/baselines/` |
| 3. Tuning and first training, once per model | `caffeinate -is uv run python experiments/run_model.py <model>`, with `<model>` each of `bert-base-uncased`, `FacebookAI/roberta-base`, `answerdotai/ModernBERT-base` and `microsoft/deberta-v3-base` | 2.2 h for all four | `results/<model>/` |
| 4. Second training, and the consistency loss | `caffeinate -is bash experiments/run_step3.sh` | about 5 h | `results/<model>-rerun/`, `results/<model>-consistency/` |
| 5. Analysis, tables and figure | `uv run python experiments/analysis.py` | seconds | `results/analysis/`, `starter_kit/paper/figures/` |

Paths in the last column are under `experiments/` unless they start with `starter_kit/`. `<model>` in a folder name is the short name, for example `deberta-v3-base`.

**Expect small differences on a re-run.** Training on the Apple GPU isn't exactly repeatable, because PyTorch has no deterministic version of some operations there. Re-running steps 3 and 4 gives slightly different numbers, within about 0.02 weighted F1 per model in our two trainings. A run that fails to train is detected, reported and replaced by one with the next seed; this happened to two RoBERTa runs.

## Where each number in the paper comes from

| In the paper (LaTeX label) | Numbers | Made by |
|---|---|---|
| Main results (`tab:main`) | Baselines: `results/baselines/`. Encoders: `results/<model>-rerun/final.csv`, the mean and standard deviation over seeds | steps 2 and 4 |
| Ablation (`tab:ablation`) | `results/<model>-rerun/final.csv` and `results/<model>-consistency/final.csv`; the `swapavg_*` columns are the swap-and-average scores | step 4 |
| The rows of the main results and ablation tables, as LaTeX | `results/analysis/paper_tables.tex` | step 5 |
| Confusion matrix (`fig:confusion`) | `starter_kit/paper/figures/confusion_deberta.pdf` | step 5 |
| Example errors (`tab:examples`) | the items in `EXAMPLE_ERRORS` in `analysis.py`, picked from `results/analysis/errors_for_review.csv`; their rows are in `paper_tables.tex` | step 5 |
| Analysis section | the CSV files in `results/analysis/`, described in `paper_notes.md`, section 5 | step 5 |
| Hyperparameter selection (`tab:hyperparams`) | the full tuning grids in `results/<model>/tuning.csv` and `results/<model>-consistency/tuning.csv` (`results/summary.csv` lists the same choices); the rows are in `paper_tables.tex` | steps 3–5 |

`results/summary.csv` has one row per model and condition, with the chosen setting and the mean and standard deviation of each score, rounded to four decimals. The paper's tables round the full-precision per-seed scores in the `final.csv` files instead, so a value can differ from `summary.csv` by 0.001.

## What's in this folder

- `make_split.py`: holds out 15% of the training pairs as a validation set, keeping both directions of a pair together and the label proportions the same.
- `run_model.py`: tunes one model on the validation set (learning rate, epochs and, optionally, the consistency weight), then trains the chosen setting on the full training set with three seeds and scores each run once on the official dev set, as is and with swap-and-average.
- `run_step3.sh`: runs `run_model.py` for every model: the second training of each baseline, then the consistency loss.
- `baselines.py`: the majority-class and longer-phrase baselines.
- `analysis.py`: the error, consistency and shortcut analyses, the paper's figure and the rows of its tables.
- `paper_notes.md`: what we ran and what the results show, in plain words, for writing the paper.
- `data/`: the training part and validation split from step 1.
- `results/`: every run's predictions, the official scorer's output, and the tables above. Each final run's folder (`final_seed<N>/`) holds its predictions, both orders' probabilities and its training log.
