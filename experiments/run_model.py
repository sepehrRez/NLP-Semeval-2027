"""Tune, train and score one model on Track 1 with the organizers' starter kit.

For one model, this script:

1. Tunes: for each learning rate (and each consistency-loss weight, if given),
   trains on the train part of our split for up to --max-epochs epochs and
   scores the validation set after every epoch.
2. Picks the setting and number of epochs with the best validation weighted F1.
3. Trains on the full training set with that setting, once per seed, and
   scores each run once on the official dev set: as is, and with
   swap-and-average (see below).
4. Writes tuning.csv and final.csv for the model, and updates summary.csv.

Batch size, weight decay, warmup and dropout stay fixed (see FIXED below).
The final runs use the same learning-rate schedule as the tuning runs and stop
after the chosen epoch, so they reproduce the trajectory that was selected.
With --epochs, tuning is skipped and the final runs use the one learning rate
and weight given.

A final run that predicts the same label for every dev item has failed to train
(its training loss never goes down). A failed run stays in final.csv but is left
out of the mean, and the next unused seed runs in its place, so every model ends
up with as many successful runs as --seeds lists. The check looks only at the
predictions, never at the gold labels.

Swap-and-average: the starter kit also runs every dev pair (A, B) in swapped
order (B, A). The probabilities for (B, A), with forward and backward swapped,
are averaged with those for (A, B), and the prediction is the most likely label
of the average. It needs no retraining and never looks at pair_id.

Finished runs are skipped when the script is re-run, so an interrupted job can
be resumed with the same command.

Usage, from the repository root (caffeinate keeps the Mac awake while it runs):
    caffeinate -is uv run python experiments/run_model.py microsoft/deberta-v3-base
    uv run python experiments/run_model.py bert-base-uncased --lrs 2e-5 5e-5 --seeds 1 2
    # consistency loss: keep the model's learning rate, tune the weight and the epochs
    uv run python experiments/run_model.py microsoft/deberta-v3-base --name deberta-v3-base-consistency \\
        --lrs 2e-5 --consistency-weights 0.1 1 10
    # retrain a chosen setting without tuning
    uv run python experiments/run_model.py microsoft/deberta-v3-base --name deberta-v3-base-rerun --lrs 2e-5 --epochs 6

Arguments after "--" are passed on to starter_kit/main.py unchanged.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_functions import score_files  # noqa: E402  (the official scorer)

MAIN = ROOT / "starter_kit/main.py"
DATA = ROOT / "experiments/data"

TRAIN_PART = DATA / "dico_nli_trainsub_track1_participant_labeled.csv"
VAL = DATA / "dico_nli_val_track1_participant_labeled.csv"
VAL_REFERENCE = DATA / "dico_nli_val_track1_reference.csv"
FULL_TRAIN = ROOT / "final_data/train/dico_nli_train_track1_participant_labeled.csv"
DEV = ROOT / "final_data/dev/dico_nli_dev_track1_participant_labeled.csv"
DEV_REFERENCE = ROOT / "final_data/dev/dico_nli_dev_track1_reference.csv"

# Settings kept fixed for every model: standard values for fine-tuning encoders.
FIXED = {"batch_size": 16, "wd": 0.01, "warmup_pcrt": 0.1, "dropout": 0.1, "max_length": 128}
TUNING_SEED = 42
METRICS = ("weighted_f1", "soft_cons", "hard_cons")
MAX_EXTRA_SEEDS = 3  # at most this many replacement seeds per model
REVERSE = {"FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT", "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
           "EQUIVALENCE": "EQUIVALENCE", "NEGATIVE_OTHER": "NEGATIVE_OTHER"}


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M}] {message}", flush=True)


def kit_args(model: str, lr: float, seed: int, max_epochs: int, weight: float) -> list[str]:
    """Arguments shared by every call to starter_kit/main.py."""
    args = ["--model_path", model, "--tokenizer_path", model, "--seed", str(seed),
            "--lr", str(lr), "--num_epochs", str(max_epochs), "--no-is_optuna_trial"]
    for key, value in FIXED.items():
        args += [f"--{key}", str(value)]
    if weight:
        args += ["--consistency_weight", str(weight)]
    return args


def weight_setting(weight: float) -> dict:
    """The consistency weight as part of a run's setting. It is left out when it is 0, so runs made before the
    consistency loss existed still count as done."""
    return {"consistency_weight": weight} if weight else {}


def is_done(run_dir: Path, setting: dict) -> bool:
    """True if this run already finished with exactly this setting."""
    info = run_dir / "run_info.json"
    return info.exists() and json.loads(info.read_text())["setting"] == setting


def run_starter_kit(run_dir: Path, args: list[str], setting: dict) -> None:
    """Run starter_kit/main.py into a clean run_dir, logging its output to train.log."""
    if run_dir.exists():
        shutil.rmtree(run_dir)  # leftovers of an interrupted or outdated run
    run_dir.mkdir(parents=True)
    start = time.time()
    with open(run_dir / "train.log", "w") as out:
        result = subprocess.run(
            [sys.executable, "-u", str(MAIN), *args, "--results_dir", str(run_dir)],
            cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
        )
    if result.returncode != 0:
        tail = (run_dir / "train.log").read_text().splitlines()[-15:]
        sys.exit(f"starter_kit/main.py failed (log: {run_dir / 'train.log'}):\n" + "\n".join(tail))
    minutes = (time.time() - start) / 60
    info = {"setting": setting, "minutes": round(minutes, 2), "finished": f"{datetime.now():%Y-%m-%d %H:%M}"}
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    log(f"  finished in {minutes:.1f} min")


def official_scores(run_dir: Path, partition: str) -> list[dict]:
    """Official scores of every prediction file a run wrote, in the order they were written."""
    files = sorted(run_dir.glob(f"predictions_{partition}_*_official_scores/scores.json"))
    return [{m: json.loads(f.read_text())[m] for m in METRICS} for f in files]


def predicted_labels(run_dir: Path, partition: str) -> pd.Series:
    """Labels in the last prediction file a run wrote."""
    files = sorted(run_dir.glob(f"predictions_{partition}_*.csv"))
    return pd.read_csv(files[-1])["label"]


def swap_average_scores(run_dir: Path, reference: Path) -> dict:
    """Official scores of swap-and-average, from the probabilities the run saved for both orders of every pair."""
    files = sorted(run_dir.glob("probabilities_test_*.csv"))
    if not files:  # runs made before the starter kit saved probabilities
        return {f"swapavg_{m}": float("nan") for m in METRICS}
    probs = pd.read_csv(files[-1])
    labels = [column.removeprefix("p_") for column in probs.columns if column.startswith("p_")]
    averaged = pd.DataFrame({label: (probs[f"p_{label}"] + probs[f"swapped_p_{REVERSE[label]}"]) / 2
                             for label in labels})
    path = run_dir / "swapavg_predictions_test.csv"
    pd.DataFrame({"instance_id": probs["instance_id"], "label": averaged.idxmax(axis=1)}).to_csv(path, index=False)
    report = score_files(reference_path=reference, prediction_path=path,
                         output_dir=run_dir / "swapavg_official_scores").to_dict()
    return {f"swapavg_{m}": report[m] for m in METRICS}


def update_summary(path: Path, row: dict) -> pd.DataFrame:
    summary = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not summary.empty:
        summary = summary[summary["name"] != row["name"]]
    summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True).sort_values("name")
    summary.to_csv(path, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="Hugging Face model id, e.g. microsoft/deberta-v3-base")
    parser.add_argument("--name", help="results folder name (default: last part of the model id)")
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 2e-5, 5e-5], help="learning rates to try")
    parser.add_argument("--consistency-weights", type=float, nargs="+", default=[0.0],
                        help="weights of the consistency loss to try (default 0: no consistency loss)")
    parser.add_argument("--max-epochs", type=int, default=6, help="epochs per tuning run (default 6)")
    parser.add_argument("--epochs", type=int,
                        help="skip tuning: train the final runs for this many epochs, with the one learning rate "
                             "and weight given")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], help="seeds for the final runs")
    parser.add_argument("--results-root", type=Path, default=ROOT / "experiments/results")
    # Everything after a bare "--" goes to starter_kit/main.py untouched.
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    args = parser.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    name = args.name or args.model.split("/")[-1].lower()
    out = args.results_root / name
    out.mkdir(parents=True, exist_ok=True)

    if args.epochs is not None:
        # No tuning: retrain a setting chosen earlier.
        if len(args.lrs) != 1 or len(args.consistency_weights) != 1:
            sys.exit("--epochs needs exactly one learning rate (--lrs) and one weight (--consistency-weights).")
        best_lr, best_weight, best_epochs = args.lrs[0], args.consistency_weights[0], args.epochs
        val_f1 = float("nan")
        log(f"{name} | no tuning: lr={best_lr:g}, weight={best_weight:g}, {best_epochs} epochs")
    else:
        # 1. Tuning: one run per learning rate and weight, scored on validation after every epoch.
        grid = [(lr, weight) for lr in args.lrs for weight in args.consistency_weights]
        tuning_rows = []
        for i, (lr, weight) in enumerate(grid, 1):
            run_dir = out / (f"tune_lr{lr:g}" + (f"_cw{weight:g}" if weight else ""))
            setting = {"model": args.model, "lr": lr, "max_epochs": args.max_epochs, "seed": TUNING_SEED,
                       "extra": extra, **weight_setting(weight)}
            label = f"lr={lr:g}" + (f", weight={weight:g}" if weight else "")
            if is_done(run_dir, setting):
                log(f"{name} | tuning {label} ({i}/{len(grid)}): already done, skipping")
            else:
                log(f"{name} | tuning {label} ({i}/{len(grid)}): {args.max_epochs} epochs on the train part")
                run_starter_kit(run_dir, kit_args(args.model, lr, TUNING_SEED, args.max_epochs, weight) + [
                    "--do_train", "--train_path", str(TRAIN_PART),
                    "--do_dev", "--dev_path", str(VAL), "--reference_path", str(VAL_REFERENCE),
                    "--no-do_test", *extra], setting)
            scores = official_scores(run_dir, "dev")
            if len(scores) != args.max_epochs:
                sys.exit(f"Expected {args.max_epochs} validation scores in {run_dir}, found {len(scores)}.")
            tuning_rows += [{"lr": lr, "consistency_weight": weight, "epoch": e, **s}
                            for e, s in enumerate(scores, 1)]

        tuning = pd.DataFrame(tuning_rows)
        tuning.to_csv(out / "tuning.csv", index=False)
        best = tuning.loc[tuning["weighted_f1"].idxmax()]
        best_lr, best_weight, best_epochs = float(best["lr"]), float(best["consistency_weight"]), int(best["epoch"])
        val_f1 = float(best["weighted_f1"])
        log(f"{name} | best on validation: lr={best_lr:g}, weight={best_weight:g}, {best_epochs} epochs "
            f"(weighted F1 {val_f1:.4f})")
        if best_epochs == args.max_epochs:
            log(f"{name} | note: the best epoch is the last one tried; more epochs might help (--max-epochs)")
        if len(args.lrs) > 1 and best_lr in (min(args.lrs), max(args.lrs)):
            log(f"{name} | note: the best learning rate is at the edge of the grid; consider adding one beyond it (--lrs)")
        weights = args.consistency_weights
        if len(weights) > 1 and best_weight in (min(weights), max(weights)):
            log(f"{name} | note: the best weight is at the edge of the grid; consider adding one beyond it "
                "(--consistency-weights)")

    # 2. Final runs: full training set, chosen setting, one run per seed, scored on dev.
    # A failed run adds the next unused seed to the list, so the loop also runs its replacement.
    final_rows = []
    seeds = list(args.seeds)
    i = 0
    while i < len(seeds):
        seed = seeds[i]
        i += 1
        run_dir = out / f"final_seed{seed}"
        setting = {"model": args.model, "lr": best_lr, "epochs": best_epochs,
                   "max_epochs": args.max_epochs, "seed": seed, "extra": extra, **weight_setting(best_weight)}
        if is_done(run_dir, setting):
            log(f"{name} | final seed {seed} ({i}/{len(seeds)}): already done, skipping")
        else:
            log(f"{name} | final seed {seed} ({i}/{len(seeds)}): {best_epochs} epochs on the full training set")
            # The starter kit calls its last evaluation "test"; here that file is the official dev set.
            run_starter_kit(run_dir, kit_args(args.model, best_lr, seed, args.max_epochs, best_weight) + [
                "--epoch_to_stop", str(best_epochs),
                "--do_train", "--train_path", str(FULL_TRAIN), "--no-do_dev",
                "--do_test", "--test_path", str(DEV), "--reference_path", str(DEV_REFERENCE), *extra], setting)
        scores = official_scores(run_dir, "test")
        if len(scores) != 1:
            sys.exit(f"Expected 1 dev score file in {run_dir}, found {len(scores)}.")
        failed = bool(predicted_labels(run_dir, "test").nunique() == 1)
        if failed:
            log(f"{name} | seed {seed} failed: it predicts the same label for every item; left out of the mean")
            if len(seeds) - len(args.seeds) < MAX_EXTRA_SEEDS:
                seeds.append(max(seeds) + 1)
                log(f"{name} | seed {seeds[-1]} will replace it")
        final_rows.append({"seed": seed, "lr": best_lr, "consistency_weight": best_weight, "epochs": best_epochs,
                           **scores[0], **swap_average_scores(run_dir, DEV_REFERENCE), "failed": failed})

    final = pd.DataFrame(final_rows)
    final.to_csv(out / "final.csv", index=False)
    ok = final[~final["failed"]]

    # 3. One summary row per model: mean and standard deviation over the successful seeds, on dev.
    row = {"name": name, "model": args.model, "lr": best_lr, "consistency_weight": best_weight,
           "epochs": best_epochs, "val_weighted_f1": round(val_f1, 4),
           "seeds": len(ok), "failed_runs": len(final) - len(ok)}
    for m in METRICS + tuple(f"swapavg_{m}" for m in METRICS):
        row[f"{m}_mean"] = round(ok[m].mean(), 4)
        row[f"{m}_std"] = round(ok[m].std(ddof=1), 4) if len(ok) > 1 else float("nan")
    summary = update_summary(args.results_root / "summary.csv", row)

    log(f"{name} | dev results over {len(ok)} successful seed(s), as is | with swap-and-average:")
    for m in METRICS:
        log(f"  {m:12s} {row[m + '_mean']:.4f} ± {row[m + '_std']:.4f} | "
            f"{row[f'swapavg_{m}_mean']:.4f} ± {row[f'swapavg_{m}_std']:.4f}")
    if row["failed_runs"]:
        log(f"{name} | note: {row['failed_runs']} failed run(s) left out and replaced")
    print("\nAll models so far (dev, mean ± std over successful seeds):")
    columns = ["name", "lr", "consistency_weight", "epochs", "seeds", "failed_runs"]
    print(summary[columns + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")]].to_string(index=False))


if __name__ == "__main__":
    main()
