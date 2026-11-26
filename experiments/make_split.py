"""Split the Track 1 training data into a training part and a validation part.

Hyperparameters (such as the number of epochs) are chosen on the validation part, so the official dev set stays untouched until the final evaluation.

- Both directions of a phrase pair share a ``pair_id`` and always land in the same part, so no pair leaks across the split.
- Pairs are sampled separately within each pair type (equivalence, entailment, negative/other), so both parts keep the label proportions of the full training set.

Usage, from the repository root:
    uv run python experiments/make_split.py                  # 15% validation, seed 42
    uv run python experiments/make_split.py --val-fraction 0.2 --seed 7
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "final_data/train/dico_nli_train_track1_participant_labeled.csv"
TRAIN_REFERENCE = ROOT / "final_data/train/dico_nli_train_track1_reference.csv"
OUT_DIR = ROOT / "experiments/data"

OUT_TRAIN = OUT_DIR / "dico_nli_trainsub_track1_participant_labeled.csv"
OUT_VAL = OUT_DIR / "dico_nli_val_track1_participant_labeled.csv"
OUT_VAL_REFERENCE = OUT_DIR / "dico_nli_val_track1_reference.csv"


def pair_type(label: str) -> str:
    """Stratum of a pair: forward and backward entailment are the same pair seen from both sides."""
    if label in ("FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"):
        return "entailment"
    return label  # EQUIVALENCE or NEGATIVE_OTHER


def text_pairs(frame: pd.DataFrame) -> set[tuple[str, str]]:
    """Unordered, lower-cased phrase pairs, to spot identical pairs filed under different pair_ids."""
    a = frame["text1"].str.lower().str.strip()
    b = frame["text2"].str.lower().str.strip()
    return {tuple(sorted(p)) for p in zip(a, b)}


def summarize(name: str, frame: pd.DataFrame) -> None:
    counts = frame["label"].value_counts()
    print(
        f"{name:10s} {len(frame):5d} instances, {frame['pair_id'].nunique():5d} pairs | "
        + "  ".join(f"{label}={counts.get(label, 0)}" for label in sorted(counts.index))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--val-fraction", type=float, default=0.15, help="share of pairs held out (default 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="random seed for the split (default 42)")
    args = parser.parse_args()

    train = pd.read_csv(TRAIN)
    reference = pd.read_csv(TRAIN_REFERENCE)

    # One row per pair with its type, then sample the same share of pairs within each type.
    types = train.groupby("pair_id", sort=True)["label"].first().map(pair_type)
    rng = np.random.default_rng(args.seed)
    val_pairs: set[str] = set()
    for _, group in types.groupby(types):
        ids = group.index.to_numpy()
        n_val = round(len(ids) * args.val_fraction)
        val_pairs.update(rng.choice(ids, size=n_val, replace=False))

    in_val = train["pair_id"].isin(val_pairs)
    train_part, val_part = train[~in_val], train[in_val]
    val_reference = reference[reference["instance_id"].isin(val_part["instance_id"])]

    # Sanity checks: no pair in both parts, nothing lost, reference rows match.
    assert not set(train_part["pair_id"]) & set(val_part["pair_id"])
    assert len(train_part) + len(val_part) == len(train)
    assert len(val_reference) == len(val_part)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_part.to_csv(OUT_TRAIN, index=False)
    val_part.to_csv(OUT_VAL, index=False)
    val_reference.to_csv(OUT_VAL_REFERENCE, index=False)

    print(f"Split of {TRAIN.name} (validation fraction {args.val_fraction}, seed {args.seed})")
    summarize("full train", train)
    summarize("train part", train_part)
    summarize("validation", val_part)
    shared = len(text_pairs(val_part) & text_pairs(train_part))
    print(f"Validation phrase pairs that also appear (under another pair_id) in the train part: {shared}")
    print(f"Wrote {OUT_TRAIN.relative_to(ROOT)}, {OUT_VAL.relative_to(ROOT)}, {OUT_VAL_REFERENCE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
