"""Score two simple baselines on the official dev set with the official scorer.

- Majority class: predicts the most frequent training label for every item.
  FORWARD_ENTAILMENT and BACKWARD_ENTAILMENT tie in the training set (881 items
  each), so the tie goes to the first in alphabetical order, BACKWARD_ENTAILMENT.
- Longer phrase: "the longer phrase entails the shorter one", counted in words.
  If text1 has more words, predict FORWARD_ENTAILMENT; if text2 has more,
  BACKWARD_ENTAILMENT; if they have the same number, EQUIVALENCE. It never
  predicts NEGATIVE_OTHER.

Neither baseline is trained or tuned, so both are scored directly on dev.
Writes experiments/results/baselines/: the predictions and official scores of
each baseline, and baselines.csv with the three official scores.

Usage, from the repository root:
    uv run python experiments/baselines.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_functions import score_files  # noqa: E402  (the official scorer)

TRAIN = ROOT / "final_data/train/dico_nli_train_track1_participant_labeled.csv"
DEV = ROOT / "final_data/dev/dico_nli_dev_track1_participant_labeled.csv"
DEV_REFERENCE = ROOT / "final_data/dev/dico_nli_dev_track1_reference.csv"
OUT = ROOT / "experiments/results/baselines"
METRICS = ("weighted_f1", "soft_cons", "hard_cons")


def majority_class(train: pd.DataFrame, items: pd.DataFrame) -> np.ndarray:
    counts = train["label"].value_counts()
    top = sorted(counts[counts == counts.max()].index)[0]  # ties: alphabetical order
    return np.full(len(items), top)


def longer_phrase(items: pd.DataFrame) -> np.ndarray:
    words1 = items["text1"].str.split().str.len()
    words2 = items["text2"].str.split().str.len()
    return np.where(words1 > words2, "FORWARD_ENTAILMENT",
                    np.where(words1 < words2, "BACKWARD_ENTAILMENT", "EQUIVALENCE"))


def main() -> None:
    train, dev = pd.read_csv(TRAIN), pd.read_csv(DEV)
    baselines = {"majority_class": majority_class(train, dev), "longer_phrase": longer_phrase(dev)}

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, labels in baselines.items():
        path = OUT / f"{name}_predictions_dev.csv"
        pd.DataFrame({"instance_id": dev["instance_id"], "label": labels}).to_csv(path, index=False)
        report = score_files(reference_path=DEV_REFERENCE, prediction_path=path,
                             output_dir=OUT / f"{name}_official_scores").to_dict()
        rows.append({"name": name, **{m: round(report[m], 4) for m in METRICS}})

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "baselines.csv", index=False)
    print("Baselines on the official dev set:")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
