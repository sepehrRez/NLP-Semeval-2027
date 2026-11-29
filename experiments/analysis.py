"""Step 4: analysis of the saved dev predictions. No training; it runs in seconds.

For every model it reads the final runs that run_model.py saved:
    <model>-rerun         the baseline (section 3's setting, trained a second time)
    <model>-consistency   trained with the consistency loss
each scored as is and with swap-and-average, which gives four conditions per model.
Failed runs are left out, as in the result tables. Counts are means per run (seed).

It writes to experiments/results/analysis/:
    per_label.csv            precision, recall and F1 per label (official scorer), mean and std over seeds
    error_types.csv          what kind of mistake each wrong answer is
    confusion_deberta.pdf    the DeBERTa-v3 baseline's confusion matrix (.png to preview); also saved to
                             starter_kit/paper/figures/, where the paper includes it from
    pairs.csv                how each related pair is answered: right both ways, consistent but wrong, ...
    inconsistency_types.csv  which incompatible answer pairs the models give
    swapavg_changes.csv      which pairs swap-and-average changes, and how
    shortcut.csv             accuracy where the longer-phrase rule is right vs. wrong
    shortcut_items.csv       what the rule says on related items, by gold label
    lambda_tradeoff.csv      validation scores for each consistency weight (0 = no loss)
    seed_spread.csv          lowest and highest dev score over the seeds
    errors_for_review.csv    a random sample of 50 errors that DeBERTa-v3 makes with every seed; the paper's
                             three example errors (EXAMPLE_ERRORS below) were picked from it
    paper_tables.tex         the rows of the paper's tables: hyperparameter selection, main results and
                             ablation (from the full-precision per-seed scores, mean and standard deviation
                             over the seeds), and the example errors

The pair counts are checked against the official scorer's SoftCons and HardCons for every run.

Usage, from the repository root:
    uv run python experiments/analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_functions import REVERSIBLE_LABELS, reverse_label  # noqa: E402  (the official label algebra)

RESULTS = ROOT / "experiments" / "results"
OUT = RESULTS / "analysis"
REFERENCE = ROOT / "final_data" / "dev" / "dico_nli_dev_track1_reference.csv"
RULE_PREDICTIONS = RESULTS / "baselines" / "longer_phrase_predictions_dev.csv"
PAPER_FIGURES = ROOT / "starter_kit" / "paper" / "figures"  # the paper includes the figure from here

MODELS = {"bert-base-uncased": "BERT", "roberta-base": "RoBERTa", "modernbert-base": "ModernBERT", "deberta-v3-base": "DeBERTa-v3"}
CONDITIONS = {  # condition -> (results-folder suffix, which predictions)
    "baseline": ("rerun", "as is"),
    "+ consistency loss": ("consistency", "as is"),
    "+ swap-and-average": ("rerun", "swap-and-average"),
    "+ both": ("consistency", "swap-and-average"),
}
FWD, BWD, EQ, NEG = "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "EQUIVALENCE", "NEGATIVE_OTHER"
LABELS = [FWD, BWD, EQ, NEG]
SHORT = {FWD: "forward", BWD: "backward", EQ: "equivalence", NEG: "negative/other"}

# How a related pair (A, B) + (B, A) is answered. The first two are consistent for SoftCons.
RIGHT_BOTH, CONSISTENT_WRONG, RIGHT_ONE = "right both ways", "consistent but wrong", "right one way"
NEG_BOTH, OTHER_INCONSISTENT = "negative/other both ways", "other inconsistent, wrong both ways"
INCONSISTENCY_TYPES = ["negative/other both ways", "negative/other one way", "equivalence vs. entailment",
                       "same entailment direction both ways"]
PAIR_STATUSES = [RIGHT_BOTH, CONSISTENT_WRONG, RIGHT_ONE, NEG_BOTH, OTHER_INCONSISTENT]

# Every wrong answer falls in exactly one of these (gold, predicted) groups.
ERROR_TYPES = {
    "direction swapped": [(FWD, BWD), (BWD, FWD)],
    "equivalence vs. entailment": [(EQ, FWD), (EQ, BWD), (FWD, EQ), (BWD, EQ)],
    "relation missed": [(FWD, NEG), (BWD, NEG), (EQ, NEG)],  # answered negative/other on a related item
    "relation invented": [(NEG, FWD), (NEG, BWD), (NEG, EQ)],  # gold negative/other, answered a relation
}

# Figure style: the sequential blue ramp (steps 100-700) of the dataviz reference palette.
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
INK, SECONDARY_INK, INK_ON_DARK = "#191919", "#666666", "#ffffff"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The dev answer key, and one row per related pair (a, b), where b is a swapped."""
    reference = pd.read_csv(REFERENCE).set_index("instance_id")
    related = reference[reference["reverse_pair_id"].notna()]
    pairs = pd.DataFrame({"a": related.index, "b": related["reverse_pair_id"].to_numpy()})
    pairs = pairs[pairs["a"] < pairs["b"]].reset_index(drop=True)
    return reference, pairs


def final_runs(model: str, kind: str) -> list[tuple[int, Path]]:
    """(seed, folder) for every final run that didn't fail."""
    final = pd.read_csv(RESULTS / f"{model}-{kind}" / "final.csv")
    return [(int(seed), RESULTS / f"{model}-{kind}" / f"final_seed{seed}") for seed in final.loc[~final["failed"], "seed"]]


def predictions(run_dir: Path, mode: str) -> pd.Series:
    if mode == "swap-and-average":
        path = run_dir / "swapavg_predictions_test.csv"
    else:
        path = sorted(run_dir.glob("predictions_test_*.csv"))[-1]
    return pd.read_csv(path).set_index("instance_id")["label"]


def official_scores(run_dir: Path, mode: str) -> dict:
    if mode == "swap-and-average":
        folder = run_dir / "swapavg_official_scores"
    else:
        folder = sorted(run_dir.glob("predictions_test_*_official_scores"))[-1]
    return json.loads((folder / "scores.json").read_text())


def all_runs():
    """Every (model, condition, seed) with its predictions and official scores."""
    for model in MODELS:
        for condition, (kind, mode) in CONDITIONS.items():
            for seed, run_dir in final_runs(model, kind):
                yield model, condition, seed, predictions(run_dir, mode), official_scores(run_dir, mode)


# ---------------------------------------------------------------------------
# Per-run measurements
# ---------------------------------------------------------------------------

def pair_answers(pred: pd.Series, pairs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return pred.reindex(pairs["a"]).to_numpy(), pred.reindex(pairs["b"]).to_numpy()


def pair_status(pred: pd.Series, gold: pd.Series, pairs: pd.DataFrame) -> np.ndarray:
    """One status from PAIR_STATUSES per related pair."""
    p, q = pair_answers(pred, pairs)
    right_a = p == gold.reindex(pairs["a"]).to_numpy()
    right_b = q == gold.reindex(pairs["b"]).to_numpy()
    # The official SoftCons rule: the first answer has a reverse, and the second answer is that reverse.
    consistent = np.array([x in REVERSIBLE_LABELS and y == reverse_label(x) for x, y in zip(p, q)])
    return np.select([right_a & right_b, consistent, right_a | right_b, (p == NEG) & (q == NEG)],
                     [RIGHT_BOTH, CONSISTENT_WRONG, RIGHT_ONE, NEG_BOTH], default=OTHER_INCONSISTENT)


def inconsistency_type(p: str, q: str) -> str:
    """The kind of an incompatible answer pair (p for one order, q for the other)."""
    if p == NEG and q == NEG:
        return "negative/other both ways"
    if NEG in (p, q):
        return "negative/other one way"
    if p == q:  # forward both ways or backward both ways
        return "same entailment direction both ways"
    return "equivalence vs. entailment"


def run_measurements(reference: pd.DataFrame, pairs: pd.DataFrame, rule: pd.Series) -> dict[str, pd.DataFrame]:
    """One row per run (model, condition, seed) for each table."""
    gold = reference["label"]
    related = reference.index[reference["reverse_pair_id"].notna()]
    negative = reference.index[reference["label"] == NEG]
    rule_right = (rule.reindex(related) == gold.reindex(related)).to_numpy()
    # The rule is wrong mostly on equivalence items, which are harder for every model, so the
    # shortcut table also compares within a gold label.
    subsets = {"all related": np.ones(len(related), dtype=bool),
               "entailment (forward or backward)": gold.reindex(related).isin([FWD, BWD]).to_numpy(),
               "equivalence": (gold.reindex(related) == EQ).to_numpy()}

    rows = {name: [] for name in ["per_label", "errors", "pairs", "inconsistency", "shortcut", "confusion"]}
    for model, condition, seed, pred, scores in all_runs():
        key = {"model": model, "condition": condition, "seed": seed}

        status = pair_status(pred, gold, pairs)
        counts = {s: int((status == s).sum()) for s in PAIR_STATUSES}
        # Check against the official scorer: SoftCons counts the two consistent statuses, HardCons the first.
        assert np.isclose((counts[RIGHT_BOTH] + counts[CONSISTENT_WRONG]) / len(pairs), scores["soft_cons"]), key
        assert np.isclose(counts[RIGHT_BOTH] / len(pairs), scores["hard_cons"]), key
        rows["pairs"].append({**key, **counts,
                              "related items right": int((pred.reindex(related) == gold.reindex(related)).sum()),
                              "negative/other answers on related items": int((pred.reindex(related) == NEG).sum()),
                              "negative/other items right": int((pred.reindex(negative) == NEG).sum())})

        p, q = pair_answers(pred, pairs)
        kinds = [inconsistency_type(x, y) for x, y, s in zip(p, q, status) if s in (RIGHT_ONE, NEG_BOTH, OTHER_INCONSISTENT)]
        rows["inconsistency"].append({**key, **pd.Series(kinds, dtype=object).value_counts().to_dict()})

        for label, stats in scores["classification"]["per_label"].items():
            rows["per_label"].append({**key, "label": label, **{m: stats[m] for m in ["precision", "recall", "f1", "support"]}})

        confusion = scores["classification"]["confusion_matrix"]  # gold -> predicted -> count
        rows["confusion"] += [{**key, "gold": g, "predicted": p_, "count": confusion[g][p_]} for g in LABELS for p_ in LABELS]
        errors = {name: sum(confusion[g][p_] for g, p_ in cells) for name, cells in ERROR_TYPES.items()}
        assert sum(errors.values()) == sum(confusion[g][p_] for g in LABELS for p_ in LABELS if g != p_), key
        rows["errors"].append({**key, "errors": sum(errors.values()), **errors})

        model_right = (pred.reindex(related) == gold.reindex(related)).to_numpy()
        copies_rule = (pred.reindex(related) == rule.reindex(related)).to_numpy()
        for items, mask in subsets.items():
            right, wrong = mask & rule_right, mask & ~rule_right
            rows["shortcut"].append({**key, "items": items,
                                     "items where the rule is right": int(right.sum()),
                                     "items where the rule is wrong": int(wrong.sum()),
                                     "accuracy where the rule is right": model_right[right].mean(),
                                     "accuracy where the rule is wrong": model_right[wrong].mean(),
                                     "gives the rule's wrong answer": copies_rule[wrong].mean()})
    return {name: pd.DataFrame(r).fillna(0) for name, r in rows.items()}


def swapavg_changes(reference: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """For each run, how swap-and-average changes the pairs (per run, then averaged)."""
    gold = reference["label"]
    rows = []
    for model in MODELS:
        for kind, training in [("rerun", "baseline"), ("consistency", "+ consistency loss")]:
            for seed, run_dir in final_runs(model, kind):
                before = pair_status(predictions(run_dir, "as is"), gold, pairs)
                after = pair_status(predictions(run_dir, "swap-and-average"), gold, pairs)
                one_way = before == RIGHT_ONE
                rows.append({"model": model, "training": training, "seed": seed,
                             "right one way, before": int(one_way.sum()),
                             "fixed (now right both ways)": int((one_way & (after == RIGHT_BOTH)).sum()),
                             "lost (now wrong both ways)": int((one_way & (after != RIGHT_BOTH)).sum()),
                             "right both ways, broken": int(((before == RIGHT_BOTH) & (after != RIGHT_BOTH)).sum()),
                             "wrong both ways, fixed": int(((before != RIGHT_BOTH) & ~one_way & (after == RIGHT_BOTH)).sum())})
    runs = pd.DataFrame(rows)
    table = runs.groupby(["model", "training"], sort=False).mean(numeric_only=True).drop(columns="seed")
    sums = runs.groupby(["model", "training"], sort=False).sum(numeric_only=True)
    table["share fixed"] = sums["fixed (now right both ways)"] / sums["right one way, before"]
    return table.reset_index()


# ---------------------------------------------------------------------------
# Tables from other result files
# ---------------------------------------------------------------------------

def lambda_tradeoff() -> pd.DataFrame:
    """Validation scores at the best epoch (by weighted F1) for each consistency weight. Single seed (42)."""
    summary = pd.read_csv(RESULTS / "summary.csv").set_index("name")
    rows = []
    for model in MODELS:
        lr = summary.loc[model, "lr"]
        settings = [(0.0, RESULTS / model)] + [(w, RESULTS / f"{model}-consistency")
                                               for w in sorted(pd.read_csv(RESULTS / f"{model}-consistency" / "tuning.csv")["consistency_weight"].unique())]
        for weight, folder in settings:
            tuning = pd.read_csv(folder / "tuning.csv")
            if "consistency_weight" not in tuning:
                tuning["consistency_weight"] = 0.0
            runs = tuning[np.isclose(tuning["lr"], lr) & np.isclose(tuning["consistency_weight"], weight)].sort_values("epoch")
            best = runs.loc[runs["weighted_f1"].idxmax()]
            run_dir = folder / (f"tune_lr{lr:g}" + (f"_cw{weight:g}" if weight else ""))
            per_epoch = sorted(run_dir.glob("predictions_dev_*.csv"))
            assert len(per_epoch) == len(runs), run_dir
            labels = pd.read_csv(per_epoch[int(best["epoch"]) - 1])["label"]
            rows.append({"model": model, "consistency weight": weight, "best epoch": int(best["epoch"]),
                         "validation weighted F1": best["weighted_f1"], "validation SoftCons": best["soft_cons"],
                         "validation HardCons": best["hard_cons"], "share answered negative/other": (labels == NEG).mean()})
    return pd.DataFrame(rows)


def seed_spread() -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for condition, (kind, mode) in CONDITIONS.items():
            final = pd.read_csv(RESULTS / f"{model}-{kind}" / "final.csv")
            final = final[~final["failed"]]
            prefix = "swapavg_" if mode == "swap-and-average" else ""
            for metric in ["weighted_f1", "soft_cons", "hard_cons"]:
                values = final[prefix + metric]
                rows.append({"model": model, "condition": condition, "metric": metric, "seeds": len(values),
                             "mean": values.mean(), "std": values.std(ddof=1), "min": values.min(), "max": values.max()})
    return pd.DataFrame(rows)


def errors_for_review(reference: pd.DataFrame, rule: pd.Series, n: int = 50, seed: int = 42) -> tuple[pd.DataFrame, int]:
    """A random sample of the dev items that the DeBERTa-v3 baseline gets wrong with every seed."""
    runs = final_runs("deberta-v3-base", "rerun")
    preds = pd.DataFrame({s: predictions(d, "as is") for s, d in runs})
    swapped = pd.DataFrame({s: predictions(d, "swap-and-average") for s, d in runs})
    confidence = pd.concat([pd.read_csv(sorted(d.glob("probabilities_test_*.csv"))[-1]).set_index("instance_id")
                            .filter(regex="^p_").max(axis=1) for _, d in runs], axis=1).mean(axis=1)
    gold = reference["label"].reindex(preds.index)
    always_wrong = sorted(preds.index[preds.ne(gold, axis=0).all(axis=1)])
    sample = np.random.default_rng(seed).choice(always_wrong, size=min(n, len(always_wrong)), replace=False)

    def most_common(frame: pd.DataFrame, item: str) -> str:
        return frame.loc[item].mode().iloc[0]

    rows = []
    for item in sample:
        row = reference.loc[item]
        other = row["reverse_pair_id"]
        rows.append({
            "instance_id": item, "text1": row["text1"], "text2": row["text2"],
            "gold": SHORT[row["label"]],
            "predicted": SHORT[most_common(preds, item)],
            "predicted by seed": ", ".join(SHORT[preds.loc[item, s]] for s in preds.columns),
            "confidence": round(confidence.loc[item], 3),
            "reverse item gold": SHORT[reference.loc[other, "label"]] if pd.notna(other) else "(no reverse item)",
            "reverse item predicted": SHORT[most_common(preds, other)] if pd.notna(other) else "",
            "longer-phrase rule": SHORT[rule.loc[item]],
            "swap-and-average predicts": SHORT[most_common(swapped, item)],
        })
    order = {SHORT[label]: i for i, label in enumerate(LABELS)}
    table = pd.DataFrame(rows).sort_values(["gold", "instance_id"], key=lambda c: c.map(order) if c.name == "gold" else c)
    return table, len(always_wrong)


PAPER_NAMES = {"bert-base-uncased": "BERT-base", "roberta-base": "RoBERTa-base",
               "modernbert-base": "ModernBERT-base", "deberta-v3-base": "DeBERTa-v3-base"}
SCORES = ["weighted_f1", "soft_cons", "hard_cons"]
LABEL_MACROS = {FWD: r"\FWD", BWD: r"\BWD", EQ: r"\EQ", NEG: r"\NEG"}  # defined in the paper

# The paper's example errors (tab:examples), picked by hand from errors_for_review.csv: one for each of
# the three main error types, among the items where all three seeds give the same wrong answer.
EXAMPLE_ERRORS = [
    "dico_phrasis_0000895__en-en__flipped",   # relation missed: equivalence answered negative/other
    "dico_phrasis_0002251__en-en__original",  # relation invented: negative/other answered forward
    "dico_phrasis_0001781__en-en__original",  # equivalence vs. entailment: forward answered equivalence
]


def latex_escape(text: str) -> str:
    return "".join("\\" + c if c in "&%$#_{}" else c for c in text)


def short_lr(lr: float) -> str:
    """5e-05 -> 5e-5."""
    mantissa, exponent = f"{lr:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def hyperparameter_rows() -> list[str]:
    """Rows of the hyperparameter table (tab:hyperparams): for each model, the setting chosen on the
    validation set without and with the consistency loss, and its validation weighted F1 (one run, seed 42).
    Read from the raw tuning scores; the choices are checked against summary.csv."""
    summary = pd.read_csv(RESULTS / "summary.csv").set_index("name")
    rows = []
    for model in PAPER_NAMES:
        lr = summary.loc[model, "lr"]
        baseline = pd.read_csv(RESULTS / model / "tuning.csv")
        baseline = baseline.loc[baseline[np.isclose(baseline["lr"], lr)]["weighted_f1"].idxmax()]
        consistency = pd.read_csv(RESULTS / f"{model}-consistency" / "tuning.csv")
        consistency = consistency.loc[consistency["weighted_f1"].idxmax()]
        chosen = summary.loc[f"{model}-consistency"]
        assert int(baseline["epoch"]) == summary.loc[model, "epochs"], model
        assert int(consistency["epoch"]) == chosen["epochs"] and np.isclose(consistency["consistency_weight"], chosen["consistency_weight"]), model
        name = PAPER_NAMES[model].removesuffix("-base")
        rows.append(f"    {name:12s} & {short_lr(lr)} & {int(baseline['epoch'])} & {baseline['weighted_f1']:.3f}"
                    f" & {consistency['consistency_weight']:g} & {int(consistency['epoch'])} & {consistency['weighted_f1']:.3f} \\\\")
    return rows


def paper_tables() -> str:
    """The LaTeX rows of the paper's main results table (tab:main) and ablation table (tab:ablation)."""
    def cells(final: pd.DataFrame, prefix: str = "") -> str:
        final = final[~final["failed"]]
        return " & ".join(f"{final[prefix + m].mean():.3f} $\\pm$ {final[prefix + m].std(ddof=1):.3f}" for m in SCORES)

    lines = ["% Generated by experiments/analysis.py.", "",
             "% Hyperparameter selection (tab:hyperparams). Columns: model; baseline: learning rate, epochs,",
             "% validation W-F1; with the consistency loss: lambda, epochs, validation W-F1.",
             *hyperparameter_rows(), "",
             "% Main results (tab:main). Columns: W-F1, SoftCons, HardCons."]
    for name, label in [("majority_class", "Majority class"), ("longer_phrase", "Longer phrase entails shorter")]:
        scores = json.loads((RESULTS / "baselines" / f"{name}_official_scores" / "scores.json").read_text())
        lines.append(f"    {label:30s} & " + " & ".join(f"{scores[m]:.3f}" for m in SCORES) + r" \\")
    for model, label in PAPER_NAMES.items():
        lines.append(f"    {label:16s} & {cells(pd.read_csv(RESULTS / f'{model}-rerun' / 'final.csv'))} \\\\")

    lines += ["", "% Ablation (tab:ablation). Columns before the scores: condition, lambda, epochs."]
    for i, (model, label) in enumerate(PAPER_NAMES.items()):
        rerun = pd.read_csv(RESULTS / f"{model}-rerun" / "final.csv")
        cons = pd.read_csv(RESULTS / f"{model}-consistency" / "final.csv")
        weight = f"{cons['consistency_weight'].iloc[0]:g}"
        if i:
            lines.append(r"    \midrule")
        lines.append(f"    \\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{label}}}}} \\\\")
        for condition, w, epochs, frame, prefix in [
                ("Baseline", "--", rerun["epochs"].iloc[0], rerun, ""),
                ("+ consistency loss", weight, cons["epochs"].iloc[0], cons, ""),
                ("+ swap-and-average", "--", rerun["epochs"].iloc[0], rerun, "swapavg_"),
                ("+ both", weight, cons["epochs"].iloc[0], cons, "swapavg_")]:
            lines.append(f"    {condition:20s} & {w:3s} & {epochs} & {cells(frame, prefix)} \\\\")

    lines += ["", "% Example errors (tab:examples). Columns: text1, text2, gold, predicted by all three DeBERTa-v3 seeds."]
    reference = pd.read_csv(REFERENCE).set_index("instance_id")
    preds = pd.DataFrame({s: predictions(d, "as is") for s, d in final_runs("deberta-v3-base", "rerun")})
    for item in EXAMPLE_ERRORS:
        predicted = preds.loc[item].unique()
        assert len(predicted) == 1 and predicted[0] != reference.loc[item, "label"], f"{item} is not a stable error"
        lines.append(f"    {latex_escape(reference.loc[item, 'text1'])} & {latex_escape(reference.loc[item, 'text2'])}"
                     f" & {LABEL_MACROS[reference.loc[item, 'label']]} & {LABEL_MACROS[predicted[0]]} \\\\")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def contrast(a, b) -> float:
    """WCAG 2 contrast ratio between two colors."""
    def luminance(color):
        channels = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    hi, lo = sorted([luminance(a), luminance(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def plot_confusion(confusion: pd.DataFrame, path: Path) -> None:
    """Row-normalized confusion matrix: each row is a gold label, each cell the share of its items."""
    counts = confusion.pivot_table(index="gold", columns="predicted", values="count", aggfunc="sum").loc[LABELS, LABELS]
    support = counts.sum(axis=1) / confusion["seed"].nunique()
    shares = counts.to_numpy(float) / counts.to_numpy(float).sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("sequential_blue", BLUE_RAMP)
    short = {FWD: "FWD", BWD: "BWD", EQ: "EQ", NEG: "NEG"}

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(3.1, 2.5))
    ax.pcolormesh(shares, cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=1.5)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            fill = cmap(shares[i, j])
            ink = INK_ON_DARK if contrast(INK_ON_DARK, fill) > contrast(INK, fill) else INK
            ax.text(j + 0.5, i + 0.5, f"{shares[i, j]:.0%}", ha="center", va="center", color=ink)
    ax.invert_yaxis()  # first gold label at the top
    ax.set_xticks(np.arange(len(LABELS)) + 0.5, [short[l] for l in LABELS], color=INK)
    ax.set_yticks(np.arange(len(LABELS)) + 0.5, [f"{short[l]} ({support[l]:.0f})" for l in LABELS], color=INK)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Predicted label", color=SECONDARY_INK)
    ax.set_ylabel("Gold label (items)", color=SECONDARY_INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    PAPER_FIGURES.mkdir(exist_ok=True)
    fig.savefig(PAPER_FIGURES / path.name)
    plt.close(fig)


# ---------------------------------------------------------------------------

def mean_per_run(runs: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Average the per-run rows over seeds, keeping the models and conditions in their usual order."""
    table = runs.drop(columns="seed").groupby(by, sort=False).mean(numeric_only=True).reset_index()
    table.insert(len(by), "runs", runs.groupby(by, sort=False).size().to_numpy())
    return table


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reference, pairs = load_reference()
    rule = pd.read_csv(RULE_PREDICTIONS).set_index("instance_id")["label"]
    runs = run_measurements(reference, pairs, rule)
    by = ["model", "condition"]

    per_label = runs["per_label"].groupby(by + ["label"], sort=False)[["precision", "recall", "f1"]].agg(["mean", "std"])
    per_label.columns = [f"{metric} {stat}" for metric, stat in per_label.columns]
    per_label = per_label.reset_index()
    per_label.insert(3, "support", runs["per_label"].groupby(by + ["label"], sort=False)["support"].first().to_numpy())

    errors = mean_per_run(runs["errors"], by)
    for name in ERROR_TYPES:
        errors[f"{name} (share)"] = errors[name] / errors["errors"]

    pairs_table = mean_per_run(runs["pairs"], by)
    inconsistency = mean_per_run(runs["inconsistency"].reindex(columns=by + ["seed"] + INCONSISTENCY_TYPES, fill_value=0), by)
    inconsistency.insert(3, "inconsistent pairs", inconsistency[INCONSISTENCY_TYPES].sum(axis=1))
    # Negative/other both ways is logically consistent (no relation either way), but SoftCons counts it
    # as inconsistent because every scored pair has a relation. The other types contradict each other.
    inconsistency.insert(4, "logically incompatible pairs", inconsistency[INCONSISTENCY_TYPES[1:]].sum(axis=1))
    shortcut = mean_per_run(runs["shortcut"], by + ["items"])
    related = reference[reference["reverse_pair_id"].notna()]
    rule_right = rule.reindex(related.index) == related["label"]

    # What the rule says on each kind of related item: on entailment items it is wrong when it says
    # equivalence (phrases of the same length) or the reverse direction (the shorter phrase entails).
    shortcut_items = pd.crosstab(related["label"].map(SHORT).rename("gold"),
                                 rule.reindex(related.index).map(SHORT).rename("rule says")).reset_index()

    review, n_always_wrong = errors_for_review(reference, rule)
    tables = {
        "per_label": per_label, "error_types": errors, "pairs": pairs_table, "inconsistency_types": inconsistency,
        "swapavg_changes": swapavg_changes(reference, pairs), "shortcut": shortcut, "shortcut_items": shortcut_items,
        "lambda_tradeoff": lambda_tradeoff(), "seed_spread": seed_spread(), "errors_for_review": review,
    }
    for name, table in tables.items():
        table.round(3).to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "paper_tables.tex").write_text(paper_tables())
    deberta = runs["confusion"].query("model == 'deberta-v3-base' and condition == 'baseline'")
    plot_confusion(deberta, OUT / "confusion_deberta.pdf")

    print(f"Wrote {len(tables)} tables and the confusion-matrix figure to {OUT.relative_to(ROOT)}/")
    print(f"Pair counts match the official SoftCons and HardCons for all {len(runs['pairs'])} runs.")
    print(f"DeBERTa-v3 baseline: {n_always_wrong} dev items are wrong with every seed; errors_for_review.csv samples {len(review)}.")
    print(f"The longer-phrase rule is right on {rule_right.mean():.0%} of the {len(related)} related dev items.")


if __name__ == "__main__":
    main()
