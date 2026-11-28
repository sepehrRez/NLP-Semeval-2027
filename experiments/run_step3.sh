#!/usr/bin/env bash
# Step 3: the consistency loss and swap-and-average, for every model.
#
# Each model keeps the learning rate and number of epochs chosen in step 2
# (experiments/results/summary.csv). For each model, this runs:
#   1. <name>-rerun: the step-2 setting retrained with seeds 1-3, no consistency
#      loss. The step-2 models weren't saved, and swap-and-average needs the
#      probabilities of both orders, which the starter kit now saves.
#   2. <name>-consistency: the consistency loss added. Its weight (0.1, 1 or 10)
#      and the number of epochs are tuned on validation, then three final runs.
#
# Finished runs are skipped, so the script can be re-run to resume.
# Usage, from the repository root:
#     caffeinate -is bash experiments/run_step3.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# model id                      results name       lr    epochs (from step 2)
MODELS=(
  "microsoft/deberta-v3-base    deberta-v3-base    2e-5  6"
  "bert-base-uncased            bert-base-uncased  5e-5  4"
  "FacebookAI/roberta-base      roberta-base       5e-5  6"
  "answerdotai/ModernBERT-base  modernbert-base    2e-5  6"
)

for spec in "${MODELS[@]}"; do
  read -r model name lr epochs <<< "$spec"
  uv run python experiments/run_model.py "$model" --name "$name-rerun" --lrs "$lr" --epochs "$epochs"
  uv run python experiments/run_model.py "$model" --name "$name-consistency" --lrs "$lr" --consistency-weights 0.1 1 10
done
