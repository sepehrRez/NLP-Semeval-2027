# Notes for the paper

## 1. Data and validation split → Experimental Setup

**Official data (Track 1, English):** train has 3,042 instances from 1,760 source pairs, and dev has 660 instances from 383 pairs. The official test set is only released when the evaluation phase starts (10 January 2027), so **the official dev set is our test set**.

**Validation split:** we hold out 15% of the training pairs as a validation set. Two rules shape the split:

- No pair is split across the training and validation sets, so the model does not train on the reverse of a validation item.
- The training and validation sets keep the label proportions (backward entailment, forward entailment, equivalence...) of the full training set.

The split uses a fixed random seed (42).

| Part | Instances | Pairs | Forward | Backward | Equivalence | Negative/other |
|---|---:|---:|---:|---:|---:|---:|
| Train part | 2,586 | 1,496 | 749 | 749 | 682 | 406 |
| Validation | 456 | 264 | 132 | 132 | 120 | 72 |

The validation set contains 192 reversible pairs, which are the pairs that count towards SoftCons and HardCons.

**How the parts are used:** We only tune 2 hyperparams: number of epochs and learning rate, which are decided on the validation set. The official dev set is only used to score the final runs.

**Overlap:** 9 of the 264 validation phrase pairs also appear in the train part under a different `pair_id`. These are the same phrases occurring in different source sentences. The official split has the same property: 7 of 381 dev phrase pairs also appear in train. We keep them, as the organizers do.

**Data we did not use:**

- PhrasIS, which the task rules ban because it contains the test pairs.
- The trial data, because 64 of its pairs also appear in dev.

**Reproduce:** `uv run python experiments/make_split.py`
