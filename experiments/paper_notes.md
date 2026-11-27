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

## 2. Training and tuning protocol → Experimental Setup

**Model and training:** this is the organizers' starter kit. A pretrained encoder reads "text1 [SEP] text2" as one input, and a classification head on the first token predicts one of the four labels, trained with cross-entropy. The training settings are:

- AdamW with betas (0.9, 0.999) and epsilon 1e-6.
- A linear learning-rate warmup over the first 10% of steps, then linear decay.
- Gradient clipping at 1.0 (if the gradient's norm is greater than 1.0, scale down to 1.0).

**Fixed for every model:** batch size 16, weight decay 0.01, dropout 0.1 on the classifier, and a maximum length of 128 tokens. Pairs are only about 10 tokens long on average, so truncation never happens.

**Tuned for every model, on the validation set:**

- Learning rate: one of 1e-5, 2e-5 or 5e-5.
- Number of epochs: up to 6.

Each learning rate gets one 6-epoch run on the train part, with seed 42. The validation set is scored after every epoch with the official scorer, and the learning rate and epoch with the best **weighted F1** are kept.

**Final runs:** each model is retrained on the full training set with the chosen learning rate and eppoch. Then, three different runs are performed with three different seeds (random weight initialization). Since the learning rated increased and decreases with the total amount of epochs, we will "lie" to the trainer and tell it we'll be running 6-epoch learning-rate schedule as the tuning runs, but we will stop at the chosen epoch. Each run is scored **once** on the official dev set. We report the mean ± standard deviation over the three seeds.

**Hardware and software:**

- Hardware: a MacBook Air (Apple M4, 10-core GPU, 24 GB), with training on the GPU through PyTorch's MPS backend.
- Software: Python 3.12, PyTorch 2.15.0, Hugging Face Transformers 5.24.1.

We changed the starter kit only so that it runs on this hardware:

- It uses the Apple GPU.
- It loads weights in 32-bit precision.
- It pads each pair to the longest pair rather than to 128 tokens; the output is the same, but training is faster.
- It uses a faster implementation of the same AdamW update; results differ negligibly by floating-point rounding.

**Reproduce:** `caffeinate -is uv run python experiments/run_model.py <model>` writes `experiments/results/<model>/tuning.csv` (validation scores for every learning rate and epoch) and `final.csv` (dev scores per seed), and adds a row to `experiments/results/summary.csv`.
