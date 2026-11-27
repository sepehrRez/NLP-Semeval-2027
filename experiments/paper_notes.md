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

**Final runs:** each model is retrained on the full training set with the chosen learning rate and eppoch. Then, three different runs are performed with three different seeds (which sets the classifier's starting weights, the data order and dropout). Since the learning rated increased and decreases with the total amount of epochs, we will "lie" to the trainer and tell it we'll be running 6-epoch learning-rate schedule as the tuning runs, but we will stop at the chosen epoch. Each run is scored **once** on the official dev set. We report the mean ± standard deviation over the three seeds. The seeds are 1, 2 and 3. If a run fails to train (it predicts the same label for every item), we report it, leave it out of the mean and train one more run with the next seed (4) instead. This happened once, for RoBERTa (see section 3).

**Hardware and software:**

- Hardware: a MacBook Air (Apple M4, 10-core GPU, 24 GB), with training on the GPU through PyTorch's MPS backend.
- Software: Python 3.12, PyTorch 2.15.0, Hugging Face Transformers 5.24.1.

We changed the starter kit only so that it runs on this hardware:

- It uses the Apple GPU.
- It loads weights in 32-bit precision.
- It pads each pair to the longest pair rather than to 128 tokens; the output is the same, but training is faster.
- It uses a faster implementation of the same AdamW update; results differ negligibly by floating-point rounding.

**Reproduce:** `caffeinate -is uv run python experiments/run_model.py <model>` writes `experiments/results/<model>/tuning.csv` (validation scores for every learning rate and epoch) and `final.csv` (dev scores per seed), and adds a row to `experiments/results/summary.csv`.

## 3. Model comparison → Results

**Systems:**

- Two baselines that need no training:
  - **Majority class:** predicts the most frequent training label for every item. Forward and backward entailment tie in train (881 items each), so it predicts backward entailment.
  - **Longer phrase:** "the longer phrase entails the shorter one", counting words. If both phrases have the same number of words, it predicts equivalence. It never predicts negative/other.
- Four pretrained encoders, fine-tuned and tuned as in section 2: BERT-base (uncased), RoBERTa-base, ModernBERT-base and DeBERTa-v3-base.

**Main results** on the official dev set. For the encoders, each cell is the mean ± standard deviation over seeds 1, 2 and 3. RoBERTa is the exception: its seed-2 run failed, so we trained a fourth run with seed 4, and its row averages seeds 1, 3 and 4 (see **Failed run** below).

| System | Learning rate | Epochs | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|---:|---:|
| Majority class | – | – | 0.129 | 0.000 | 0.000 |
| Longer phrase | – | – | 0.467 | 1.000 | 0.614 |
| BERT-base (uncased) | 5e-5 | 4 | 0.722 ± 0.017 | 0.767 ± 0.008 | 0.694 ± 0.008 |
| RoBERTa-base (seeds 1, 3, 4) | 5e-5 | 6 | 0.761 ± 0.018 | 0.818 ± 0.014 | 0.745 ± 0.012 |
| ModernBERT-base | 2e-5 | 6 | 0.777 ± 0.017 | 0.788 ± 0.018 | 0.736 ± 0.022 |
| DeBERTa-v3-base | 2e-5 | 6 | 0.829 ± 0.003 | 0.871 ± 0.006 | 0.827 ± 0.007 |

**What the table shows:**

1. DeBERTa-v3 is the best encoder on all three scores, about 5 F1 points ahead of the next one, and the most stable across seeds. It is the main model for the consistency loss (step 3).
2. BERT is last on all three scores. RoBERTa and ModernBERT sit in between and swap places depending on the score: ModernBERT has the higher F1 (0.777 vs. 0.761), but RoBERTa is more consistent (SoftCons 0.818 vs. 0.788, HardCons 0.745 vs. 0.736). With three seeds, these gaps are within about two standard deviations, so call them a tie. At most, they hint that accuracy and consistency can rank models differently.
3. Every encoder beats both baselines on weighted F1 and HardCons, but none matches the longer-phrase rule on SoftCons (1.000). The rule is consistent by construction, because swapping the phrases swaps its answer. A system can get perfect SoftCons without understanding anything, so SoftCons has to be read together with HardCons and F1.
4. The rule's HardCons (0.614) is a high floor: BERT is only 8 points above it, and DeBERTa-v3 is 21 points above it.
5. Even DeBERTa-v3, which trains on both directions of every pair, gives incompatible answers for about 13% of dev pairs (1 − SoftCons, about 36 of 277 pairs). BERT does so for 23%. This is the gap the consistency loss targets.
6. SoftCons − HardCons is the share of pairs answered consistently but wrongly in both directions: about 4% of pairs for DeBERTa-v3 and 7% for BERT. Step 4 breaks these down.
7. The validation set was a good guide. For DeBERTa-v3 and ModernBERT, the validation F1 of the chosen setting is within 0.002 of the dev F1. For RoBERTa and BERT it is 0.018 and 0.026 higher, which is expected: the chosen setting is the best of 18 noisy validation scores (3 learning rates × 6 epochs), so its own score is slightly optimistic.
8. Tuning confirmed the starter kit's default: 2e-5, the kit's default learning rate, was also the best for DeBERTa-v3, and our dev F1 (0.829) matches a single run of the kit with its default settings (0.831).

**Failed run:** RoBERTa's seed-2 run never learned anything.

- Its training loss stayed at 1.36 for all six epochs. That is the loss of a model that only knows how often each label occurs; the other runs ended between 0.004 and 0.19.
- It predicted backward entailment for all 660 dev items, exactly like the majority-class baseline.
- Fine-tuning sometimes fails like this for some random seeds, especially on small datasets (Devlin et al., 2019; Mosbach et al., 2021). Mosbach et al. call a run failed when it does no better than the majority class, which is exactly what this run did.

Our rule is that a run that predicts the same label for every item has failed. The rule looks only at the predictions, never at the gold labels, so it doesn't select runs by their score. A failed run is reported, left out of the mean, and replaced by one more run with the next seed. So we trained a fourth RoBERTa run, with seed 4. It trained normally (dev F1 0.780, SoftCons 0.809, HardCons 0.758), and RoBERTa's row in the table averages seeds 1, 3 and 4. With the failed run included instead, RoBERTa's mean F1 over seeds 1–3 would be 0.544 ± 0.360. No other run failed.

**Grid edges:** the runner warns when the chosen setting is at the edge of the search grid.

- BERT and RoBERTa chose the largest learning rate, 5e-5. That's the top of the range the BERT authors recommend (Devlin et al., 2019), and RoBERTa's failed run happened at this rate, so we didn't try higher ones.
- DeBERTa-v3 and ModernBERT chose the last epoch, 6. DeBERTa-v3's validation F1 had levelled off (0.825 at epoch 5, 0.827 at epoch 6). ModernBERT's was still rising (0.769 → 0.778), so it might do better with longer training. We chose not to re-run it with more epochs, so mention this in Limitations. Suggested wording: "We capped training at six epochs. ModernBERT's validation score was still rising at that point, so its result may underestimate what it can reach with longer training."

**Compute:** all 25 training runs (12 tuning runs and 13 final runs) took 2.2 hours on the MacBook Air, 3–9 minutes per run depending on the model. The baselines take seconds.

**Files** (in `experiments/results/`):

- `summary.csv`: one row per model, with the chosen setting, its validation F1, the dev mean ± std, and the number of failed runs.
- `<model>/tuning.csv`: validation scores for every learning rate and epoch, for an appendix table or a learning-curve figure.
- `<model>/final.csv`: dev scores for each seed, with a `failed` column. RoBERTa's has four rows, with seed 2 marked as failed.
- `baselines/baselines.csv`: the two baselines.

**Reproduce:**

```
uv run python experiments/baselines.py
caffeinate -is uv run python experiments/run_model.py microsoft/deberta-v3-base
caffeinate -is uv run python experiments/run_model.py answerdotai/ModernBERT-base
caffeinate -is uv run python experiments/run_model.py bert-base-uncased
caffeinate -is uv run python experiments/run_model.py FacebookAI/roberta-base --seeds 1 2 3 4   # seed 4 replaces the failed seed 2
```

**Citations to add:** `custom.bib` only has the Related Work papers so far. Take the BibTeX entries from the ACL Anthology or arXiv:

- BERT: Devlin et al. (2019), "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding".
- RoBERTa: Liu et al. (2019), "RoBERTa: A Robustly Optimized BERT Pretraining Approach".
- DeBERTa-v3: He et al. (2023), "DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing".
- ModernBERT: Warner et al., "Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference".
- For the failed run: Mosbach et al. (2021), "On the Stability of Fine-tuning BERT: Misconceptions, Explanations, and Strong Baselines".
