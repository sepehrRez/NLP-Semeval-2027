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

**Final runs:** each model is retrained on the full training set with the chosen learning rate and epoch. Then, three different runs are performed with three different seeds (which sets the classifier's starting weights, the data order and dropout). Since the learning rated increased and decreases with the total amount of epochs, we will "lie" to the trainer and tell it we'll be running 6-epoch learning-rate schedule as the tuning runs, but we will stop at the chosen epoch. Each run is scored **once** on the official dev set. We report the mean ± standard deviation over the three seeds. The seeds are 1, 2 and 3. If a run fails to train (it predicts the same label for every item), we report it, leave it out of the mean and train one more run with the next seed (4) instead. This happened twice, both times for RoBERTa (see sections 3 and 4).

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

**Main results** on the official dev set. For the encoders, each cell is the mean ± standard deviation over seeds 1, 2 and 3. We trained each encoder twice with the same settings and seeds. The first training is the one this section was first written from. The second (section 4) also saved the probabilities that swap-and-average needs. This table uses the second training, so it matches the baseline rows of the ablation table in section 4. Training on the Apple GPU isn't exactly repeatable, so the two trainings differ slightly (section 4, **Reproducibility**).

| System | Learning rate | Epochs | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|---:|---:|
| Majority class | – | – | 0.129 | 0.000 | 0.000 |
| Longer phrase | – | – | 0.467 | 1.000 | 0.614 |
| BERT-base (uncased) | 5e-5 | 4 | 0.715 ± 0.013 | 0.764 ± 0.020 | 0.693 ± 0.010 |
| RoBERTa-base | 5e-5 | 6 | 0.743 ± 0.014 | 0.817 ± 0.012 | 0.733 ± 0.006 |
| ModernBERT-base | 2e-5 | 6 | 0.764 ± 0.016 | 0.789 ± 0.010 | 0.732 ± 0.012 |
| DeBERTa-v3-base | 2e-5 | 6 | 0.830 ± 0.003 | 0.868 ± 0.009 | 0.824 ± 0.009 |

**First training**, for an appendix table. It has the same settings and seeds. RoBERTa's seed-2 run failed in this training, so its row averages seeds 1, 3 and 4 (see **Failed run** below). The paper should say that each encoder was trained twice and that all tables in the main text use the second training.

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| BERT-base (uncased) | 0.722 ± 0.017 | 0.767 ± 0.008 | 0.694 ± 0.008 |
| RoBERTa-base (seeds 1, 3, 4) | 0.761 ± 0.018 | 0.818 ± 0.014 | 0.745 ± 0.012 |
| ModernBERT-base | 0.777 ± 0.017 | 0.788 ± 0.018 | 0.736 ± 0.022 |
| DeBERTa-v3-base | 0.829 ± 0.003 | 0.871 ± 0.006 | 0.827 ± 0.007 |

**What the main table shows:**

1. DeBERTa-v3 is the best encoder on all three scores, about 7 F1 points ahead of the next one, and the most stable across seeds. It is the main model for the consistency loss (section 4).
2. BERT is last on all three scores. RoBERTa and ModernBERT sit in between and swap places depending on the score: ModernBERT has the higher F1 (0.764 vs. 0.743), but RoBERTa has the higher SoftCons (0.817 vs. 0.789), and they tie on HardCons (0.733 vs. 0.732). The F1 gap is within noise, but the SoftCons gap isn't: all three RoBERTa runs beat all three ModernBERT runs. So accuracy and consistency can rank models differently.
3. Every encoder beats both baselines on weighted F1 and HardCons, but none matches the longer-phrase rule on SoftCons (1.000). The rule is consistent by construction, because swapping the phrases swaps its answer. A system can get perfect SoftCons without understanding anything, so SoftCons has to be read together with HardCons and F1.
4. The rule's HardCons (0.614) is a high floor: BERT is only 8 points above it, and DeBERTa-v3 is 21 points above it.
5. Even DeBERTa-v3, which trains on both directions of every pair, gives incompatible answers for about 13% of dev pairs (1 − SoftCons, about 37 of 277 pairs). BERT does so for 24%. This is the gap the consistency loss targets.
6. SoftCons − HardCons is the share of pairs answered consistently but wrongly in both directions: about 4% of pairs for DeBERTa-v3 and 7% for BERT. Step 4 breaks these down.
7. Validation scores were optimistic for three of the four models. For DeBERTa-v3, the validation F1 of the chosen setting (0.827) is close to its dev F1 (0.830). For ModernBERT, BERT and RoBERTa, validation is 0.014, 0.033 and 0.036 higher than dev. Both reasons are expected. The chosen setting is the best of 18 noisy validation scores (3 learning rates × 6 epochs), so its own score is optimistic. And a single run varies by about 0.015 F1 from seed to seed. The order of the models is the same on validation and dev, except that RoBERTa and ModernBERT, 0.002 apart on validation, swap places.
8. Tuning confirmed the starter kit's default: 2e-5, the kit's default learning rate, was also the best for DeBERTa-v3, and our dev F1 (0.830) matches a single run of the kit with its default settings (0.831).

**Failed run:** in the first training, RoBERTa's seed-2 run never learned anything.

- Its training loss stayed at 1.36 for all six epochs. That is the loss of a model that only knows how often each label occurs; the other runs ended between 0.004 and 0.19.
- It predicted backward entailment for all 660 dev items, exactly like the majority-class baseline.
- Fine-tuning sometimes fails like this for some random seeds, especially on small datasets (Devlin et al., 2019; Mosbach et al., 2021). Mosbach et al. call a run failed when it does no better than the majority class, which is exactly what this run did.

Our rule is that a run that predicts the same label for every item has failed. The rule looks only at the predictions, never at the gold labels, so it doesn't select runs by their score. A failed run is reported, left out of the mean, and replaced by one more run with the next seed. So we trained a fourth RoBERTa run, with seed 4. It trained normally (dev F1 0.780, SoftCons 0.809, HardCons 0.758), and RoBERTa's row in the first-training table averages seeds 1, 3 and 4. With the failed run included instead, RoBERTa's mean F1 over seeds 1–3 would be 0.544 ± 0.360. No other run in the first training failed. In the second training (the main table), all three RoBERTa runs trained normally. Section 4 reports one more failure, with the consistency loss.

**Grid edges:** the runner warns when the chosen setting is at the edge of the search grid.

- BERT and RoBERTa chose the largest learning rate, 5e-5. That's the top of the range the BERT authors recommend (Devlin et al., 2019), and RoBERTa's failed run happened at this rate, so we didn't try higher ones.
- DeBERTa-v3 and ModernBERT chose the last epoch, 6. DeBERTa-v3's validation F1 had levelled off (0.825 at epoch 5, 0.827 at epoch 6). ModernBERT's was still rising (0.769 → 0.778), so it might do better with longer training. We chose not to re-run it with more epochs, so mention this in Limitations. Suggested wording: "We capped training at six epochs. ModernBERT's validation score was still rising at that point, so its result may underestimate what it can reach with longer training."

**Compute:** the tuning and the first training, 25 training runs in all (12 tuning runs and 13 final runs), took 2.2 hours on the MacBook Air, 3–9 minutes per run depending on the model. The baselines take seconds.

**Files** (in `experiments/results/`):

- `summary.csv`: one row per model (and, from section 4, per condition), with the chosen setting, its validation F1, the dev mean ± std, and the number of failed runs.
- `<model>/tuning.csv`: validation scores for every learning rate and epoch, for an appendix table or a learning-curve figure.
- `<model>/final.csv`: the first training's dev scores for each seed, with a `failed` column. RoBERTa's has four rows, with seed 2 marked as failed. The main table's encoder rows come from `<model>-rerun/final.csv` (section 4).
- `baselines/baselines.csv`: the two baselines.

**Reproduce:**

```
uv run python experiments/baselines.py
caffeinate -is uv run python experiments/run_model.py microsoft/deberta-v3-base
caffeinate -is uv run python experiments/run_model.py answerdotai/ModernBERT-base
caffeinate -is uv run python experiments/run_model.py bert-base-uncased
caffeinate -is uv run python experiments/run_model.py FacebookAI/roberta-base   # in our first training seed 2 failed, and the runner added seed 4
```

These commands do the tuning and the first training. The main table's encoder rows come from the first part of `experiments/run_step3.sh` (section 4), which trains the chosen settings again.

**Citations to add:** `custom.bib` only has the Related Work papers so far. Take the BibTeX entries from the ACL Anthology or arXiv:

- BERT: Devlin et al. (2019), "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding".
- RoBERTa: Liu et al. (2019), "RoBERTa: A Robustly Optimized BERT Pretraining Approach".
- DeBERTa-v3: He et al. (2023), "DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing".
- ModernBERT: Warner et al., "Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference".
- For the failed run: Mosbach et al. (2021), "On the Stability of Fine-tuning BERT: Misconceptions, Explanations, and Strong Baselines".

## 4. Consistency loss and swap-and-average → System Overview, Results

**Two ways to make a pair's two answers agree.** Let p be the model's probabilities for a pair x = (A, B), and q its probabilities for the swapped pair x^r = (B, A). Both methods compare p with q after swapping q's forward and backward entries (Rev in the paper's label table).

- **Consistency loss (during training):** every training pair is also run through the model in the swapped order, created on the fly. The swapped pair needs no label. A penalty grows when p and the swapped q disagree. The loss treats negative/other as its own reverse, so it also covers the negative/other items, which appear in one order only.
- **Swap-and-average (at prediction time):** run the trained model on both orders, swap forward and backward in q, average it with p, and predict the label with the highest average. Nothing is retrained. The answer for (B, A) is then always the reverse of the answer for (A, B), so every pair is either right in both directions or wrong in both. One catch: a pair answered negative/other in both orders still counts as inconsistent for SoftCons, because negative/other has no reverse in the official scorer.

In the paper's notation (the label macros are already defined in `main.tex`):

```latex
\begin{align}
  \tilde{q}_\ell &= q_{\mathrm{Rev}(\ell)}, \quad \text{with } \mathrm{Rev}(\NEG) = \NEG \\
  \mathcal{L} &= \mathrm{CE}(p, y) + \lambda \cdot \tfrac{1}{2}\big[\mathrm{KL}(p \,\|\, \tilde{q}) + \mathrm{KL}(\tilde{q} \,\|\, p)\big] \\
  \hat{y} &= \arg\max_{\ell}\ \tfrac{1}{2}\big(p_\ell + \tilde{q}_\ell\big)
\end{align}
```

The penalty is averaged over the batch. Both orders go through the model in the same batch, and both get gradients. With λ = 0 the training is exactly the starter kit's.

**How it relates to Li et al. (2019):** they turn logic rules into extra training losses. Their symmetry rule is about contradiction: (P, H) is a contradiction if and only if (H, P) is. Their loss is |log c(P, H) − log c(H, P)|, where c is the probability of contradiction. They apply it to "mirrored" copies of the training pairs, which need no labels, and they chose λ by development accuracy only, as we do. Our loss differs in three ways:

1. In our rule, entailment changes direction when the phrases are swapped (forward ↔ backward). Contradiction keeps its label.
2. Our penalty compares the whole probability distributions, not the probability of one label.
3. SNLI and MultiNLI don't contain the mirrored pairs, so Li et al.'s mirrored copies were new to the model. DiCo-NLI's training data already has both orders of every related pair, with labels. So our loss only adds new information for the negative/other items (see point 6 below).

The idea for the last Related Work TODO, to write in your own words (it is in `main.tex` as a TODO; the pointer to the shortcut analysis can be added after step 4):

```latex
Our consistency loss applies the idea of \citet{li-etal-2019-logic} to DiCo-NLI's reversal rule: each training pair is also run in the opposite order, which needs no label, and a penalty grows when the two predictions break the rule. Unlike contradiction, which keeps its label when the sentences are swapped, entailment changes direction (forward becomes backward), and our penalty compares whole probability distributions rather than the probability of one label. We also enforce the rule at prediction time instead, by averaging the predictions for the two orders, and compare the two approaches.
```

**Tuning:** as in section 2: on the validation set, with seed 42, by weighted F1 only, never by the consistency scores. Each model keeps its learning rate from section 3. λ (0.1, 1 or 10) and the number of epochs (up to 6) are tuned. The chosen setting is then trained on the full training set with seeds 1, 2 and 3 and scored once on dev.

| Model | Learning rate | Chosen λ | Epochs | Validation F1 with the loss | Validation F1 without the loss |
|---|---:|---:|---:|---:|---:|
| BERT-base (uncased) | 5e-5 | 1 | 5 | 0.734 | 0.748 |
| RoBERTa-base | 5e-5 | 0.1 | 6 | 0.764 | 0.780 |
| ModernBERT-base | 2e-5 | 0.1 | 6 | 0.768 | 0.778 |
| DeBERTa-v3-base | 2e-5 | 1 | 5 | 0.831 | 0.827 |

The last two columns are both the best validation weighted F1 of a single training run on the train part, with seed 42 and the same learning rate, so the only difference between them is the loss. "With the loss" is the run with the chosen λ, at the epoch in the Epochs column. "Without the loss" is the section-3 tuning run (λ = 0), at its own best epoch: 4 for BERT and 6 for the others. So on validation, the loss beat training without it only for DeBERTa-v3, and only by 0.004. RoBERTa and ModernBERT chose the smallest weight (0.1) and the last epoch (6), which the runner flags as grid edges. A smaller weight would only move closer to λ = 0, which scored higher still, so we did not extend the grid.

**Baselines retrained:** the section-3 models weren't saved, and swap-and-average needs a trained model. So each model's section-3 setting was trained again with seeds 1, 2 and 3, this time saving the probabilities for both orders. The main table (section 3) and the ablation both use this second training. The first training differs slightly (see **Reproducibility**) and goes in an appendix.

**Ablation** on the official dev set, mean ± standard deviation over three seeds. Per model:

- **baseline:** the section-3 setting, retrained.
- **+ consistency loss:** trained with the loss.
- **+ swap-and-average:** the baseline models, predicting with swap-and-average.
- **+ both:** the consistency-loss models, predicting with swap-and-average.

The swap-and-average rows reuse the models of the rows above them, so they are paired comparisons. RoBERTa's consistency-loss rows average seeds 1, 2 and 4 (see **Failed run**).

| Model | Condition | λ | Epochs | Weighted F1 | SoftCons | HardCons |
|---|---|---:|---:|---:|---:|---:|
| BERT-base | baseline | – | 4 | 0.715 ± 0.013 | 0.764 ± 0.020 | 0.693 ± 0.010 |
| BERT-base | + consistency loss | 1 | 5 | 0.711 ± 0.023 | 0.780 ± 0.023 | 0.691 ± 0.028 |
| BERT-base | + swap-and-average | – | 4 | 0.723 ± 0.011 | 0.865 ± 0.025 | 0.751 ± 0.013 |
| BERT-base | + both | 1 | 5 | 0.708 ± 0.017 | 0.840 ± 0.013 | 0.720 ± 0.025 |
| RoBERTa-base | baseline | – | 6 | 0.743 ± 0.014 | 0.817 ± 0.012 | 0.733 ± 0.006 |
| RoBERTa-base | + consistency loss | 0.1 | 6 | 0.754 ± 0.013 | 0.817 ± 0.009 | 0.739 ± 0.009 |
| RoBERTa-base | + swap-and-average | – | 6 | 0.764 ± 0.014 | 0.898 ± 0.009 | 0.795 ± 0.015 |
| RoBERTa-base | + both | 0.1 | 6 | 0.762 ± 0.017 | 0.878 ± 0.015 | 0.779 ± 0.015 |
| ModernBERT-base | baseline | – | 6 | 0.764 ± 0.016 | 0.789 ± 0.010 | 0.732 ± 0.012 |
| ModernBERT-base | + consistency loss | 0.1 | 6 | 0.762 ± 0.015 | 0.769 ± 0.013 | 0.714 ± 0.020 |
| ModernBERT-base | + swap-and-average | – | 6 | 0.770 ± 0.010 | 0.901 ± 0.008 | 0.795 ± 0.009 |
| ModernBERT-base | + both | 0.1 | 6 | 0.767 ± 0.021 | 0.848 ± 0.006 | 0.767 ± 0.018 |
| DeBERTa-v3-base | baseline | – | 6 | 0.830 ± 0.003 | 0.868 ± 0.009 | 0.824 ± 0.009 |
| DeBERTa-v3-base | + consistency loss | 1 | 5 | 0.821 ± 0.009 | 0.890 ± 0.004 | 0.836 ± 0.006 |
| DeBERTa-v3-base | + swap-and-average | – | 6 | 0.828 ± 0.002 | 0.911 ± 0.002 | 0.848 ± 0.006 |
| DeBERTa-v3-base | + both | 1 | 5 | 0.823 ± 0.006 | 0.917 ± 0.014 | 0.851 ± 0.008 |

**What the table shows:**

1. **Swap-and-average helps every model.** It raised SoftCons by 4 to 11 points and HardCons by 2 to 6 points, and it raised both in every one of the 24 runs it was applied to. Weighted F1 barely moved (−0.002 to +0.020).
2. **Where its HardCons gain comes from.** Swap-and-average only changes pairs whose two answers disagree. It never turned a pair that was right in both directions into a wrong one. In the baseline runs, for pairs with one direction right and the other wrong, it picked the right answer 50% of the time for DeBERTa-v3, 56% for ModernBERT, 62% for BERT and 69% for RoBERTa. Each pair it fixes adds one HardCons pair, and each one it gets wrong costs one correct item, which is why HardCons rises much more than F1.
3. **The loss makes the answers agree more, but not more correct.** The consistency-loss models had fewer pairs with one direction right and the other wrong than the baseline models: 40% fewer for DeBERTa-v3, 37% for BERT, 21% for RoBERTa and 18% for ModernBERT. (These are separately trained models, so this compares counts, not the same pairs before and after.) Agreement alone can't make answers right: the loss never sees which direction is correct, it only rewards agreement. Simple counting shows what to expect. On related pairs, the number of correct answers is 2 × (pairs right in both directions) + 1 × (pairs right in one). If that number stays the same, then for every disagreement that becomes a pair right in both directions, another must become a pair wrong in both. That is what happened for DeBERTa-v3 and RoBERTa, whose correct answers on the 554 related items barely changed (per run, 470 → 471 and 431 → 429). DeBERTa-v3 ended up with about 3 more pairs right in both directions and 2 more wrong in both (HardCons +1.2 points), and RoBERTa with 2 and 4. BERT and ModernBERT also lost correct answers (410 → 399 and 437 → 421) while giving more negative/other answers on related items (point 6). So their fewer disagreements turned almost entirely into pairs wrong in both directions, and HardCons didn't improve. Their F1 still barely moved, because they also got more of the 106 negative/other items right (+5 and +11 per run). The same counting explains swap-and-average: for DeBERTa-v3 it resolved exactly half of the disagreements correctly, so its F1 stayed the same.
4. **DeBERTa-v3 is the only clear gain from the loss.** Its SoftCons rose from 0.868 to 0.890, and all three of its consistency-loss runs scored above all six of its baseline runs (both trainings). Its F1 dropped slightly (0.830 to 0.821), mostly because of one run (seed 2: 0.811). BERT's SoftCons gain (+0.016) is within noise, RoBERTa's SoftCons didn't change, and ModernBERT's fell by 0.020.
5. **Combining both adds nothing.** On top of swap-and-average, the loss gave the same scores for DeBERTa-v3 (SoftCons +0.006, HardCons +0.002) and lower ones for the other three (SoftCons −0.019 to −0.053, HardCons −0.017 to −0.031). The reason is negative/other. After swap-and-average, the only pairs SoftCons still counts as inconsistent are those answered negative/other in both orders, so 1 − SoftCons in those rows is exactly their share. The loss raised that share for ModernBERT (10% to 15% of pairs), BERT (13% to 16%) and RoBERTa (10% to 12%), and lowered it slightly for DeBERTa-v3 (9% to 8%).
6. **Why the loss can push towards negative/other** (a likely explanation, not tested directly). Every related pair is already in the training data in both orders, each with its correct label, so for those pairs the loss mostly repeats what cross-entropy already teaches. The only new information it adds is about the 478 negative/other items, which appear in one order only: their swapped copies should be negative/other too. In effect, the model trains on twice as many negative/other examples. The loss counts "negative/other in both orders" as consistent, which is logically right, but SoftCons counts it as inconsistent on a related pair, so the loss can't discourage that error. On dev, without swap-and-average, the loss made three models answer negative/other more often on the 554 items that have a relation: on average 75 to 91 items for BERT, 60 to 69 for RoBERTa and 61 to 82 for ModernBERT. DeBERTa-v3 did so slightly less often (51 to 46). At λ = 10 the validation runs went the other way, with fewer negative/other answers, so the effect depends on the weight; step 4 looks at this.
7. **Prediction time beat training time.** Enforcing the reversal rule at prediction time worked better than teaching it during training, and it is cheaper. Swap-and-average needs no retraining or tuning, only a second pass over the test set. The loss makes each training epoch about 1.8 times as long and needs a search over λ. This is the main discussion point for the paper.

The pair-level numbers in points 2, 3 and 6 are computed by `experiments/analysis.py`, in `pairs.csv` and `swapavg_changes.csv` (section 5).

**Failed run:** RoBERTa with the consistency loss, seed 3, never learned anything. Its training loss stayed at about 1.36 for all six epochs, and it predicted forward entailment for all 660 dev items. Under our rule (section 3), it is reported, left out of the mean and replaced by seed 4.

- With swap-and-average, this run scored SoftCons 0.971 (HardCons 0.372, F1 0.234): averaging the two orders turned its constant guesses into mirrored forward/backward answers. It's another example of a high SoftCons that means nothing.
- The failures aren't tied to a seed. RoBERTa's seed 2, which failed in the first training, trained normally in the second (dev F1 0.748). Seed 3, which failed here, was fine in both trainings of the baseline. Of the 11 RoBERTa final runs (two trainings of the baseline, plus the consistency loss), 2 failed, both at learning rate 5e-5. None of the other 27 final runs failed.

One tuning run also fell into the "equivalence for everything" solution the plan warned about. RoBERTa with λ = 1 predicted backward entailment for every validation item after epoch 1, then equivalence for every item after epoch 2 (SoftCons 1.000, F1 0.110). It never recovered: its best validation F1 was 0.358, and it never predicted negative/other. Validation chose λ = 0.1 for RoBERTa, so this run doesn't affect any reported result.

**Reproducibility:** the second training used the same code, settings and seeds as the first (section 3), but only one of the twelve runs reproduced its first-training scores exactly (DeBERTa-v3, seed 1). The others differed by up to 0.022 F1. Each model's mean F1 moved by 0.002 (DeBERTa-v3) to 0.018 (RoBERTa), about one standard deviation or less. The reason: on the Apple GPU, PyTorch has no deterministic version of some operations (it warns about this for the backward pass of the embedding layer), so training isn't exactly repeatable even with a fixed seed. For the paper, mention this in Experimental Setup, and treat differences below about 0.02 F1 as within what retraining alone produces. This is also why every table in the main text uses the second training: the main table and the ablation then show the same baseline runs.

**For the paper's tables and sections:**

- **Already in `main.tex`:**
  - the idea for the Related Work paragraph on Li et al., inside a TODO for you to write in your own words;
  - the equations, in the System Overview subsection now called "Enforcing the Reversal Rule" (explaining them in words is still a TODO);
  - the main results table and the 2 × 2 ablation table, both filled in from the second training. In the compiled paper they are Tables 3 and 4, because the label and data tables come first.
  - The AI statement in the Acknowledgments now covers this.
- In Experimental Setup, say that each encoder was trained twice with the same settings and seeds, and that all tables in the main text use the second training. Put the first training (section 3) in an appendix.
- We dropped the skeleton's "Our system" row from the main table. Dev is our test set, so naming whichever combination scored best on dev would overstate it. The main table compares the baselines and the encoders, and the ablation table presents the method. (If we later submit to the real SemEval test phase, that is when to pick a single system.)
- For Limitations: λ was tuned with one seed, and two models chose the edge of the λ grid. RoBERTa at 5e-5 is unstable (2 of 11 final runs failed). Training on the Apple GPU isn't exactly repeatable.

**Compute:** step 3 trained 37 models (12 tuning runs and 25 final runs, including RoBERTa's replacement run) in 4 h 54 min. The loss makes each epoch about 1.8 times as long, because every batch also goes through the model in the swapped order. Swap-and-average costs one extra pass over the test set, which takes seconds.

**Files** (in `experiments/results/`):

- `summary.csv`: the rows `<model>-rerun` (the retrained baseline) and `<model>-consistency`. `consistency_weight` is λ (0 means no loss), and the `swapavg_*` columns hold the swap-and-average scores.
- `<model>-rerun/final.csv` and `<model>-consistency/final.csv`: dev scores per seed, as is and with swap-and-average, plus the `failed` column.
- `<model>-consistency/tuning.csv`: validation scores for every λ and epoch, for a λ trade-off figure in step 4.
- `final_seed<N>/` in each of those folders: the predictions, `probabilities_test_*.csv` (the probabilities for both orders) and `swapavg_predictions_test.csv`.
- `run_step3.log`: the log of the whole run.

**Reproduce:** `caffeinate -is bash experiments/run_step3.sh` takes about 5 hours on the M4 and resumes if interrupted. Because GPU training isn't exactly repeatable, a re-run gives slightly different numbers.

## 5. Analysis → Analysis section

**What it is:** `experiments/analysis.py` reads the saved dev predictions of every final run and writes tables and one figure to `experiments/results/analysis/`. It needs no training and runs in seconds. It covers 48 runs (4 models × 4 conditions × 3 seeds), and it checks its pair counts against the official SoftCons and HardCons for every one. Counts are means per run. The subsections below follow the paper's Analysis section. Unless a table says otherwise, the numbers are for the baseline condition (the main table's runs).

### Error Analysis

Per-label F1 (`per_label.csv`, which also has precision and recall for every condition):

| Model | Forward | Backward | Equivalence | Negative/other |
|---|---:|---:|---:|---:|
| BERT-base | 0.822 | 0.804 | 0.629 | 0.503 |
| RoBERTa-base | 0.830 | 0.830 | 0.692 | 0.518 |
| ModernBERT-base | 0.843 | 0.832 | 0.724 | 0.563 |
| DeBERTa-v3-base | 0.886 | 0.897 | 0.805 | 0.652 |

Kinds of errors (`error_types.csv`). Every wrong answer falls in exactly one group:

| Model | Errors per run | Relation missed | Relation invented | Equivalence vs. entailment | Direction swapped |
|---|---:|---:|---:|---:|---:|
| BERT-base | 189 | 40% | 24% | 34% | 3% |
| RoBERTa-base | 171 | 35% | 28% | 36% | 1% |
| ModernBERT-base | 158 | 39% | 26% | 32% | 4% |
| DeBERTa-v3-base | 114 | 45% | 26% | 26% | 3% |

"Relation missed" means answering negative/other on an item that has a relation. "Relation invented" means answering a relation on a negative/other item.

1. Negative/other is the hardest label for every model, then equivalence. The two entailment labels are the easiest.
2. Most errors involve negative/other: 63–64% for BERT, RoBERTa and ModernBERT, and 71% for DeBERTa-v3. Most of the rest confuse equivalence with entailment.
3. The direction is almost never wrong. Answering forward for backward, or the reverse, is only 1–4% of the errors.
4. **Figure:** `confusion_deberta.pdf`, the DeBERTa-v3 baseline's confusion matrix. It is already in `main.tex` as the Error Analysis figure (`fig:confusion`), and its caption is a TODO for you. `analysis.py` saves it to `starter_kit/paper/figures/`; upload that folder to Overleaf too. Its rows are the gold labels, with the three seeds pooled, and each cell is the share of that row. It shows 87% of forward and 88% of backward items right, 78% of equivalence and 72% of negative/other. Equivalence's largest error is answering negative/other (14%). Only 1% of entailment items get the direction swapped.

### Consistency Failures

`inconsistency_types.csv` sorts the pairs that SoftCons counts as inconsistent:

| Model | Inconsistent pairs | Negative/other both ways | Logically incompatible | of which: negative/other one way | equivalence vs. entailment | same direction both ways |
|---|---:|---:|---:|---:|---:|---:|
| BERT-base | 65.3 | 25.7 | 39.7 | 23.7 | 10.7 | 5.3 |
| RoBERTa-base | 50.7 | 20.7 | 30.0 | 18.3 | 10.7 | 1.0 |
| ModernBERT-base | 58.3 | 19.7 | 38.7 | 21.3 | 16.0 | 1.3 |
| DeBERTa-v3-base | 36.7 | 21.0 | 15.7 | 9.0 | 6.3 | 0.3 |

5. **Most of what SoftCons counts as inconsistent isn't a contradiction.** For every model, the biggest single group is "negative/other in both orders": the model sees no relation either way. That is logically consistent, but SoftCons counts it as inconsistent because every pair it scores has a relation, so these pairs are wrong in both directions. For DeBERTa-v3 it is 21 of its 37 inconsistent pairs per run (57%).
6. The genuinely contradictory answers are mostly a relation seen in one order but not the other ("negative/other one way"), then equivalence in one order and entailment in the other. Entailment in the same direction both ways, which claims each phrase entails the other without calling it equivalence, is rare: 0.3 to 5 pairs per run.
7. **This explains the ablation (section 4).** The consistency loss cut the logically incompatible pairs for every model, per run: BERT 40 → 24, RoBERTa 30 → 25, ModernBERT 39 → 32, DeBERTa-v3 16 → 10. But for BERT, RoBERTa and ModernBERT it added more "negative/other both ways" pairs (26 → 37, 21 → 25, 20 → 32). The loss treats those as consistent; SoftCons doesn't. Swap-and-average removes every logically incompatible pair by construction, so only "negative/other both ways" is left.
8. `pairs.csv` (how each pair is answered, per condition) and `swapavg_changes.csv` (which pairs swap-and-average changes) hold the counts behind section 4's points 2, 3 and 6.

### Shortcuts

The longer-phrase rule is right on 340 of the 554 related dev items (61%) and wrong on 214. The items where it is wrong are 118 equivalence items whose phrases differ in length, and 96 entailment items. Of those 96, 84 have phrases of the same length, so the rule says equivalence, and in only 12 does the shorter phrase entail the longer one (`shortcut_items.csv`). So in this data, when one phrase entails another and the lengths differ, the longer one is the entailing phrase in 284 of 296 cases. Equivalence is harder for every model, so `shortcut.csv` compares within each gold label:

| Model | Entailment, rule right (284) | Entailment, rule wrong (96) | Equivalence, rule right (56) | Equivalence, rule wrong (118) | Gives the rule's wrong answer |
|---|---:|---:|---:|---:|---:|
| BERT-base | 0.863 | 0.694 | 0.304 | 0.689 | 13% |
| RoBERTa-base | 0.865 | 0.670 | 0.560 | 0.760 | 14% |
| ModernBERT-base | 0.874 | 0.722 | 0.518 | 0.766 | 12% |
| DeBERTa-v3-base | 0.894 | 0.833 | 0.714 | 0.814 | 8% |

The first four columns are accuracy. The last is the share of the 214 rule-wrong items on which the model gives the same wrong answer as the rule.

9. On entailment items, every model does worse where the rule is wrong, which mostly means phrases of the same length. The drop is 15–20 points for BERT, RoBERTa and ModernBERT and 6 points for DeBERTa-v3. That fits the weaker encoders partly relying on phrase length to spot entailment. But same-length entailments may also be harder for other reasons (for example "five dead" → "four dead"), so don't present it as proof.
10. Equivalence goes the other way: every model does worse on equivalence pairs of the same length, where the rule is right, than on pairs of different lengths. Length doesn't explain the equivalence errors; something else does. Only 56 items have this property, so treat it with care.
11. Where the rule is wrong, the models give its wrong answer only 8% (DeBERTa-v3) to 14% (RoBERTa) of the time. All four learned much more than the shortcut, DeBERTa-v3 most clearly.

### Example errors (in the Error Analysis subsection)

We dropped the plan to tag 50 errors by hand, and the paper's Manual Inspection subsection with it. Instead, the Error Analysis subsection shows three example errors (`tab:examples`, already in `main.tex`; its caption is a TODO), one for each main error type. All three are errors that the DeBERTa-v3 baseline makes with every seed. We picked them from `errors_for_review.csv`, a random sample (fixed seed 42) of 50 of the 82 dev items it gets wrong with all three seeds, and skipped items whose gold label looked debatable.

1. **Relation missed:** "of Texas fertiliser plant blast" → "in Texas fertilizer plant blast". Gold: equivalence. DeBERTa-v3 says negative/other with every seed, though the phrases differ only in a spelling ("fertiliser") and a preposition. Two of the three seeds also say negative/other for the reverse order, so for them it is one of the "negative/other both ways" pairs that SoftCons counts as inconsistent (point 5). The longer-phrase rule gets this one right: the phrases have the same length, so it says equivalence.
2. **Relation invented:** "Muslim Brotherhood Supreme Guide" → "Muslim Brotherhood group". Gold: negative/other (the leader is not the group). DeBERTa-v3 says forward entailment with every seed. That is also the longer-phrase rule's answer: the phrases share most of their words, and the first is longer.
3. **Equivalence vs. entailment:** "at the train station" → "at the station". Gold: forward entailment (a train station is a kind of station). DeBERTa-v3 says equivalence with every seed, in both orders. The two answers agree, so SoftCons counts the pair as consistent, but it is wrong in both directions. The longer-phrase rule would have been right here.

`errors_for_review.csv` gives, for each of the 50 items, the two phrases, the gold label, each seed's prediction, the model's confidence, the reverse item's gold label and prediction, the rule's answer and swap-and-average's answer. Use it if you want to swap an example. The three are listed in `EXAMPLE_ERRORS` in `analysis.py`, which writes their table rows to `paper_tables.tex`.

### λ and seeds (for Results or an appendix)

12. **λ trade-off** (`lambda_tradeoff.csv`, validation, one run per weight with seed 42; λ = 0 is the section-3 tuning run):
    - At λ = 10, validation SoftCons was the highest of all weights for DeBERTa-v3 (0.922, vs. 0.865 without the loss), BERT (0.865 vs. 0.818) and ModernBERT (0.854 vs. 0.823). But F1 dropped to 0.811, 0.683 and 0.652.
    - Small weights pushed towards negative/other: at λ = 0.1, all four models answered it more often than without the loss (for example ModernBERT 16% → 20% of validation items). At λ = 10, all four answered it less often (13–15%, close to the true share of 16%). This matches section 4, point 6.
13. **Seed spread** (`seed_spread.csv`, lowest and highest dev score per model and condition):
    - DeBERTa-v3 is the most stable model: its baseline F1 varies by 0.006 across seeds, against 0.025–0.031 for the other three.
    - The consistency loss made runs less stable for BERT (F1 range 0.025 → 0.045) and DeBERTa-v3 (0.006 → 0.017).

**Reproduce:** `uv run python experiments/analysis.py`. It needs the step-2 and step-3 results and the baselines, and matplotlib, which the project now lists as a dependency, for the figure. It also writes the rows of the paper's two result tables (`paper_tables.tex`). [`experiments/README.md`](README.md) lists every command in order, and where each number in the paper comes from.
