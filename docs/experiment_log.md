# Experiment log

Provenance of each number is tagged:

- **[notebook]** recorded in the final notebook's own markdown or saved cell outputs (section numbers refer to the notebook).
- **[owner notes]** taken from the author's experiment notes from the Colab runs. These were not saved as notebook outputs, so
  they cannot be re-derived from this repository.

## 1. OOF AUC progression across Colab runs

| Run | OOF AUC | Notes |
|---|---|---|
| 1 | 0.7612 | Earlier run [owner notes] |
| 2 | 0.76395 | [owner notes] |
| 3 | 0.76406 | [owner notes] |
| 4 (final) | **0.76402** | 4-model rank blend, 102 features. Confirmed in the notebook's saved output (section 6) |

Runs 3 and 4 differ by 0.00004. GPU training is not bit-reproducible (see methodology), so this difference is consistent with
run-to-run noise, but it was not separately measured. The per-run changes between runs 1 to 3 are not recorded in this repo.

## 2. Feature and model experiments recorded in the notebook (section 4)

Fast LightGBM, same 5 folds, reference set of 84 features scoring 0.75866 OOF AUC. **[notebook]**

| Experiment | OOF AUC | Outcome |
|---|---|---|
| Frequency encodings of amounts | 0.75872 | no gain |
| + EXT_1/3 imputation | 0.76041 | gain |
| + EXT_2 imputation too | 0.76116 | gain |
| + filled-EXT aggregates | 0.76075 | lower than the previous row on its own; aggregates are part of the final feature set and of the best configuration below |
| + SVD / KMeans structure features | 0.76068 | no gain on top of the above |
| Imputation + aggregates with shallow trees (`num_leaves=8`, `min_child_samples=300`, `feature_fraction=0.4`) | **0.76150** | best; shallow trees adopted |
| Extra EXT cross-ratios, age-at-event features, combined categoricals, target encoding, `extra_trees` | no gain or worse | dropped |

Other model families tested for the blend **[notebook]**:

| Model | Standalone OOF AUC | Effect on blend | Decision |
|---|---|---|---|
| ExtraTrees | 0.743 | +0.0001 | dropped |
| MLP | 0.735 | +0.00003 | dropped |
| Binned logistic regression | 0.748 (0.75243 in the final run with 102 features) | +0.0006 | kept |

Other recorded effects **[notebook decision log]**: EXT_SOURCE imputation with residuals about +0.002 AUC; shallower trees
about +0.0007; 3-seed averaging about +0.0002.

## 3. Final-run results by stage **[notebook, executed outputs]**

| Stage | OOF AUC |
|---|---|
| LightGBM (Optuna-tuned, 3 seeds) | 0.76248 |
| CatBoost GPU (Optuna-tuned, 3 seeds) | 0.76175 |
| XGBoost GPU (Optuna-tuned, 3 seeds) | 0.76373 |
| Binned logistic regression | 0.75243 |
| Equal-weight rank blend | 0.76328 |
| Tuned-weight rank blend | 0.76402 |
| LightGBM stacker (separate CV) | 0.76362, not used (needs > blend + 0.0003) |

Optuna effect on the tuning fold (fold 0), best vs enqueued start point: LightGBM 0.76106 vs 0.75943, CatBoost 0.76045 vs 0.75869,
XGBoost 0.76205 vs 0.76072. Because the searches used fold 0's labels, OOF numbers carry a small optimistic bias.

## 4. Additional experiments from the author's notes **[owner notes]**

| Experiment | Result | Decision |
|---|---|---|
| About 40 experiment trials in total (features, models, constraints) | None added more than 0.0003 AUC once EXT_SOURCE imputation was in | stop feature work |
| Monotone constraints | +0.0001 (within noise) | not adopted |
| Advanced monotone constraints | 0.76161 (worse) | not adopted |
| Pairwise EXT-bin logistic regression | 0.75564 standalone vs 0.75246 baseline LR; +0.00015 in the blend | gain too small to justify the added complexity; the final notebook keeps the plain binned LR |

## 5. Plateau analysis

After the EXT_SOURCE imputation features were added, every further idea moved the OOF AUC by 0.0003 or less, which is
about the size of seed and fold noise on 171k rows with 8% positives (a single 70/30 split varied by 0.002 to 0.004,
and the final two runs differ by 0.00004). Reasons this looks like a data ceiling rather than a modelling gap, as the
author interprets it:

1. **Information is concentrated in three columns.** The three `EXT_SOURCE` scores carry most of the signal (raw correlations of
   -0.15 to -0.18 with `TARGET`, and the top final features are all EXT-derived). Other columns are weak individually.
2. **Only the application table is available.** The original Kaggle competition provided bureau, previous-application,
   installment and credit-card history; the course subset has none of these, and external data is prohibited. The aggregates
   that win in the full Kaggle problem cannot be built here.
3. **Model diversity adds little.** Three boosters plus a linear model in the blend yield only +0.0003 over the best single
   model (0.76402 vs 0.76373 for XGBoost); the stacker was worse than the plain blend; extra families (ExtraTrees, MLP) added at most 0.0001.
4. **Heavily regularised models win.** Tuning kept pushing toward shallow trees (LightGBM `num_leaves=4`, CatBoost `depth=3`),
   which is typical of a weak-signal, noisy target.

Items 1 and 3 are supported by notebook outputs. Item 2 is a statement about the data provided; the comparison to the original
competition's tables comes from the course README. The overall "ceiling" conclusion is an interpretation, not a proven bound.

## 6. What worked and what did not

**Worked:** unsupervised EXT_SOURCE imputation with residuals (largest single gain), shallow regularised trees, stratified
5-fold OOF validation, Optuna tuning (starting from the previous settings), multi-seed averaging, rank-averaged blend with
OOF-tuned weights, a binned logistic regression for diversity, a 50/50 fold-model / full-refit test prediction.

**Did not help:** frequency encodings, SVD and KMeans structure features, target encoding, `extra_trees`, extra EXT cross-ratios,
ExtraTrees and MLP in the blend, stacking on top of the blend, monotone constraints.
