# Methodology

This document describes what the final notebook (`GCI_World_2026_Submission1.ipynb`) actually does.
All numbers are taken from the notebook's saved outputs from the final Google Colab run (T4 GPU) unless
stated otherwise. Section numbers (e.g. "5.1") refer to the notebook's own sections.

## 1. Problem and data

- **Task:** predict the probability that a loan applicant has payment difficulties (`TARGET = 1`).
- **Metric:** ROC-AUC between predicted probabilities and the true labels. Only the ranking of predictions
  matters, so the submission contains probabilities (here, rank-blended scores in (0, 1]), never hard labels.
- **Data:** a single application-level table per customer, no history tables.

| Item | Value (from notebook outputs) |
|---|---|
| Train | 171,202 rows x 34 columns (`SK_ID_CURR`, 32 features, `TARGET`) |
| Test | 61,500 rows x 33 columns |
| Default rate | 8.07% (imbalanced) |
| Column types | 16 float, 10 int, 8 categorical (cardinality 2 to 58) |
| Strongest raw signals | `EXT_SOURCE_3` (corr -0.178), `EXT_SOURCE_2` (-0.163), `EXT_SOURCE_1` (-0.154), `DAYS_BIRTH` (+0.080) |
| Missingness | `EXT_SOURCE_1` 69.5%, `OWN_CAR_AGE` 66.0%, `EXT_SOURCE_3` 31.9%, bureau-request columns 13.5%, `EXT_SOURCE_2` 0.2% |
| Anomaly | `DAYS_EMPLOYED == 365243` in 18.0% of rows (placeholder, default rate 5.42% vs 8.66% elsewhere) |

![Target balance and EXT_SOURCE distributions](figures/eda_target_and_ext_sources.png)

*Figure: target balance and class-conditional densities of `EXT_SOURCE_2` and `EXT_SOURCE_3`, exported from the
notebook's section 3 output.*

## 2. Pipeline overview

```mermaid
flowchart TD
    A[train.csv + test.csv] --> B[Concatenate feature columns<br/>no TARGET]
    B --> C[Cleaning + ratio / time / EXT features<br/>engineer]
    C --> D[Peer-group statistics<br/>add_group_features]
    D --> E[Unsupervised EXT_SOURCE imputation<br/>add_ext_features<br/>102 features total]
    E --> F[Stratified 5-fold CV, seed 42]
    F --> G1[LightGBM CPU<br/>Optuna 20 trials x 3 seeds]
    F --> G2[CatBoost GPU<br/>Optuna 12 trials x 3 seeds]
    F --> G3[XGBoost GPU<br/>Optuna 15 trials x 3 seeds]
    F --> G4[Binned logistic regression]
    G1 --> H[Rank transform<br/>OOF and test]
    G2 --> H
    G3 --> H
    G4 --> H
    H --> I[Nelder-Mead weights on OOF AUC]
    I --> J{LGB stacker CV AUC<br/>beats blend by 0.0003?}
    J -- no, 0.76362 vs 0.76402 --> K[Rank blend]
    J -- yes --> L[Stack]
    K --> M[output/submission.csv]
    L --> M
```

## 3. Preprocessing and feature engineering (notebook section 4)

Everything is a deterministic function of the row, plus *unsupervised* statistics computed over the feature
columns of train and test together. `TARGET` is never used in feature construction, so there is no target leakage.
Train and test are engineered jointly (concatenated) so group statistics and category levels are consistent.

The raw 32 feature columns become **102** columns: 70 engineered features on top of the originals.
(The "reference" feature set before EXT imputation had 84 columns; the imputation block adds 18.)

| Group | Count | Examples |
|---|---|---|
| Cleaning | 1 new column | `DAYS_EMPLOYED` 365243 -> NaN plus `DAYS_EMPLOYED_ANOM` flag; `CODE_GENDER == "XNA"` -> NaN; `OWN_CAR_AGE >= 60` -> NaN |
| Affordability ratios | 13 | `CREDIT_INCOME`, `ANNUITY_INCOME`, `CREDIT_TERM` (annuity / credit), `CREDIT_MONTHS`, `CREDIT_GOODS`, `GOODS_INCOME`, per-person and per-child income / annuity, log income / credit |
| Time features | 9 | `AGE_YEARS`, `EMPLOYED_YEARS`, ratios of employment / phone change / ID publish / registration to age, `CREDIT_PER_AGE`, `INCOME_PER_AGE` |
| EXT_SOURCE aggregates and interactions | 11 | `EXT_MEAN/MIN/MAX/STD/PROD`, weighted mean `EXT_W`, `EXT_NAN_CNT` (number of missing scores), `EXT2_X_EXT3`, EXT mean x credit term / age / employment |
| Bureau requests | 2 | `BUREAU_REQ_SUM`, `BUREAU_REQ_NAN` |
| Round-amount flags | 3 | credit / goods price divisible by 1,000 or 10,000 |
| Peer-group statistics | 13 | category frequency, income relative to occupation / education median, EXT mean relative to occupation / education / income-type mean, credit and age relative to organization type |
| EXT_SOURCE imputation | 18 | per score: prediction, filled value, residual; plus aggregates and interactions of the three filled scores |

### Unsupervised EXT_SOURCE imputation

`EXT_SOURCE_1/2/3` are the dominant signals and are missing for 70% / 0.2% / 32% of rows. Tree models handle NaN
natively and the missingness itself is informative, so the **raw columns keep their NaNs**. In addition:

1. For each EXT score, a LightGBM *regressor* (learning rate 0.1, 31 leaves, `min_child_samples=100`, 300 rounds)
   predicts it from all non-EXT columns plus the other two EXT scores. The target is not an input.
2. Rows where the score is known get **4-fold out-of-fold** predictions, so a value never predicts itself. Rows with a
   missing score get the average of the four fold models.
3. Three features are added per score: the prediction (`*_PRED`), the filled value (`*_FILLED`), and the residual
   (`*_RESID`, actual minus expected, i.e. how much better or worse than comparable customers the bureau score is).
4. Aggregates and interactions of the three filled scores (mean, min, max, std, product, weighted mean, times credit term /
   age / credit-income) are added.

The notebook records this as the strongest feature addition found (about +0.002 AUC in testing). In the final LightGBM
gain importance the top features are `EXT_FILLED_MEAN`, `EXTF_W`, `EXTF_PROD`, `EXT_MEAN`, `EXT_SOURCE_3_PRED`, then
`ORGANIZATION_TYPE`.

### What was deliberately not done

- No target encoding (needs nested folds to avoid label leakage; native categorical handling already works).
- No resampling or class weights (AUC depends only on ranking).
- No scaling or one-hot for tree models; categoricals are passed natively (CatBoost gets strings with an explicit
  `"missing"` level).

## 4. Validation (section 5)

A single 70/30 split is noisy on 8%-positive data: the notebook records AUC moving by roughly 0.002 to 0.004 with the
split, as large as the gains being chased. The pipeline therefore uses **stratified 5-fold CV** (`random_state=42`).
Every training row receives an out-of-fold (OOF) prediction, and the OOF AUC is the trusted local score. The public
leaderboard scores only a subset of the test data, so CV is trusted over it.

## 5. Models, tuning and seed averaging

All three gradient-boosting models use shallow, strongly regularised trees (the signal is weak and noisy), a low
learning rate with early stopping on the validation fold, and are averaged over **3 seeds** (42, 43, 44).

| Model | Hardware | Optuna trials (TPE, seed 42) | Tuning-fold AUC (best vs start point) | Final learning rate | Tuned parameters (selected) | OOF AUC (5 folds x 3 seeds) |
|---|---|---|---|---|---|---|
| LightGBM | CPU | 20 | 0.76106 vs 0.75943 | 0.03 | `num_leaves=4`, `min_child_samples=64`, `feature_fraction=0.35` | **0.76248** |
| CatBoost | GPU | 12 | 0.76045 vs 0.75869 | 0.05 | `depth=3`, `l2_leaf_reg=3.0`, `random_strength=3.5` | **0.76175** |
| XGBoost | GPU | 15 | 0.76205 vs 0.76072 | 0.03 | `max_depth=4`, `min_child_weight=5.7`, `gamma=1.93`, `reg_alpha=7.0` | **0.76373** |
| Binned logistic regression | CPU | none (`C=0.05`) | n/a | n/a | 20 quantile bins per numeric feature, NaN indicator flags, one-hot categoricals | **0.75243** |

**Optuna scheme.** The previous hand-picked settings are enqueued as trial 0, so the tuned result cannot be worse than
them on the tuning fold. Tuning uses a faster learning rate (0.06 / 0.08) than the final runs.

**Selection-bias caveat (documented in the notebook).** All three searches score on **fold 0 only**, so fold 0's labels
influence hyper-parameters and the reported OOF AUCs are very slightly optimistic. The notebook argues the effect is small
(5 to 7 parameters, 12 to 20 trials, ~34k validation rows) and does not change the model ranking; this has not been
quantified with a nested evaluation.

**Binned logistic regression.** Numeric features (median-filled) are cut into 20 quantile bins and one-hot encoded,
joined with missing-value flags and one-hot categoricals, then fit with L2-regularised logistic regression. It is weak
alone but makes different errors than trees (the notebook records a blend correlation of about 0.92),
which is why it is the only extra model family kept.

**Full-data refit.** For every boosted model, the test prediction averages two parts: the 5 fold models, and one model per
seed trained on 100% of the training rows for 1.1x the mean best iteration found in CV. The two are rank-averaged 50/50 as a
hedge, since the refit cannot be validated directly. The fold-average and refit test ranks correlate at 0.9984 to 0.9999 depending on the model.

## 6. Blending and stacking (section 6)

- Each model's OOF and test predictions are rank-transformed (removes calibration differences).
- Blend weights are found with Nelder-Mead on the OOF AUC over **4 parameters**, too few to meaningfully overfit 171k rows.

| Blend | OOF AUC |
|---|---|
| Equal weights | 0.76328 |
| Tuned weights (LGB 0.084, CatBoost 0.208, XGBoost 0.663, LR 0.046) | **0.76402** |
| LightGBM stacker (4 leaves, 250 rounds; inputs: 4 model ranks + 5 raw features; own 5-fold CV) | 0.76362 |

The stacker is only used if its CV AUC beats the rank blend by more than 0.0003. It did not, so **the final submission uses
the rank blend**, with OOF AUC **0.76402**.

## 7. Accuracy (informational only; section 6.2)

With 8% positives, predicting "no default" for everyone already yields 0.9193 accuracy, so accuracy is misleading. The notebook
reports threshold-dependent metrics on the OOF blend purely as extra information:

| Threshold chosen to maximise | Accuracy | Balanced accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Balanced accuracy | 0.6610 | 0.6960 | 0.7376 | 0.1578 | 0.2600 |
| F1 | 0.8522 | 0.6527 | 0.4149 | 0.2497 | 0.3118 |

## 8. Reproducibility

- Every random component is seeded (`SEED = 42`; seed-averaging uses `SEED + s`; folds use `random_state=SEED`).
- GPU training (CatBoost, XGBoost) is less bit-reproducible than CPU. Setting `USE_GPU = False` gives the most exact
  reproduction but is slower. Multi-threading can also cause tiny floating-point differences.
- `FAST_DEBUG = True` caps boosting rounds and Optuna trials for a quick smoke test. It must be `False` for real results.
- Library versions of the reported run are printed by the notebook's last cell: numpy 2.1.3, pandas 2.2.3, lightgbm 4.6.0,
  xgboost 3.4.1, scikit-learn 1.6.1, scipy 1.16.3, catboost 1.2.10.

## 9. Compliance with competition rules

| Rule | How the notebook complies |
|---|---|
| No external data | Only `input/train.csv` and `input/test.csv` are read |
| No hand-labeling | All predictions come from models; there are no manual rules or per-row overrides |
| Reproducibility | Seeds set everywhere; caveats about GPU and threading documented |
| Citing sources | The approach follows common public ideas for this dataset (gradient boosting, ratio and EXT_SOURCE features); the notebook states no code was copied |
| Reproducing code for honors | The notebook is the single artifact that regenerates the submission and has a packaging cell for upload |
| Test features in group statistics | Only feature columns (never `TARGET`) of the test set enter peer statistics and the EXT imputation, an unsupervised transform that could be applied to any new batch |

The notebook's section 9 ("Decision log and compliance notes") records each design decision with its reason.
