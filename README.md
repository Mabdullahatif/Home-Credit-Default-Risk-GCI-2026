# Home Credit Default Risk: GCI World 2026 In-Class Competition

Credit-default prediction on tabular application data: unsupervised feature imputation, Optuna-tuned LightGBM / CatBoost / XGBoost and a rank-averaged blend, reaching **0.7640 out-of-fold ROC-AUC** with stratified 5-fold CV and a **final private leaderboard AUC of 0.7669, top 16% of 9,000+ submissions**.

![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
[![Notebook](https://img.shields.io/badge/notebook-GCI__World__2026__Submission1.ipynb-orange.svg?logo=jupyter&logoColor=white)](GCI_World_2026_Submission1.ipynb)
![Metric](https://img.shields.io/badge/metric-ROC--AUC-informational.svg)

## Results

### Leaderboard

| | |
|---|---|
| **Final private leaderboard AUC** | **0.7669** |
| **Rank** | **Top 16%** of 9,000+ submissions |

For comparison, the local out-of-fold estimate below is 0.7640. The private leaderboard scores the full held-out test set, whereas out-of-fold AUC is measured on training folds, so the two are not directly comparable.

An 8-slide summary of the approach is in [`presentation/GCI_World_2026_Competition_Carousel.pdf`](presentation/GCI_World_2026_Competition_Carousel.pdf).

### Local validation

Local, trusted score: out-of-fold (OOF) ROC-AUC under stratified 5-fold CV on 171,202 training rows (8.07% positives).

| Colab run | OOF AUC |
|---|---|
| Run 1 | 0.7612 |
| Run 2 | 0.76395 |
| Run 3 | 0.76406 |
| **Run 4 (final, 4-model blend, 102 features)** | **0.76402** |

Final run, by component (saved outputs in the notebook):

| Component | OOF AUC |
|---|---|
| LightGBM (CPU, Optuna, 3 seeds) | 0.76248 |
| CatBoost (GPU, Optuna, 3 seeds) | 0.76175 |
| XGBoost (GPU, Optuna, 3 seeds) | 0.76373 |
| Binned logistic regression | 0.75243 |
| Equal-weight rank blend | 0.76328 |
| **Tuned-weight rank blend (submitted)** | **0.76402** |

Per-model scores are very slightly optimistic: the Optuna searches used fold 0's labels (documented in the notebook). OOF AUC
is a local estimate and not the leaderboard score; the public leaderboard used only a subset of the test data.

## Competition background

- **Event:** in-class competition of the GCI Global 2026 course, run on the Omnicampus platform from 2 October to 20 November 2026,
  with rankings announced on 17 December.
- **Task:** predict the probability that a loan applicant will have payment difficulties (`TARGET = 1`). Based on the 2018 Kaggle
  competition [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk), restricted to one application table.
- **Data:** 171,202 labelled training customers and 61,500 test customers, 32 features each: loan amounts, applicant demographics and
  employment, time offsets in days, three anonymised external risk scores (`EXT_SOURCE_1/2/3`) and credit-bureau enquiry counts.
  About 8% of customers default.
- **Metric:** ROC-AUC on predicted probabilities. Only ranking matters.
- **Rules:** no external data, no hand-labeling (all predictions must come from a model), seeds set for reproducibility, and cited
  sources for any borrowed code. See [Compliance](#compliance).

The data is course material and is **not included** in this repository; see [`data/README.md`](data/README.md).

## Approach

```mermaid
flowchart LR
    A[train + test<br/>feature columns] --> B[Cleaning, ratio, time<br/>and EXT features]
    B --> C[Peer-group<br/>statistics]
    C --> D[Unsupervised EXT_SOURCE<br/>imputation + residuals<br/>102 features]
    D --> E[Stratified 5-fold CV]
    E --> F1[LightGBM]
    E --> F2[CatBoost GPU]
    E --> F3[XGBoost GPU]
    E --> F4[Binned logistic<br/>regression]
    F1 & F2 & F3 & F4 --> G[Rank transform]
    G --> H[Blend weights tuned<br/>on OOF AUC]
    H --> I[submission.csv]
```

1. **Feature engineering** turns 32 raw columns into 102 features (affordability ratios, age-relative time features, EXT_SOURCE
   aggregates, peer-group statistics, imputation features).
2. **Four model families** are trained with stratified 5-fold CV. Boosted models are Optuna-tuned and averaged over 3 seeds.
3. **Rank-average blend** with weights optimised on out-of-fold predictions (4 parameters). A LightGBM stacker is evaluated
   automatically and only used if it beats the blend by more than 0.0003 AUC; in the final run it did not (0.76362 vs 0.76402).
4. **Test prediction** averages the 5 fold models and a full-data refit per seed (50/50 in rank space).

Full details: [`docs/methodology.md`](docs/methodology.md).

![Target balance and EXT_SOURCE distributions](docs/figures/eda_target_and_ext_sources.png)

## Feature engineering

All features are deterministic per-row functions plus *unsupervised* statistics over the feature columns of train and test; the
target is never used, so there is no target leakage.

| Group | Examples |
|---|---|
| Cleaning | `DAYS_EMPLOYED == 365243` placeholder to NaN with an anomaly flag; `XNA` gender and implausible car ages to NaN |
| Affordability ratios (13) | credit / income, annuity / income, annuity / credit (term), credit / goods price, per-person and per-child income |
| Time features (9) | age and employment in years, employment / phone-change / ID-publish / registration relative to age |
| EXT_SOURCE aggregates (11) | mean, min, max, std, product, weighted mean, count of missing scores, EXT2 x EXT3, interactions with term, age and employment |
| Bureau enquiries, round amounts | enquiry sum and missing flag; credit and goods price divisible by 1,000 / 10,000 |
| Peer-group statistics (13) | income, EXT mean, credit and age relative to occupation / education / income-type / organization groups |
| **Unsupervised EXT_SOURCE imputation (18)** | a LightGBM regressor predicts each EXT score from all other columns using 4-fold out-of-fold predictions; adds prediction, filled value, residual and aggregates of the filled scores |

The imputation block was the largest single feature gain found (about +0.002 AUC in the author's testing). Raw EXT columns keep their
NaNs because the missingness itself is informative.

## Models, tuning and blending

| Model | Notes | OOF AUC |
|---|---|---|
| LightGBM (CPU) | Optuna, 20 trials; tuned to 4 leaves, strong regularisation | 0.76248 |
| CatBoost (GPU) | Optuna, 12 trials; depth 3 | 0.76175 |
| XGBoost (GPU) | Optuna, 15 trials; depth 4 | 0.76373 |
| Logistic regression | 20 quantile bins per numeric feature, one-hot categoricals, `C=0.05` | 0.75243 |
| **Blend** | Nelder-Mead weights: XGB 0.663, CatBoost 0.208, LGB 0.084, LR 0.046 | **0.76402** |

Optuna searches enqueue the previous hand-picked settings as trial 0, so a tuned model cannot score worse than them on the tuning fold.
Every search is scored on fold 0 only, which makes OOF scores very slightly optimistic; the notebook documents this selection-bias note.

## Experiments and the AUC plateau

About 40 experiment trials were run. After the EXT_SOURCE imputation features went in, none added more than 0.0003 AUC.

| Tried | Outcome |
|---|---|
| EXT_SOURCE imputation with residuals | about +0.002, kept |
| Shallower trees | about +0.0007, kept |
| 3-seed averaging | about +0.0002, kept |
| Binned logistic regression in the blend | +0.0006, kept |
| Pairwise EXT-bin logistic regression | 0.75564 standalone vs 0.75246 baseline LR, +0.00015 in blend; not adopted |
| Monotone constraints | +0.0001 (noise); advanced monotone 0.76161, worse |
| ExtraTrees, MLP in the blend | +0.0001 and +0.00003; dropped |
| Frequency encodings, SVD / KMeans features, target encoding, `extra_trees` | no gain or worse |
| LightGBM stacker | 0.76362 vs 0.76402 blend; not used |

The author's reading is that the plateau reflects the data rather than the modelling: the signal sits mostly in three EXT_SOURCE
columns, the course subset has no bureau or payment-history tables, and external data is prohibited. That is an interpretation,
not a proven ceiling. Details and provenance of every number: [`docs/experiment_log.md`](docs/experiment_log.md).

## Compliance

- **No external data:** only `input/train.csv` and `input/test.csv` are read.
- **No hand-labeling:** all predictions come from models; there are no manual rules or per-row overrides.
- **Seeds:** `SEED = 42` everywhere (folds, models, Optuna sampler, imputation partitions). GPU training is not fully bit-reproducible;
  `USE_GPU = False` gives the closest reproduction.
- **Sources:** the approach follows common public ideas for this dataset (gradient boosting, ratio and EXT_SOURCE features). The
  notebook states that no code was copied.
- The notebook's final section (**Decision log and compliance notes**) records every design decision with its rationale.

## Repository structure

```text
.
├── GCI_World_2026_Submission1.ipynb   # final notebook (executed on Colab, outputs included)
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   └── README.md                      # where to put the (not included) data
├── docs/
│   ├── methodology.md                 # pipeline, features, models, blending
│   ├── experiment_log.md              # experiments, plateau analysis, provenance
│   └── figures/
│       └── eda_target_and_ext_sources.png
└── presentation/
    ├── GCI_World_2026_Competition_Carousel.pdf   # 8-slide summary
    ├── build_carousel.py              # regenerates charts, HTML and PDF (needs matplotlib + Google Chrome)
    ├── carousel.html
    └── figures/                       # charts used in the slides
```

Git-ignored and not distributed: `input/` (course data), `output/` (generated submission), course tutorial and README files, the
local virtual environment and CatBoost training logs.

## How to reproduce

### 1. Get the data

Download `competition.zip` from the course on Omnicampus and place `train.csv`, `test.csv` and `sample_submission.csv` in an
`input/` folder. See [`data/README.md`](data/README.md).

### 2a. Google Colab (the environment the results were produced in)

1. Upload the project folder to Google Drive so that `MyDrive/Competition/input/` contains the three CSV files, together with the notebook.
2. Open the notebook, set **Runtime > Change runtime type > T4 GPU**.
3. Check `COMPETITION_DIR` in section 1.2 (default `/content/drive/MyDrive/Competition`), then **Run all**.
4. The submission is written to `output/submission.csv`.

### 2b. Local

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyterlab
jupyter lab GCI_World_2026_Submission1.ipynb
```

The notebook auto-detects a GPU; without one CatBoost and XGBoost fall back to CPU, which is considerably slower. Pinned versions in
`requirements.txt` differ from the Colab versions used for the reported results (listed in the file header) and the notebook has not
been re-run against them, so small numerical differences are possible. The first code cell runs `pip install catboost optuna`,
which is harmless locally.

Set `FAST_DEBUG = True` in section 1.3 for a quick smoke test (few rounds and trials); keep it `False` for real results.

## Lessons learned

- **Validate with CV, not a single split.** On 8%-positive data a 70/30 split moved AUC by 0.002 to 0.004, as much as the gains
  being chased.
- **Missingness is a feature.** Keeping NaNs in the EXT scores and adding model-based imputation plus residuals beat dropping or
  mean-filling them.
- **Regularise hard when the signal is weak.** Tuning converged on very shallow trees.
- **Know when to stop.** Roughly 40 trials after the imputation step produced nothing above 0.0003, which is below noise.
  Keeping an experiment log made the decision defensible.
- **Report tuning bias honestly.** Tuning on fold 0 inflates per-model OOF scores slightly; documenting it matters more than hiding it.

## License

MIT, see [`LICENSE`](LICENSE). The competition data and course materials belong to their respective owners and are not part of this
repository.

## Acknowledgements

- Home Credit and Kaggle for the original [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) competition.
- The GCI Global 2026 course team and the Omnicampus platform for organising the in-class competition and providing the data subset.
- The open-source LightGBM, CatBoost, XGBoost, Optuna, scikit-learn and pandas projects.
