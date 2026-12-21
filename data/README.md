# Data

**The data is not included in this repository** and must not be committed. It is
course material distributed for the GCI Global 2026 in-class competition, and the
repository `.gitignore` excludes `input/`, `output/` and all `*.csv` files.

## Where to put the files

Create an `input/` folder in the repository root (next to the notebook):

```text
.
├── GCI_World_2026_Submission1.ipynb
└── input/
    ├── train.csv              # 171,202 rows x 34 columns, includes TARGET
    ├── test.csv               #  61,500 rows x 33 columns, no TARGET
    └── sample_submission.csv  #  61,500 rows x 2 columns (SK_ID_CURR, TARGET)
```

The notebook asserts that `input/` exists and that `sample_submission.csv` has the
same `SK_ID_CURR` order as `test.csv`. Predictions are written to `output/submission.csv`
(also git-ignored).

## How to obtain it

Participants receive `competition.zip` through the course on the **Omnicampus**
platform (GCI Global 2026, "Home Credit Default Risk" in-class competition). Unzip it
and copy the `input/` folder here. If you are not enrolled in the course you will not
have access to this exact subset.

The task is derived from the public 2018 Kaggle competition
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk), but the
course data is a reduced subset (application table only, 32 feature columns), so the
Kaggle files are not a drop-in replacement for the notebook.

## Columns (high level)

| Group | Columns |
|---|---|
| Identifier / target | `SK_ID_CURR`, `TARGET` (1 = payment difficulties, 0 = none) |
| Loan | `NAME_CONTRACT_TYPE`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE` |
| Applicant | `CODE_GENDER`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS`, `AMT_INCOME_TOTAL`, `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS`, `NAME_HOUSING_TYPE`, `OCCUPATION_TYPE`, `ORGANIZATION_TYPE`, `OWN_CAR_AGE`, `REGION_POPULATION_RELATIVE`, `REGION_RATING_CLIENT` |
| Time (days relative to application) | `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_REGISTRATION`, `DAYS_ID_PUBLISH`, `DAYS_LAST_PHONE_CHANGE` |
| Contact flags | `FLAG_MOBIL`, `FLAG_EMP_PHONE`, `FLAG_WORK_PHONE` |
| External scores | `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3` |
| Credit bureau enquiries | `AMT_REQ_CREDIT_BUREAU_HOUR`, `_MON`, `_QRT`, `_YEAR` |

Column definitions are in the course file `HomeCredit_columns_description.xlsx`, which is
also not redistributed here.
