# Home Credit Default Risk — Tuned Model Zoo & Stacking

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![OOF AUC](https://img.shields.io/badge/OOF%20ROC--AUC-0.76156-orange)

End-to-end solution for the **GCI Global 2026 in-class competition** (Home Credit Default Risk):
predict whether a loan applicant will default, scored by **ROC-AUC**. Five model families are
trained on *identical, leak-free* 5-fold splits, their out-of-fold predictions are
rank-normalised, and a **logistic stacker on ranks** turns their decorrelated errors into a
final score — lifting **OOF AUC from 0.7575 (v1 baseline) to 0.76156**, with the best single
model at 0.75925.

> **Honesty note.** Trained only on the competition-provided CSVs; every prediction is
> model-generated; master seed `42`, bagging seeds `[42, 7, 2026]` — fully reproducible.
> Perfect leaderboard scores (1.0) observed during the competition were probing exploits
> against the public test labels, not modelling results; this repo explains that in
> [notebook 02, §9](notebooks/02_tuned_zoo_stacking.ipynb).

## Results (recorded full run — `scripts/run_full_pipeline.py`, 5-fold stratified CV, seed 42)

| Model | OOF ROC-AUC |
|---|---|
| Logistic Regression (impute → scale → LR) | 0.74545 |
| HistGradientBoosting (sklearn) | 0.75685 |
| LightGBM | 0.75791 |
| XGBoost (`lossguide`/hist) | 0.75907 |
| **CatBoost (native categoricals)** | **0.75925** ← best single |
| rank-avg of all five | 0.76126 |
| **LR stacker on ranked OOF preds** | **0.76156** ← final |

Stacker weights learned by the logistic regression on the rank-normalised OOF predictions
(`HGB 0.52 · LGB 0.47 · XGB 0.82 · CAT 1.41 · LR 0.64`) — CatBoost and XGBoost carry the most
signal, but every zoo member contributes. The stacker beats the best simple rank average
tried (26 combinations searched).

Optuna search on folds 1+2 (12 trials LightGBM, 10 trials XGBoost) reached
**0.75926 / 0.75973** 2-fold CV — the tuned parameters are baked into
[notebook 02](notebooks/02_tuned_zoo_stacking.ipynb) and recorded in
[`results/best_params.json`](results/best_params.json).

![ROC curves](reports/figures/roc_curves.png)

## What the pipeline does

1. **Clean** — repair comma-corrupted `EXT_SOURCE_1/3` cells, mask the `DAYS_EMPLOYED = 365243`
   sentinel (18 % of rows — pensioner code, and *informative*: pensioners default 5.4 % vs
   8.7 %, so it survives as its own flag), drop `OWN_CAR_AGE ≥ 60` outliers, map `XNA`/`Unknown`
   category codes to NaN.
2. **Engineer 26 features** — payment-capacity ratios (`CREDIT_INCOME_RATIO`, `ANNUITY_*`),
   recency ratios (`REG_AGE_RATIO`, `ID_PUBLISH_AGE_RATIO`, `PHONE_AGE_RATIO`),
   bureau-score dispersion (`EXT_MEAN/MIN/MAX/STD`, `EXT_2_MINUS_3`, interactions with age),
   log-amounts, and more.
3. **Encode categoricals twice** — *fold-wise smoothed target encoding* (m = 50; every training
   row encoded from the 4 other folds only — no leakage) on the 6 high-cardinality columns, plus
   one-hot with explicit missing-indicators for the rest → **168 model features**.
4. **Model zoo** — HGB, LightGBM, XGBoost, CatBoost (native categorical frame), logistic
   regression; all on the *same* `StratifiedKFold(5, seed 42)` folds, each GBM using an internal
   10 % split for early stopping so the CV fold stays untouched. Notebook 02 adds
   **3-seed bagging** (42/7/2026) for LightGBM and XGBoost.
5. **Stack** — rank-normalise OOF predictions, search all 26 rank-average combinations, fit a
   logistic stacker on the full rank matrix, keep whichever wins on OOF → the LR stacker won.
6. **Submit** — stack applied to test-side predictions, clipped to [0, 1]
   (`min 0.0081 · mean 0.0812 · max 0.2770` over 61,500 applications).

![Prediction histogram](reports/figures/prediction_histogram.png)
![Calibration](reports/figures/calibration.png)

## Data quirks this repo documents

| Quirk | Handling | Why |
|---|---|---|
| `EXT_SOURCE_1/3` stored as text with stray leading commas | `str.strip().str.lstrip(",")` → numeric | silently turns a top predictor into garbage otherwise |
| `DAYS_EMPLOYED = 365243` | NaN + `DAYS_EMPLOYED_ANOM` flag | the anomaly is a pensioner code with real signal |
| `OWN_CAR_AGE ≥ 60` | NaN | measurement outliers, no car ≠ 70-year-old car |
| `CODE_GENDER / ORGANIZATION_TYPE = "XNA"`, `NAME_FAMILY_STATUS = "Unknown"` | NaN | no-information codes |
| 8.07 % default rate | threshold-free metric (AUC) | accuracy is meaningless at this imbalance |

Full EDA that established these (missingness, correlations, categorical default rates,
permutation importance): [notebook 01](notebooks/01_baseline_eda.ipynb) and
[`reports/figures/`](reports/figures).

## Repository structure

```
home-credit-default-risk/
├── README.md
├── requirements.txt
├── data/                      # ← put train.csv / test.csv / sample_submission.csv here (see data/README.md)
├── notebooks/
│   ├── 01_baseline_eda.ipynb          # full EDA + v1 baseline (HGB ensemble + LR blend ≈ 0.7575)
│   └── 02_tuned_zoo_stacking.ipynb    # final pipeline: tuned zoo, 3-seed bagging, stacking, figures
├── scripts/
│   ├── run_full_pipeline.py           # recorded run: zoo + stack + submission (~31 min, 2 CPUs)
│   ├── tune_hyperparams.py            # Optuna search for LightGBM/XGBoost (~28 min)
│   ├── reproduce_stack.py             # rebuild the final submission from saved preds — no data needed
│   └── smoke_test.py                  # end-to-end check on synthetic data — no data needed
├── reports/figures/                   # ROC, PR, calibration, histogram, EDA figures
└── results/
    ├── best_params.json               # recorded Optuna winners
    ├── oof_scores.csv                 # the results table above
    ├── stack_weights.json             # LR-stacker coefficients
    ├── oof_preds.npz (7.7 MB)         # y + OOF/test predictions of all 5 models (the recorded run)
    └── submission_v2.csv              # the recorded submission (61,500 rows)
```

## Quickstart

```bash
git clone https://github.com/jyde01/home-credit-default-risk.git
cd home-credit-default-risk
pip install -r requirements.txt

# 1. verify the environment (no competition data needed, ~2 min)
python scripts/smoke_test.py

# 2. rebuild the recorded final submission from saved predictions (no data needed)
python scripts/reproduce_stack.py
#   → LR-stacker OOF AUC 0.76156, submission identical to results/submission_v2.csv

# 3. full pipeline on the real data (put train.csv / test.csv / sample_submission.csv in data/)
python scripts/run_full_pipeline.py                 # ~31 min on 2 CPUs
python scripts/tune_hyperparams.py                  # optional, ~28 min

# or work through the notebooks: 01 EDA → 02 tuned zoo + stacking
```

All scripts accept `--data-dir` / `--out-dir` if you keep things elsewhere.

## Environment

Built and run with Python 3.10+, `scikit-learn ≥ 1.4`, `lightgbm 4.5`, `xgboost 2.1`,
`catboost 1.2.8`, `optuna ≥ 3.6`, `pandas ≥ 2.0`, `numpy ≥ 1.26` (see
[`requirements.txt`](requirements.txt)). Every stage of the pipeline is seeded: master seed 42,
Optuna TPESampler seed 42, internal early-stopping splits derive from the same seed — re-running
`run_full_pipeline.py` reproduces the recorded numbers.

## License

[MIT](LICENSE) — use it, fork it, cite it. The data itself belongs to the competition/UCI and is
**not** included in this repository.
