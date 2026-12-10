"""Optuna tuning of LightGBM + XGBoost on folds 1+2 of the same 5-fold split.
Saves best params to <out-dir>/best_params.json for the final notebook.

The recorded search (see results/best_params.json) took ~28 min on 2 CPUs:
LGB 12 trials x 2 folds, XGB 10 trials x 2 folds.

Usage:
    python scripts/tune_hyperparams.py --data-dir data --out-dir output
"""
import argparse, json, os, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEED = 42

ap = argparse.ArgumentParser(description="Optuna tuning of LightGBM + XGBoost.")
ap.add_argument("--data-dir", default="data", help="folder with train.csv / test.csv")
ap.add_argument("--out-dir", default="output", help="where best_params.json is written")
args = ap.parse_args()
UP, OUT = args.data_dir, args.out_dir
os.makedirs(OUT, exist_ok=True)

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

t00 = time.time()
def log(m): print(f"[{time.time()-t00:7.1f}s] {m}", flush=True)

# ---------------- same feature pipeline as run_full_pipeline.py ----------------
log("loading data")
train = pd.read_csv(f"{UP}/train.csv")
test = pd.read_csv(f"{UP}/test.csv", encoding="utf-8-sig", low_memory=False)
CAT_COLS = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
            "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE"]
TE_COLS = ["ORGANIZATION_TYPE", "OCCUPATION_TYPE", "NAME_INCOME_TYPE",
           "NAME_HOUSING_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS"]

def prepare_raw(df):
    d = df.copy()
    for c in ["EXT_SOURCE_1", "EXT_SOURCE_3"]:
        d[c] = pd.to_numeric(d[c].astype(str).str.strip().str.lstrip(","), errors="coerce")
    d["DAYS_EMPLOYED_ANOM"] = (d["DAYS_EMPLOYED"] == 365243).astype("float32")
    d.loc[d["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan
    d.loc[d["OWN_CAR_AGE"] >= 60, "OWN_CAR_AGE"] = np.nan
    d["CODE_GENDER"] = d["CODE_GENDER"].replace("XNA", np.nan)
    d["ORGANIZATION_TYPE"] = d["ORGANIZATION_TYPE"].replace("XNA", np.nan)
    d["NAME_FAMILY_STATUS"] = d["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)
    d["AGE_YEARS"] = -d["DAYS_BIRTH"] / 365.25
    d["CREDIT_INCOME_RATIO"] = d["AMT_CREDIT"] / d["AMT_INCOME_TOTAL"]
    d["ANNUITY_INCOME_RATIO"] = d["AMT_ANNUITY"] / d["AMT_INCOME_TOTAL"]
    d["CREDIT_TERM"] = d["AMT_ANNUITY"] / d["AMT_CREDIT"]
    d["INCOME_PER_FAM_MEMBER"] = d["AMT_INCOME_TOTAL"] / d["CNT_FAM_MEMBERS"]
    d["EMPLOYED_TO_AGE_RATIO"] = -d["DAYS_EMPLOYED"] / d["DAYS_BIRTH"]
    d["LOG_INCOME"] = np.log1p(d["AMT_INCOME_TOTAL"])
    ext = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    d["EXT_SOURCE_MEAN"] = d[ext].mean(axis=1)
    d["EXT_2_X_AGE"] = d["EXT_SOURCE_2"] * d["AGE_YEARS"]
    d["EXT_1_X_3"] = d["EXT_SOURCE_1"] * d["EXT_SOURCE_3"]
    d["GOODS_CREDIT_RATIO"] = d["AMT_GOODS_PRICE"] / d["AMT_CREDIT"]
    d["ANNUITY_GOODS_RATIO"] = d["AMT_ANNUITY"] / d["AMT_GOODS_PRICE"]
    d["INCOME_CREDIT_RATIO"] = d["AMT_INCOME_TOTAL"] / d["AMT_CREDIT"]
    d["CHILDREN_RATIO"] = d["CNT_CHILDREN"] / d["CNT_FAM_MEMBERS"]
    d["REG_AGE_RATIO"] = -d["DAYS_REGISTRATION"] / d["DAYS_BIRTH"]
    d["ID_PUBLISH_AGE_RATIO"] = -d["DAYS_ID_PUBLISH"] / d["DAYS_BIRTH"]
    d["PHONE_AGE_RATIO"] = -d["DAYS_LAST_PHONE_CHANGE"] / d["DAYS_BIRTH"]
    d["LOG_CREDIT"] = np.log1p(d["AMT_CREDIT"])
    d["LOG_ANNUITY"] = np.log1p(d["AMT_ANNUITY"])
    d["POP_RATING"] = d["REGION_POPULATION_RELATIVE"] * d["REGION_RATING_CLIENT"]
    d["INCOME_PER_CHILD"] = d["AMT_INCOME_TOTAL"] / (1 + d["CNT_CHILDREN"])
    d["EXT_MIN"] = d[ext].min(axis=1)
    d["EXT_MAX"] = d[ext].max(axis=1)
    d["EXT_STD"] = d[ext].std(axis=1)
    d["EXT_2_MINUS_3"] = d["EXT_SOURCE_2"] - d["EXT_SOURCE_3"]
    d["EXT_1_MINUS_2"] = d["EXT_SOURCE_1"] - d["EXT_SOURCE_2"]
    return d.drop(columns=["SK_ID_CURR", "FLAG_MOBIL"])

train_raw = prepare_raw(train.drop(columns=["TARGET"]))
test_raw = prepare_raw(test)
y = train["TARGET"].astype("int8").values

def te_stats(df_part, y_part, m=50.0):
    stats = {}; g = y_part.mean()
    for c in TE_COLS:
        t = pd.DataFrame({c: df_part[c].values, "y": y_part}).groupby(c)["y"].agg(["sum", "count"])
        stats[c] = ((t["sum"] + m * g) / (t["count"] + m)).to_dict()
    return stats, g

def apply_te(df, stats, g, m=50.0):
    out = pd.DataFrame(index=df.index)
    for c in TE_COLS:
        out[f"TE_{c}"] = df[c].map(stats[c]).fillna(g).astype("float32")
    return out

from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(skf.split(train_raw, y))
TE_train = pd.DataFrame(index=train_raw.index, columns=[f"TE_{c}" for c in TE_COLS], dtype="float32")
for k, (itr, iva) in enumerate(folds):
    st, g = te_stats(train_raw.iloc[itr], y[itr])
    TE_train.iloc[iva] = apply_te(train_raw.iloc[iva], st, g).values
st_full, g_full = te_stats(train_raw, y)
TE_test = apply_te(test_raw, st_full, g_full)
log("TE done")

import re
def sanitize_columns(cols):
    out, seen = [], {}
    for c in cols:
        s = re.sub(r"[^0-9A-Za-z_]", "_", str(c))
        if s in seen:
            seen[s] += 1; s = f"{s}_{seen[s]}"
        else:
            seen[s] = 0
        out.append(s)
    return out

def assemble(raw, te):
    X = pd.get_dummies(raw, dummy_na=True, dtype="float32")
    X = pd.concat([X, te], axis=1)
    X.columns = sanitize_columns(X.columns)
    return X.astype("float32")

X = assemble(train_raw, TE_train)
X_test = assemble(test_raw, TE_test).reindex(columns=X.columns, fill_value=0)
log(f"X: {X.shape}")

# ---------------- tuning ----------------
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score

TUNE_FOLDS = 2   # evaluate on folds 1+2 only (speed)

def es_split(X_tr, y_tr, frac=0.1):
    rs = np.random.RandomState(SEED)
    idx = rs.permutation(len(X_tr))
    n_val = max(1, int(frac * len(X_tr)))
    return idx[n_val:], idx[:n_val]

def lgb_objective(trial):
    params = dict(
        n_estimators=3000, learning_rate=trial.suggest_float("lr", 0.02, 0.08, log=True),
        num_leaves=trial.suggest_int("leaves", 31, 127, log=True),
        min_child_samples=trial.suggest_int("mcs", 30, 200, log=True),
        colsample_bytree=trial.suggest_float("ff", 0.6, 1.0),
        subsample=trial.suggest_float("bf", 0.6, 1.0), subsample_freq=1,
        reg_lambda=trial.suggest_float("l2", 1e-2, 10, log=True),
        reg_alpha=trial.suggest_float("l1", 1e-3, 5, log=True),
        random_state=SEED, n_jobs=2, verbose=-1)
    aucs = []
    for k, (itr, iva) in enumerate(folds[:TUNE_FOLDS], 1):
        m = lgb.LGBMClassifier(**params)
        ti, vi = es_split(X.iloc[itr], y[itr])
        m.fit(X.iloc[itr].iloc[ti], y[itr][ti], eval_set=[(X.iloc[itr].iloc[vi], y[itr][vi])],
              callbacks=[lgb.early_stopping(200, verbose=False)])
        aucs.append(roc_auc_score(y[iva], m.predict_proba(X.iloc[iva])[:, 1]))
    return float(np.mean(aucs))

def xgb_objective(trial):
    params = dict(
        n_estimators=3000, learning_rate=trial.suggest_float("lr", 0.02, 0.08, log=True),
        max_leaves=trial.suggest_int("leaves", 31, 127, log=True),
        grow_policy="lossguide", tree_method="hist",
        min_child_weight=trial.suggest_int("mcw", 5, 100, log=True),
        subsample=trial.suggest_float("ss", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("cs", 0.6, 1.0),
        reg_lambda=trial.suggest_float("l2", 1e-2, 10, log=True),
        reg_alpha=trial.suggest_float("l1", 1e-3, 5, log=True),
        early_stopping_rounds=200, eval_metric="auc",
        random_state=SEED, n_jobs=2, verbosity=0)
    aucs = []
    for k, (itr, iva) in enumerate(folds[:TUNE_FOLDS], 1):
        m = xgb.XGBClassifier(**params)
        ti, vi = es_split(X.iloc[itr], y[itr])
        m.fit(X.iloc[itr].iloc[ti], y[itr][ti], eval_set=[(X.iloc[itr].iloc[vi], y[itr][vi])], verbose=False)
        aucs.append(roc_auc_score(y[iva], m.predict_proba(X.iloc[iva])[:, 1]))
    return float(np.mean(aucs))

log("=== Optuna: LightGBM (12 trials x 2 folds) ===")
s_lgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
s_lgb.optimize(lgb_objective, n_trials=12, show_progress_bar=False)
log(f"LGB best {s_lgb.best_value:.5f} | {s_lgb.best_params}")

log("=== Optuna: XGBoost (10 trials x 2 folds) ===")
s_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
s_xgb.optimize(xgb_objective, n_trials=10, show_progress_bar=False)
log(f"XGB best {s_xgb.best_value:.5f} | {s_xgb.best_params}")

json.dump({"lgb": s_lgb.best_params, "xgb": s_xgb.best_params,
           "lgb_cv2": s_lgb.best_value, "xgb_cv2": s_xgb.best_value},
          open(f"{OUT}/best_params.json", "w"), indent=2)
log("saved best_params.json")
