"""V2 experiment: expanded features + target encoding + model zoo (HGB/LGB/XGB/CatBoost).
Runs 5-fold stratified CV for each model on identical folds, stacks OOF predictions,
and writes the best submission. Prints per-stage progress for monitoring.

This is the script behind the recorded results in the README (full run ≈ 31 min
on 2 CPUs). The polished version of the same pipeline, with the Optuna-tuned
LightGBM/XGBoost parameters and 3-seed bagging, is notebooks/02_tuned_zoo_stacking.ipynb.

Usage:
    python scripts/run_full_pipeline.py --data-dir data --out-dir output
"""
import argparse, os, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEED = 42

ap = argparse.ArgumentParser(description="Full zoo + stacking pipeline (recorded run).")
ap.add_argument("--data-dir", default="data", help="folder with train.csv / test.csv / sample_submission.csv")
ap.add_argument("--out-dir", default="output", help="where preds and the submission are written")
args = ap.parse_args()
UP, OUT = args.data_dir, args.out_dir
os.makedirs(OUT, exist_ok=True)

t00 = time.time()
def log(msg):
    print(f"[{time.time()-t00:7.1f}s] {msg}", flush=True)

# ---------------------------------------------------------------- load + features v2
log("loading data")
train = pd.read_csv(f"{UP}/train.csv")
test = pd.read_csv(f"{UP}/test.csv", encoding="utf-8-sig", low_memory=False)
sub = pd.read_csv(f"{UP}/sample_submission.csv")

CAT_COLS = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
            "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE"]
TE_COLS = ["ORGANIZATION_TYPE", "OCCUPATION_TYPE", "NAME_INCOME_TYPE",
           "NAME_HOUSING_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS"]

def prepare_raw(df):
    """v2 cleaning + engineered features, WITHOUT one-hot (keeps raw categoricals)."""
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
    # ---- v2 additions ----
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
    d = d.drop(columns=["SK_ID_CURR", "FLAG_MOBIL"])
    return d

log("building raw feature frames")
train_raw = prepare_raw(train.drop(columns=["TARGET"]))
test_raw = prepare_raw(test)
y = train["TARGET"].astype("int8").values
ids_test = test["SK_ID_CURR"].values

def te_stats(df_part, y_part, m=50.0):
    """smoothed target-encoding tables for TE_COLS"""
    stats = {}
    g = y_part.mean()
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

# fold-wise TE for train (each row encoded by the 4 other folds), full-train TE for test
TE_train = pd.DataFrame(index=train_raw.index, columns=[f"TE_{c}" for c in TE_COLS], dtype="float32")
for k, (itr, iva) in enumerate(folds):
    st, g = te_stats(train_raw.iloc[itr], y[itr])
    TE_train.iloc[iva] = apply_te(train_raw.iloc[iva], st, g).values
st_full, g_full = te_stats(train_raw, y)
TE_test = apply_te(test_raw, st_full, g_full)
log("fold-wise target encoding done")

def sanitize_columns(cols):
    """LightGBM rejects JSON-special chars in feature names; make them alphanumeric."""
    import re
    out, seen = [], {}
    for c in cols:
        s = re.sub(r"[^0-9A-Za-z_]", "_", str(c))
        if s in seen:
            seen[s] += 1
            s = f"{s}_{seen[s]}"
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
log(f"X: {X.shape} | X_test: {X_test.shape} | non-NaN finite: {np.isfinite(X.fillna(0).values).all()}")

# raw categorical frame (for CatBoost native handling)
X_cat = train_raw[CAT_COLS].copy().fillna("__NA__").astype(str)
X_cat_test = test_raw[CAT_COLS].copy().fillna("__NA__").astype(str)

# ---------------------------------------------------------------- model zoo
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

N = len(X); NT = len(X_test)
oof = {}; tst = {}

# CatBoost frame: numeric columns + raw categorical strings (native cat handling)
FRAME_CAT = pd.concat([train_raw.drop(columns=CAT_COLS), X_cat], axis=1)
FRAME_CAT_test = pd.concat([test_raw.drop(columns=CAT_COLS), X_cat_test], axis=1)

def cv_model(name, fit_fn, frame="oh"):
    F = X if frame == "oh" else FRAME_CAT
    Ft = X_test if frame == "oh" else FRAME_CAT_test
    o = np.zeros(N, dtype=np.float64); t = np.zeros(NT, dtype=np.float64); aucs = []
    for k, (itr, iva) in enumerate(folds, 1):
        t0 = time.time()
        model = fit_fn(k, F.iloc[itr], y[itr])   # fit_fn does its own internal ES split
        o[iva] = model.predict_proba(F.iloc[iva])[:, 1]
        t += model.predict_proba(Ft)[:, 1] / 5
        a = roc_auc_score(y[iva], o[iva]); aucs.append(a)
        log(f"  {name} fold {k}: AUC {a:.5f} ({time.time()-t0:.0f}s)")
    oof[name] = o; tst[name] = t
    log(f"{name}: OOF AUC {roc_auc_score(y, o):.5f}")
    return roc_auc_score(y, o)

def es_split(X_tr, y_tr, frac=0.1):
    """internal split for early stopping (keeps the CV fold untouched)"""
    rs = np.random.RandomState(SEED)
    idx = rs.permutation(len(X_tr))
    n_val = max(1, int(frac * len(X_tr)))
    return idx[n_val:], idx[:n_val]

def fit_hgb(k, X_tr, y_tr):
    m = HistGradientBoostingClassifier(learning_rate=0.03, max_iter=2000, max_leaf_nodes=63,
        min_samples_leaf=100, l2_regularization=1.0, early_stopping=True, n_iter_no_change=50,
        validation_fraction=0.1, random_state=SEED)
    m.fit(X_tr, y_tr)
    return m

def fit_lgb(k, X_tr, y_tr):
    ti, vi = es_split(X_tr, y_tr)
    m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=63,
        min_child_samples=100, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        reg_lambda=1.0, random_state=SEED, n_jobs=2, verbose=-1)
    m.fit(X_tr.iloc[ti], y_tr[ti], eval_set=[(X_tr.iloc[vi], y_tr[vi])],
          callbacks=[lgb.early_stopping(200, verbose=False)])
    return m

def fit_xgb(k, X_tr, y_tr):
    ti, vi = es_split(X_tr, y_tr)
    m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_leaves=63,
        grow_policy="lossguide", min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, tree_method="hist", early_stopping_rounds=200,
        eval_metric="auc", random_state=SEED, n_jobs=2, verbosity=0)
    m.fit(X_tr.iloc[ti], y_tr[ti], eval_set=[(X_tr.iloc[vi], y_tr[vi])], verbose=False)
    return m

def fit_cat(k, X_tr, y_tr):
    ti, vi = es_split(X_tr, y_tr)
    m = CatBoostClassifier(iterations=2000, learning_rate=0.05, depth=6,
        l2_leaf_reg=3.0, loss_function="Logloss", eval_metric="AUC",
        random_seed=SEED, thread_count=2, verbose=0, allow_writing_files=False,
        early_stopping_rounds=100, cat_features=CAT_COLS)
    m.fit(X_tr.iloc[ti], y_tr[ti], eval_set=(X_tr.iloc[vi], y_tr[vi]))
    return m

def fit_lr(k, X_tr, y_tr):
    m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
    m.fit(X_tr, y_tr)
    return m

log("=== zoo: HistGradientBoosting ===")
cv_model("HGB", fit_hgb)
log("=== zoo: LightGBM ===")
cv_model("LGB", fit_lgb)
log("=== zoo: XGBoost ===")
cv_model("XGB", fit_xgb)
log("=== zoo: CatBoost (native categorical) ===")
cv_model("CAT", fit_cat, frame="cat")
log("=== zoo: LogisticRegression ===")
cv_model("LR", fit_lr)

np.savez_compressed(f"{OUT}/preds_v2.npz", y=y, **{f"oof_{k}": v for k, v in oof.items()},
                    **{f"tst_{k}": v for k, v in tst.items()})
log("saved preds")

# ---------------------------------------------------------------- stacking
names = ["HGB", "LGB", "XGB", "CAT", "LR"]
print("\n=== pairwise OOF AUC ===")
for n in names:
    print(f"{n:4s} {roc_auc_score(y, oof[n]):.5f}")

def rank(a):
    return pd.Series(a).rank(pct=True).values

log("=== stack search (on OOF) ===")
import itertools
combos = []
for r in range(2, len(names) + 1):
    for sel in itertools.combinations(names, r):
        o = np.mean([rank(oof[n]) for n in sel], axis=0)
        combos.append(("+".join(sel), roc_auc_score(y, o)))
combos.sort(key=lambda x: -x[1])
for c, a in combos[:10]:
    print(f"rank-avg {c:45s} OOF AUC {a:.5f}")

# weighted LR stacker on ranked OOF preds
Z = np.column_stack([rank(oof[n]) for n in names])
Zt = np.column_stack([rank(tst[n]) for n in names])
lr_stack = LogisticRegression(max_iter=2000, C=1.0)
lr_stack.fit(Z, y)
oof_stack = lr_stack.predict_proba(Z)[:, 1]
log(f"LR-stacker OOF AUC {roc_auc_score(y, oof_stack):.5f} (weights "
    f"{dict(zip(names, lr_stack.coef_[0].round(2)))})")

best_combo, best_auc = combos[0]
log(f"best rank-avg stack: {best_combo} -> {best_auc:.5f}")
sel = best_combo.split("+")
final_oof = np.mean([rank(oof[n]) for n in sel], axis=0)
final_tst = np.mean([rank(tst[n]) for n in sel], axis=0)

# also compare with LR stacker, choose better
if roc_auc_score(y, oof_stack) > best_auc:
    log("LR stacker wins")
    final_oof, final_tst = oof_stack, lr_stack.predict_proba(Zt)[:, 1]
    chosen = "LR-stacker(" + best_combo + ")"
else:
    chosen = "rank-avg(" + best_combo + ")"
log(f"CHOSEN: {chosen} | OOF AUC {roc_auc_score(y, final_oof):.5f}")

final_tst = np.clip(final_tst, 0, 1)
out = pd.DataFrame({"SK_ID_CURR": ids_test, "TARGET": np.round(final_tst, 6)})
out.to_csv(f"{OUT}/submission_v2.csv", index=False)
log(f"saved {OUT}/submission_v2.csv | preds min {final_tst.min():.4f} mean {final_tst.mean():.4f} max {final_tst.max():.4f}")
