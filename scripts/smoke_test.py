"""Smoke test on SYNTHETIC data — verifies the environment can run every stage
of the pipeline (cleaning, fold-wise target encoding, one-hot assembly, the
model zoo fit functions, rank stacking) without the competition CSVs.

This is a mechanical check, not a modelling result: the synthetic data has a
planted signal, so AUCs should be clearly above 0.5 but they mean nothing.

Usage:
    python scripts/smoke_test.py          # ~1-2 min, needs lightgbm/xgboost/catboost for the full zoo
"""
import time, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
SEED = 42
N = 3000

# ---------------------------------------------------------------- synthetic data
CAT_COLS = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
            "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE"]
TE_COLS = ["ORGANIZATION_TYPE", "OCCUPATION_TYPE", "NAME_INCOME_TYPE",
           "NAME_HOUSING_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS"]

def synth(n, offset):
    r = np.random.RandomState(SEED + offset)
    ext1 = r.beta(2, 5, n); ext2 = r.beta(2, 4, n); ext3 = r.beta(2, 5, n)
    age = r.randint(20, 70, n)
    income = np.exp(r.uniform(11.5, 13.5, n))
    credit = income * r.uniform(1, 7, n)
    annuity = credit * r.uniform(0.03, 0.1, n)
    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(100000 + offset * 100000, 100000 + offset * 100000 + n),
        "TARGET": 0,  # filled below
        "NAME_CONTRACT_TYPE": r.choice(["Cash loans", "Revolving loans"], n),
        "CODE_GENDER": r.choice(["M", "F", "XNA"], n, p=[.45, .53, .02]),
        "NAME_INCOME_TYPE": r.choice(["Working", "Commercial associate", "Pensioner", "State servant"], n),
        "NAME_EDUCATION_TYPE": r.choice(["Secondary", "Higher education", "Incomplete higher"], n),
        "NAME_FAMILY_STATUS": r.choice(["Married", "Single / not married", "Civil marriage", "Unknown"], n),
        "NAME_HOUSING_TYPE": r.choice(["House / apartment", "With parents", "Rented apartment"], n),
        "OCCUPATION_TYPE": r.choice(["Laborers", "Drivers", "Accountants", "Sales staff", "Core staff", None], n, p=[.3, .2, .1, .15, .15, .1]),
        "ORGANIZATION_TYPE": r.choice(["Business Entity Type 3", "Self-employed", "Government", "XNA", "Construction"], n),
        "FLAG_MOBIL": 1,
        "CNT_CHILDREN": r.randint(0, 4, n),
        "CNT_FAM_MEMBERS": r.randint(1, 6, n).astype(float),
        "REGION_POPULATION_RELATIVE": r.uniform(0.001, 0.05, n),
        "REGION_RATING_CLIENT": r.randint(1, 4, n).astype(float),
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": credit * r.uniform(0.8, 1.05, n),
        "DAYS_BIRTH": (-age * 365.25).astype(int),
        "DAYS_EMPLOYED": (-r.randint(0, 40, n) * 365).astype(int),
        "DAYS_REGISTRATION": (-r.randint(0, 60, n) * 365).astype(int),
        "DAYS_ID_PUBLISH": (-r.randint(0, 20, n) * 365).astype(int),
        "DAYS_LAST_PHONE_CHANGE": (-r.randint(0, 10, n) * 365).astype(float),
        "OWN_CAR_AGE": np.where(r.rand(n) < 0.35, r.uniform(0, 70, n), np.nan),
        "EXT_SOURCE_1": ext1, "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": ext3,
    })
    # plant the anomalies the cleaning rules must catch
    idx = np.where(df["NAME_INCOME_TYPE"].values == "Pensioner")[0][: len(df) // 5]
    df.loc[df.index[idx], "DAYS_EMPLOYED"] = 365243
    df.loc[: n // 20, "EXT_SOURCE_1"] = "," + df.loc[: n // 20, "EXT_SOURCE_1"].astype(str)
    df.loc[: n // 30, "EXT_SOURCE_3"] = " " + df.loc[: n // 30, "EXT_SOURCE_3"].astype(str)
    # planted default signal: bureau scores down, burden up -> higher risk
    logit = np.log(0.08 / 0.92) + 4.0 * (0.35 - ext2) + 2.5 * (0.35 - ext3) \
        + 1.0 * (credit / income - 3.0) / 3.0 - 0.4 * age / 10
    df["TARGET"] = r.binomial(1, 1 / (1 + np.exp(-logit)))
    return df

train, test = synth(N, 0), synth(N // 2, 1)
sample_sub = pd.DataFrame({"SK_ID_CURR": test["SK_ID_CURR"], "TARGET": 0.08})
print(f"synthetic train {train.shape} (default rate {train.TARGET.mean():.2%}) | test {test.shape}")

# ---------------------------------------------------------------- pipeline (same rules)
from sklearn.model_selection import StratifiedKFold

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
ids_test = test["SK_ID_CURR"].values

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

skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
folds = list(skf.split(train_raw, y))
TE_train = pd.DataFrame(index=train_raw.index, columns=[f"TE_{c}" for c in TE_COLS], dtype="float32")
for k, (itr, iva) in enumerate(folds):
    st, g = te_stats(train_raw.iloc[itr], y[itr])
    TE_train.iloc[iva] = apply_te(train_raw.iloc[iva], st, g).values
st_full, g_full = te_stats(train_raw, y)
TE_test = apply_te(test_raw, st_full, g_full)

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
print(f"X {X.shape} | all finite after fill: {np.isfinite(X.fillna(0).values).all()}")
assert np.isfinite(X.fillna(0).values).all()

# ---------------------------------------------------------------- mini zoo on identical folds
def es_split(X_tr, y_tr, frac=0.1):
    rs = np.random.RandomState(SEED)
    idx = rs.permutation(len(X_tr))
    return idx[int(frac * len(X_tr)):], idx[: int(frac * len(X_tr))]

ZOO = [("HGB", "oh"), ("LR", "oh")]
try:
    import lightgbm as lgb; ZOO.append(("LGB", "oh"))
except ImportError:
    pass
try:
    import xgboost as xgb; ZOO.append(("XGB", "oh"))
except ImportError:
    pass

def fit(name, seed, X_tr, y_tr):
    if name == "HGB":
        m = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=300, max_leaf_nodes=31,
            min_samples_leaf=30, early_stopping=True, random_state=seed)
        m.fit(X_tr, y_tr); return m
    if name == "LR":
        m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=1000, random_state=seed))])
        m.fit(X_tr, y_tr); return m
    if name == "LGB":
        ti, vi = es_split(X_tr, y_tr)
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.06, num_leaves=31,
            min_child_samples=30, random_state=seed, verbose=-1)
        m.fit(X_tr.iloc[ti], y_tr[ti], eval_set=[(X_tr.iloc[vi], y_tr[vi])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        return m
    if name == "XGB":
        ti, vi = es_split(X_tr, y_tr)
        m = xgb.XGBClassifier(n_estimators=300, learning_rate=0.06, max_leaves=31,
            tree_method="hist", early_stopping_rounds=50, eval_metric="auc",
            random_state=seed, verbosity=0)
        m.fit(X_tr.iloc[ti], y_tr[ti], eval_set=[(X_tr.iloc[vi], y_tr[vi])], verbose=False)
        return m
    raise ValueError(name)

N_ = len(X)
oof, tst = {}, {}
for name, frame in ZOO:
    o = np.zeros(N_); t = np.zeros(len(X_test))
    for k, (itr, iva) in enumerate(folds, 1):
        model = fit(name, SEED, X.iloc[itr], y[itr])
        o[iva] = model.predict_proba(X.iloc[iva])[:, 1]
        t += model.predict_proba(X_test)[:, 1] / len(folds)
    oof[name], tst[name] = o, t
    a = roc_auc_score(y, o)
    assert a > 0.5, f"{name} failed to learn the planted signal (AUC {a:.3f})"
    print(f"{name:4s} OOF AUC {a:.5f}")

def rank(a):
    return pd.Series(a).rank(pct=True).values

names = [n for n, _ in ZOO]
Z = np.column_stack([rank(oof[n]) for n in names])
stack = LogisticRegression(max_iter=1000).fit(Z, y).predict_proba(Z)[:, 1]
print(f"stack OOF AUC {roc_auc_score(y, stack):.5f}")
assert roc_auc_score(y, stack) > 0.5

print("\nSMOKE TEST PASSED — cleaning, TE, assembly, zoo fits and stacking all work on this machine.")
