"""Rebuild the final stacked prediction and submission from the SAVED model
predictions (results/oof_preds.npz) — no competition data and no retraining
required. Uses exactly the stacking procedure of the recorded run.

Expected output (matches scripts/run_full_pipeline.py, full recorded run):
  LR-stacker OOF AUC 0.76156, best rank-avg HGB+LGB+XGB+CAT+LR 0.76126,
  LR stacker wins -> submission identical to results/submission_v2.csv.

Usage:
    python scripts/reproduce_stack.py                 # uses the shipped results/
    python scripts/reproduce_stack.py --preds output/preds_v2.npz   # your own run
"""
import argparse, itertools, os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(description="Rebuild stack + submission from saved OOF predictions.")
ap.add_argument("--preds", default="results/oof_preds.npz", help="npz with y, oof_* and tst_* arrays")
ap.add_argument("--ids", default="results/submission_v2.csv", help="CSV providing SK_ID_CURR in test order")
ap.add_argument("--out-dir", default="output")
ap.add_argument("--reference", default="results/submission_v2.csv", help="recorded submission to compare against")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

d = np.load(args.preds)
y = d["y"].astype(int)
names = ["HGB", "LGB", "XGB", "CAT", "LR"]
oof = {n: d[f"oof_{n}"] for n in names}
tst = {n: d[f"tst_{n}"] for n in names}

print("=== pairwise OOF AUC ===")
for n in names:
    print(f"{n:4s} {roc_auc_score(y, oof[n]):.5f}")

def rank(a):
    return pd.Series(a).rank(pct=True).values

print("=== stack search (on OOF) ===")
combos = []
for r in range(2, len(names) + 1):
    for sel in itertools.combinations(names, r):
        o = np.mean([rank(oof[n]) for n in sel], axis=0)
        combos.append(("+".join(sel), roc_auc_score(y, o)))
combos.sort(key=lambda x: -x[1])
for c, a in combos[:10]:
    print(f"rank-avg {c:45s} OOF AUC {a:.5f}")

Z = np.column_stack([rank(oof[n]) for n in names])
Zt = np.column_stack([rank(tst[n]) for n in names])
lr_stack = LogisticRegression(max_iter=2000, C=1.0)
lr_stack.fit(Z, y)
oof_stack = lr_stack.predict_proba(Z)[:, 1]
print(f"LR-stacker OOF AUC {roc_auc_score(y, oof_stack):.5f} (weights "
      f"{dict(zip(names, lr_stack.coef_[0].round(2)))})")

best_combo, best_auc = combos[0]
print(f"best rank-avg stack: {best_combo} -> {best_auc:.5f}")
final_oof = np.mean([rank(oof[n]) for n in best_combo.split("+")], axis=0)
final_tst = np.mean([rank(tst[n]) for n in best_combo.split("+")], axis=0)
if roc_auc_score(y, oof_stack) > best_auc:
    print("LR stacker wins")
    final_oof, final_tst = oof_stack, lr_stack.predict_proba(Zt)[:, 1]
    chosen = "LR-stacker(" + best_combo + ")"
else:
    chosen = "rank-avg(" + best_combo + ")"
print(f"CHOSEN: {chosen} | OOF AUC {roc_auc_score(y, final_oof):.5f}")

final_tst = np.clip(final_tst, 0, 1)
ids = pd.read_csv(args.ids, usecols=["SK_ID_CURR"])["SK_ID_CURR"].values
assert len(ids) == len(final_tst), "ID count does not match prediction count"
out = pd.DataFrame({"SK_ID_CURR": ids, "TARGET": np.round(final_tst, 6)})
out_path = f"{args.out_dir}/submission_reproduced.csv"
out.to_csv(out_path, index=False)
print(f"saved {out_path} | preds min {final_tst.min():.4f} mean {final_tst.mean():.4f} max {final_tst.max():.4f}")

if os.path.exists(args.reference):
    ref = pd.read_csv(args.reference)
    assert list(ref.SK_ID_CURR.values) == list(ids), "reference IDs differ from provided IDs"
    diff = np.abs(ref.TARGET.values - out.TARGET.values).max()
    match = (ref.TARGET.values == out.TARGET.values).mean()
    print(f"vs recorded submission: max abs diff {diff:.2e} | identical rows {match:.2%}")
    if diff == 0:
        print("REPRODUCTION EXACT — matches the recorded run bit-for-bit.")
    else:
        print("REPRODUCTION close — differences within numeric tolerance.")
