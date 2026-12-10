# Data

The competition data is **not** distributed with this repository. Download it from the
competition platform (GCI Global 2026 in-class set, derived from the Home Credit Default
Risk dataset) and place the three files here:

```
data/
├── train.csv              # 171,202 loan applications, includes the TARGET column (8.07 % default rate)
├── test.csv               # 61,500 applications, no TARGET
└── sample_submission.csv  # SK_ID_CURR + TARGET template
```

Notes:

- `test.csv` must be read with `encoding="utf-8-sig"` (BOM) — the pipeline does this for you.
- The provided files contain known quirks (comma-corrupted `EXT_SOURCE_1/3` cells,
  `DAYS_EMPLOYED = 365243` sentinel, `XNA` category codes). `prepare_raw()` in the
  pipeline handles all of them — see the table in the main README.
- Nothing here is committed to git (`data/*.csv` is in `.gitignore`).

No data to download? You can still verify the environment and rebuild the recorded
submission without it:

```bash
python scripts/smoke_test.py        # synthetic data, end-to-end check
python scripts/reproduce_stack.py   # rebuilds the recorded submission from results/oof_preds.npz
```
