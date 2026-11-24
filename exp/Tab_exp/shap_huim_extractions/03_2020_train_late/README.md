# 03_2020_train_late — `late` target, 2020 train days, delay-cost HUIM

Extraction for the **`late`** comparison target (TODO 6). `abs` stays the primary target;
its extraction is [`02_2020_train`](../02_2020_train/), which this folder does not touch.
`run.py` runs `../02_2020_train/run.py` with this folder's `config.yaml`; all outputs land
here (`csvs/`, `txt/`).

```bash
uv run python exp/Tab_exp/shap_huim_extractions/03_2020_train_late/run.py
```

## Definitions

- **Label:** `late` = ARR_DELAY > 15 (8.4% of 2020 test rows; `abs` = |ARR_DELAY| > 15).
- **Data:** 2020, train days only (FL_DAY ≤ 9), 10% sample, seed 42 — same split as
  `02_2020_train` (FL_DAY 1–7 fit the MLP, 8–9 early stopping + explained rows).
- **SHAP ranking** (`shap_feature_importance.csv`, used by arms 02/03 with `--target late`):
  same MLP and SHAP settings as `02_2020_train`, but SHAP explains **P(late)**
  (`shap.output: proba`). With 8.4% positives the MLP's hard labels are almost all 0, so
  explaining labels (as `02_2020_train` does for `abs`) would give near-zero attributions.
- **HUIM utility (delay cost, not SHAP):** one transaction per flight of the train-day
  sample, containing all its items (`COL=value` / `COL=VeryLow..VeryHigh`, 5 quantile bins
  fit on the train split, as the ablations match them):
  - **drivers** = late flights; every item carries the flight's **ARR_DELAY** (minutes);
  - **protectors** = non-late flights; every item carries **15 − ARR_DELAY** (the margin
    below the threshold, so early arrivals weigh most);
  - weights are integers, at least 1.
- **Mining:** PAMI EFIM, `minUtil` = p98 of transaction utilities (fallback p75), patterns
  sorted by **numeric** utility.

The utility definition and the tractability guards follow the repo's earlier delay-cost
mining (`ablations/representation/bakeoff/huim/mine.py`): at most 4,000 transactions per
class (seeded sample), `OP_CARRIER_FL_NUM` items excluded (high-cardinality, noisy), and
patterns longer than 3 items dropped (they rarely fire as 0/1 columns). Full-row
transactions give EFIM a much larger search space than the SHAP-filtered ones of
`02_2020_train`; the guards keep the mining tractable.

`csvs/extraction_meta.json` records the row counts, thresholds and run time.
