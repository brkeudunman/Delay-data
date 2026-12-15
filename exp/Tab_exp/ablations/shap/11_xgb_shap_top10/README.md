# 11 — XGBoost-SHAP top-10

**Question.** Arm 02 takes its top-10 from an MLP's SHAP ranking (`02_2020_train`). SHAP
rankings are specific to the model they explain (follow-up 10, T3). Which top-10 does a
ranking from XGBoost give, and how do the models do on it compared with the MLP-SHAP
top-10 (02) and all features (01b)?

Why XGBoost: it is the one GBDT the 2000-tree cap does not cut off at `phase2_frac` 1.0
(T6: it early-stops around 1700), so its 1.0 numbers are not lower bounds. Its TreeSHAP is
exact and cheap enough to explain every held-out training row.

## Method (`rank.py`)

Same leakage-safe day protocol as `02_2020_train` and `shap/10_catboost_check/rank.py`:

- fit XGBoost on a 10% sample of FL_DAY 1–7 (97,551 rows, seed = `run.phase1_seed` 42),
  early stopping on 10% of FL_DAY 8–9 (28,266 rows);
- params = 01b's Phase-1 XGBoost winner on all features (`best_params.json`, `abs`):
  lr 0.03, max_depth 10, min_child_weight 10, colsample_bytree 0.7; `common/gbdt.py`
  adapter (hist, 4 threads, label-encoded categoricals as numeric codes);
- mean |SHAP| from exact TreeSHAP (`booster.predict(DMatrix, pred_contribs=True)`, bias
  column dropped, trees up to the best iteration) over **all** remaining FL_DAY 8–9 rows
  (254,399; no cap). This took 881 s on 4 CPU threads. Validation and test days are never read.

Differences from 02's MLP extraction:
- **Explained output:** TreeSHAP explains the margin (the log-odds of P(delayed)). 02
  explains the MLP's hard labels (`shap.output: label`, model-agnostic `shap.Explainer`
  on the predict function). The scales are not comparable, only the orders are.
- **Sample:** 254,399 explained rows, not 1,000 rows against a 200-row background.
  TreeSHAP is exact for the tree model and needs no background sample.

Output: `xgboost_shap_ranking.csv` (`Feature,Mean|SHAP|`, sorted descending, the same format
as 10's CSV). `config.yaml` reads its first 10 rows (`features.mode: llm_only`, which here
means "top_n rows of a ranked Feature CSV"; extraction = `xgboost_shap_ranking`).
Training settings: `../../common/base_config.yaml`, no overrides (`check_configs` OK).

## Top-10 (best iteration 364)

| # | feature | mean \|SHAP\| (log-odds) |
|---|---|---|
| 1 | CRS_ELAPSED_TIME | 0.1622 |
| 2 | O_LATITUDE | 0.1239 |
| 3 | O_LONGITUDE | 0.1047 |
| 4 | OP_CARRIER | 0.0992 |
| 5 | D_LONGITUDE | 0.0879 |
| 6 | O_TEMP | 0.0831 |
| 7 | D_LATITUDE | 0.0710 |
| 8 | CRS_DEP_TIME_MIN | 0.0493 |
| 9 | D_TEMP | 0.0445 |
| 10 | FL_WEEK | 0.0441 |

Next: CRS_ARR_TIME_MIN 0.0430, ORIGIN_INDEX 0.0404, OP_CARRIER_FL_NUM 0.0398, DEST_INDEX 0.0379.
Positions 8–14 are close together (0.038–0.049), so the cut at 10 is not sharp there.

## Comparison with the other SHAP rankings

| vs | top-10 overlap | shared | only in XGBoost top-10 | Spearman ρ (all 18 features) |
|---|---|---|---|---|
| MLP-SHAP (`02_2020_train`) | 7/10 | CRS_ELAPSED_TIME, O_LAT/LON, D_LAT/LON, O_TEMP, CRS_DEP_TIME_MIN | OP_CARRIER, D_TEMP, FL_WEEK | 0.672 |
| CatBoost-SHAP (follow-up 10) | 7/10 | CRS_ELAPSED_TIME, O_LAT/LON, OP_CARRIER, O_TEMP, CRS_DEP_TIME_MIN, FL_WEEK | D_LATITUDE, D_LONGITUDE, D_TEMP | 0.459 |

(MLP vs CatBoost for reference: 7/10, ρ = 0.437.)

XGBoost, like the MLP, ranks the continuous coordinates over the airport indices: all four
coordinates are in its top-10, and ORIGIN_INDEX / DEST_INDEX are 12th and 14th. CatBoost
ranks the indices 1st and 2nd. The main change from 02 is the swap of the two
indices and O_WSPD for OP_CARRIER, D_TEMP and FL_WEEK, so the top-10 has two
categorical columns (OP_CARRIER, FL_WEEK) instead of two index columns.

## Run

```bash
A=exp/Tab_exp/ablations/shap/11_xgb_shap_top10
uv run python $A/rank.py                    # -> xgboost_shap_ranking.csv (~15 min on CPU, mostly TreeSHAP)
M=MLP,AutoInt,ResNet,FTTransformer,LightGBM,XGBoost,CatBoost
uv run python $A/run.py --seed 42 --models $M
uv run python $A/run.py --seed 43 --models $M --reuse-params
uv run python $A/run.py --seed 44 --models $M --reuse-params
# full training split: add  --set training.phase2_frac=1.0  (same seeds)
```

LightGBM / CatBoost numbers at 1.0 are lower bounds (2000-tree cap, T6). Compare GBDTs
at 1.0 with XGBoost.

## Results

Pending (run on Colab / locally). The smoke test (seed 42, XGBoost, `n_iter=1`, `cv=2`,
scratch out-dir) only checks that the arm runs. It is not a result.
