# 10 — CatBoost check (T3)

**Question.** At `phase2_frac` 1.0, CatBoost on the SHAP top-10 (02, 0.6559) and on LLM
top-10 + coordinates (09, 0.6590) scored well below the plain LLM top-10 (06, 0.6745), on all
three seeds. The other GBDTs did not show this. Why?

**Answer: training budget, not features.** The losing runs were tuned in Phase 1 (10 % of
train) to lr 0.03 / depth 6; the winner to lr 0.1 / depth 8. At lr 0.03, CatBoost on the full
training split runs into the iteration cap (`common/gbdt.MAX_ROUNDS` = 2000) before early
stopping fires.

## 1. Same parameters for every feature set (`check_params.py`, seed 42, 1.0)

| feature set | lr 0.03 / depth 6 / l2 1 | lr 0.1 / depth 8 / l2 10 |
|---|---|---|
| SHAP top-10 (02) | 0.6558 (capped, 1999) | **0.6774** (1995) |
| LLM top-10 (06) | 0.6590 (capped, 1999) | 0.6759 (1991) |
| LLM top-10 + coords (09) | 0.6591 (1998) | 0.6770 (1908) |

With equal parameters the three sets are within 0.002 (SHAP slightly ahead). The reversal
and the "coordinates cost CatBoost 0.016" note from T4 were both parameter artifacts.
Full table: `params_check.md`.

## 2. Does the cap bind elsewhere? (`cap_check.py`, all features, 01b params, seed 42, 1.0)

| model | cap 2000 | cap 10,000 | best iteration at 10,000 |
|---|---|---|---|
| LightGBM (lr 0.03) | 0.6682 (1998, capped) | **0.6763** (+0.008) | 4252 |
| CatBoost (lr 0.03) | 0.6776 | **0.6817** (+0.004) | 4845 (66 min) |
| XGBoost (lr 0.03) | 0.6828 (1698, early-stopped) | — | — |

So every LightGBM / CatBoost result at 1.0 whose Phase-1 winner is lr 0.03 is cut off by the
cap: the numbers are lower bounds, and arm differences at 1.0 mix feature effects with how far
each run got. Results at 0.1 are not affected (the 10 % fits early-stop well before 2000;
e.g. 805 iterations in `rank.py`). XGBoost at 1.0 is not affected.

## 3. CatBoost's own SHAP top-10 (arm `catboost_shap`, `rank.py` + `config.yaml`)

`rank.py` ranks features by CatBoost TreeSHAP with the 02_2020_train day protocol (fit on
FL_DAY 1–7, explain FL_DAY 8–9, no leakage). Top-10: ORIGIN_INDEX, DEST_INDEX, OP_CARRIER,
CRS_ELAPSED_TIME, O_TEMP, O_LONGITUDE, OP_CARRIER_FL_NUM, CRS_DEP_TIME_MIN, O_LATITUDE,
FL_WEEK — indices first, unlike the MLP's ranking (coordinates first).

Mean AUC over seeds 42/43/44 (`abs`):

| model | p | CatBoost-SHAP top-10 (10) | MLP-SHAP top-10 (02) | LLM top-10 (06) | all features (01b) |
|---|---|---|---|---|---|
| LightGBM | 0.1 | 0.6389 | 0.6399 | 0.6309 | 0.6417 |
| XGBoost | 0.1 | 0.6415 | 0.6418 | 0.6338 | 0.6443 |
| CatBoost | 0.1 | **0.6450** | 0.6371 | 0.6355 | 0.6459 |
| LightGBM | 1.0 | 0.6639 | 0.6691 | 0.6585 | 0.6682 |
| XGBoost | 1.0 | 0.6780 | 0.6828 | 0.6729 | 0.6829 |
| CatBoost | 1.0 | 0.6768 | 0.6559 | 0.6745 | 0.6768 |

At 0.1 (no cap issue) a ranking matched to the model helps: CatBoost on its own top-10 is
+0.008 over the MLP ranking and within 0.001 of all features, while LightGBM / XGBoost do
slightly better with the MLP ranking. A SHAP ranking is specific to the model it explains.
The 1.0 rows carry the cap caveat above.

## Run

```bash
A=exp/Tab_exp/ablations/followups/10_catboost_check
uv run python $A/rank.py                                    # -> catboost_shap_ranking.csv
uv run python $A/run.py --seed 42 --models LightGBM,XGBoost,CatBoost [--set training.phase2_frac=1.0]
uv run python $A/check_params.py --set-name shap10 --params b --seed 42; uv run python $A/check_params.py --summary
uv run python $A/cap_check.py LightGBM 10000
```
