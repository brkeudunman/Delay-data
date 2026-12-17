# Arm 12 — SHAP / LLM ranking matrices (generated)

Written by `build_matrices.py`; do not edit by hand. Interpretation: `README.md`.

Feature universe (18): Datasets/Aeolus/Flight_Tab/Tab/data_info_2020.yaml minus ['FLIGHTS', 'FL_DAY', 'FL_MONTH', 'FL_YEAR'].

Rankers: MLP-SHAP 2020, MLP-SHAP 2024, CatBoost-SHAP, XGBoost-SHAP, TabPFN-SHAP, qwen2.5:7b data-free, qwen2.5:7b data-informed, gemma2:9b data-free, llama3.1:8b data-free, mistral:7b data-free. Rank = row position in the ranker's CSV after restricting it to the universe (the order the runner's `head(top_n)` uses).

- MLP-SHAP 2024: dropped (not selectable) ['FL_DAY']
- qwen2.5:7b data-free: dropped (not selectable) ['FL_DAY']
- qwen2.5:7b data-informed: dropped (not selectable) ['FL_DAY']
- gemma2:9b data-free: dropped (not selectable) ['FL_DAY']
- llama3.1:8b data-free: dropped (not selectable) ['FL_DAY']
- mistral:7b data-free: dropped (not selectable) ['FL_DAY']

## Fused ranking (RRF, k = 60: 1 x MLP-SHAP 2020 + 1 x qwen2.5:7b data-free)

| # | MLP-SHAP 2020 | qwen2.5:7b data-free | RRF fusion.yaml |
|---|---|---|---|
| 1 | O_LONGITUDE | ORIGIN_INDEX | ORIGIN_INDEX |
| 2 | O_LATITUDE | O_PRCP | CRS_ELAPSED_TIME |
| 3 | CRS_ELAPSED_TIME | O_WSPD | O_WSPD |
| 4 | O_TEMP | OP_CARRIER | O_LATITUDE |
| 5 | D_LONGITUDE | CRS_DEP_TIME_MIN | DEST_INDEX |
| 6 | D_LATITUDE | DEST_INDEX | O_LONGITUDE |
| 7 | DEST_INDEX | FL_WEEK | CRS_DEP_TIME_MIN |
| 8 | ORIGIN_INDEX | CRS_ELAPSED_TIME | O_TEMP |
| 9 | O_WSPD | CRS_ARR_TIME_MIN | O_PRCP |
| 10 | CRS_DEP_TIME_MIN | D_PRCP | OP_CARRIER |

| # | Feature | RRF_Score | rank MLP-SHAP 2020 | rank qwen2.5:7b data-free | in top-10 of |
|---|---|---|---|---|---|
| 1 | ORIGIN_INDEX | 0.031099 | 8 | 1 | MLP-SHAP 2020, qwen2.5:7b data-free |
| 2 | CRS_ELAPSED_TIME | 0.030579 | 3 | 8 | MLP-SHAP 2020, qwen2.5:7b data-free |
| 3 | O_WSPD | 0.030366 | 9 | 3 | MLP-SHAP 2020, qwen2.5:7b data-free |
| 4 | O_LATITUDE | 0.030214 | 2 | 11 | MLP-SHAP 2020 |
| 5 | DEST_INDEX | 0.030077 | 7 | 6 | MLP-SHAP 2020, qwen2.5:7b data-free |
| 6 | O_LONGITUDE | 0.029727 | 1 | 15 | MLP-SHAP 2020 |
| 7 | CRS_DEP_TIME_MIN | 0.02967 | 10 | 5 | MLP-SHAP 2020, qwen2.5:7b data-free |
| 8 | O_TEMP | 0.029324 | 4 | 13 | MLP-SHAP 2020 |
| 9 | O_PRCP | 0.02895 | 18 | 2 | qwen2.5:7b data-free |
| 10 | OP_CARRIER | 0.028783 | 16 | 4 | qwen2.5:7b data-free |

- MLP-SHAP 2020 top-10 features not in the fused top-10: D_LONGITUDE, D_LATITUDE
- qwen2.5:7b data-free top-10 features not in the fused top-10: FL_WEEK, CRS_ARR_TIME_MIN, D_PRCP

## Rank matrix

| Feature | MLP-SHAP 2020 | MLP-SHAP 2024 | CatBoost-SHAP | XGBoost-SHAP | TabPFN-SHAP | qwen2.5:7b data-free | qwen2.5:7b data-informed | gemma2:9b data-free | llama3.1:8b data-free | mistral:7b data-free | RRF fusion.yaml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| O_LONGITUDE | 1 | 1 | 6 | 3 | 2 | 15 | 15 | 15 | 13 | 15 | 6 |
| O_LATITUDE | 2 | 7 | 9 | 2 | 4 | 11 | 12 | 14 | 16 | 14 | 4 |
| CRS_ELAPSED_TIME | 3 | 3 | 4 | 1 | 1 | 8 | 1 | 9 | 4 | 10 | 2 |
| O_TEMP | 4 | 4 | 5 | 6 | 5 | 13 | 13 | 10 | 9 | 12 | 8 |
| D_LONGITUDE | 5 | 9 | 11 | 5 | 3 | 17 | 17 | 18 | 15 | 17 | 11 |
| D_LATITUDE | 6 | 15 | 16 | 7 | 11 | 16 | 16 | 16 | 18 | 16 | 12 |
| DEST_INDEX | 7 | 14 | 2 | 14 | 13 | 6 | 6 | 4 | 5 | 9 | 5 |
| ORIGIN_INDEX | 8 | 10 | 1 | 12 | 9 | 1 | 2 | 2 | 3 | 3 | 1 |
| O_WSPD | 9 | 11 | 15 | 15 | 7 | 3 | 10 | 7 | 8 | 7 | 3 |
| CRS_DEP_TIME_MIN | 10 | 6 | 8 | 8 | 10 | 5 | 8 | 5 | 2 | 2 | 7 |
| OP_CARRIER_FL_NUM | 11 | 5 | 7 | 13 | 8 | 18 | 18 | 17 | 17 | 18 | 18 |
| D_TEMP | 12 | 13 | 14 | 9 | 14 | 12 | 14 | 11 | 7 | 13 | 15 |
| D_WSPD | 13 | 17 | 13 | 16 | 15 | 14 | 11 | 8 | 12 | 5 | 17 |
| CRS_ARR_TIME_MIN | 14 | 8 | 12 | 11 | 12 | 9 | 3 | 13 | 11 | 1 | 14 |
| FL_WEEK | 15 | 18 | 10 | 10 | 16 | 7 | 5 | 12 | 10 | 8 | 13 |
| OP_CARRIER | 16 | 2 | 3 | 4 | 6 | 4 | 9 | 3 | 6 | 6 | 10 |
| D_PRCP | 17 | 16 | 18 | 17 | 17 | 10 | 7 | 6 | 14 | 11 | 16 |
| O_PRCP | 18 | 12 | 17 | 18 | 18 | 2 | 4 | 1 | 1 | 4 | 9 |

## Spearman ρ

|  | MLP-SHAP 2020 | MLP-SHAP 2024 | CatBoost-SHAP | XGBoost-SHAP | TabPFN-SHAP | qwen2.5:7b data-free | qwen2.5:7b data-informed | gemma2:9b data-free | llama3.1:8b data-free | mistral:7b data-free | RRF fusion.yaml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP-SHAP 2020 | 1.0 | 0.457 | 0.437 | 0.672 | 0.792 | -0.368 | -0.331 | -0.451 | -0.236 | -0.505 | 0.575 |
| MLP-SHAP 2024 | 0.457 | 1.0 | 0.575 | 0.653 | 0.806 | -0.067 | -0.133 | -0.127 | 0.102 | -0.131 | 0.383 |
| CatBoost-SHAP | 0.437 | 0.575 | 1.0 | 0.459 | 0.542 | 0.17 | 0.176 | 0.152 | 0.315 | 0.053 | 0.509 |
| XGBoost-SHAP | 0.672 | 0.653 | 0.459 | 1.0 | 0.798 | -0.282 | -0.23 | -0.439 | -0.156 | -0.381 | 0.356 |
| TabPFN-SHAP | 0.792 | 0.806 | 0.542 | 0.798 | 1.0 | -0.249 | -0.292 | -0.381 | -0.158 | -0.397 | 0.525 |
| qwen2.5:7b data-free | -0.368 | -0.067 | 0.17 | -0.282 | -0.249 | 1.0 | 0.794 | 0.858 | 0.822 | 0.785 | 0.538 |
| qwen2.5:7b data-informed | -0.331 | -0.133 | 0.176 | -0.23 | -0.292 | 0.794 | 1.0 | 0.676 | 0.688 | 0.777 | 0.377 |
| gemma2:9b data-free | -0.451 | -0.127 | 0.152 | -0.439 | -0.381 | 0.858 | 0.676 | 1.0 | 0.822 | 0.734 | 0.346 |
| llama3.1:8b data-free | -0.236 | 0.102 | 0.315 | -0.156 | -0.158 | 0.822 | 0.688 | 0.822 | 1.0 | 0.705 | 0.488 |
| mistral:7b data-free | -0.505 | -0.131 | 0.053 | -0.381 | -0.397 | 0.785 | 0.777 | 0.734 | 0.705 | 1.0 | 0.193 |
| RRF fusion.yaml | 0.575 | 0.383 | 0.509 | 0.356 | 0.525 | 0.538 | 0.377 | 0.346 | 0.488 | 0.193 | 1.0 |

## Top-10 Jaccard

|  | MLP-SHAP 2020 | MLP-SHAP 2024 | CatBoost-SHAP | XGBoost-SHAP | TabPFN-SHAP | qwen2.5:7b data-free | qwen2.5:7b data-informed | gemma2:9b data-free | llama3.1:8b data-free | mistral:7b data-free | RRF fusion.yaml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP-SHAP 2020 | 1.0 | 0.538 | 0.538 | 0.538 | 0.667 | 0.333 | 0.333 | 0.429 | 0.429 | 0.333 | 0.667 |
| MLP-SHAP 2024 | 0.538 | 1.0 | 0.667 | 0.538 | 0.818 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.538 |
| CatBoost-SHAP | 0.538 | 0.667 | 1.0 | 0.538 | 0.667 | 0.429 | 0.429 | 0.429 | 0.538 | 0.429 | 0.667 |
| XGBoost-SHAP | 0.538 | 0.538 | 0.538 | 1.0 | 0.538 | 0.25 | 0.25 | 0.25 | 0.429 | 0.25 | 0.429 |
| TabPFN-SHAP | 0.667 | 0.818 | 0.667 | 0.538 | 1.0 | 0.333 | 0.333 | 0.429 | 0.429 | 0.333 | 0.667 |
| qwen2.5:7b data-free | 0.333 | 0.333 | 0.429 | 0.25 | 0.333 | 1.0 | 1.0 | 0.667 | 0.667 | 0.818 | 0.538 |
| qwen2.5:7b data-informed | 0.333 | 0.333 | 0.429 | 0.25 | 0.333 | 1.0 | 1.0 | 0.667 | 0.667 | 0.818 | 0.538 |
| gemma2:9b data-free | 0.429 | 0.333 | 0.429 | 0.25 | 0.429 | 0.667 | 0.667 | 1.0 | 0.667 | 0.667 | 0.667 |
| llama3.1:8b data-free | 0.429 | 0.333 | 0.538 | 0.429 | 0.429 | 0.667 | 0.667 | 0.667 | 1.0 | 0.667 | 0.667 |
| mistral:7b data-free | 0.333 | 0.333 | 0.429 | 0.25 | 0.333 | 0.818 | 0.818 | 0.667 | 0.667 | 1.0 | 0.538 |
| RRF fusion.yaml | 0.667 | 0.538 | 0.667 | 0.429 | 0.667 | 0.538 | 0.538 | 0.667 | 0.667 | 0.538 | 1.0 |

## Top-5 Jaccard

|  | MLP-SHAP 2020 | MLP-SHAP 2024 | CatBoost-SHAP | XGBoost-SHAP | TabPFN-SHAP | qwen2.5:7b data-free | qwen2.5:7b data-informed | gemma2:9b data-free | llama3.1:8b data-free | mistral:7b data-free | RRF fusion.yaml |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP-SHAP 2020 | 1.0 | 0.429 | 0.25 | 0.667 | 1.0 | 0.0 | 0.111 | 0.0 | 0.111 | 0.0 | 0.25 |
| MLP-SHAP 2024 | 0.429 | 1.0 | 0.429 | 0.429 | 0.429 | 0.111 | 0.111 | 0.111 | 0.111 | 0.0 | 0.111 |
| CatBoost-SHAP | 0.25 | 0.429 | 1.0 | 0.25 | 0.25 | 0.25 | 0.25 | 0.429 | 0.429 | 0.111 | 0.429 |
| XGBoost-SHAP | 0.667 | 0.429 | 0.25 | 1.0 | 0.667 | 0.111 | 0.111 | 0.111 | 0.111 | 0.0 | 0.25 |
| TabPFN-SHAP | 1.0 | 0.429 | 0.25 | 0.667 | 1.0 | 0.0 | 0.111 | 0.0 | 0.111 | 0.0 | 0.25 |
| qwen2.5:7b data-free | 0.0 | 0.111 | 0.25 | 0.111 | 0.0 | 1.0 | 0.25 | 0.667 | 0.429 | 0.429 | 0.25 |
| qwen2.5:7b data-informed | 0.111 | 0.111 | 0.25 | 0.111 | 0.111 | 0.25 | 1.0 | 0.25 | 0.429 | 0.429 | 0.25 |
| gemma2:9b data-free | 0.0 | 0.111 | 0.429 | 0.111 | 0.0 | 0.667 | 0.25 | 1.0 | 0.667 | 0.429 | 0.25 |
| llama3.1:8b data-free | 0.111 | 0.111 | 0.429 | 0.111 | 0.111 | 0.429 | 0.429 | 0.667 | 1.0 | 0.429 | 0.429 |
| mistral:7b data-free | 0.0 | 0.0 | 0.111 | 0.0 | 0.0 | 0.429 | 0.429 | 0.429 | 0.429 | 1.0 | 0.111 |
| RRF fusion.yaml | 0.25 | 0.111 | 0.429 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.429 | 0.111 | 1.0 |

## Test AUC, phase2_frac 0.1, target abs (mean ± std over seeds)

| feature set | MLP | AutoInt | ResNet | FTTransformer | LightGBM | XGBoost | CatBoost |
|---|---|---|---|---|---|---|---|
| 01b all features | 0.5906 ± 0.0024 | 0.6289 ± 0.0027 | 0.5931 ± 0.0032 | 0.6286 ± 0.0007 | 0.6417 ± 0.0005 | 0.6443 ± 0.0004 | 0.6459 ± 0.0005 |
| 02 MLP-SHAP top-10 | 0.6050 ± 0.0048 | 0.6251 ± 0.0021 | 0.5956 ± 0.0027 | 0.6263 ± 0.0022 | 0.6399 ± 0.0007 | 0.6418 ± 0.0003 | 0.6371 ± 0.0003 |
| 02b MLP-SHAP top-5 | 0.6172 ± 0.0036 | 0.6167 ± 0.0034 | 0.6013 ± 0.0010 | 0.6101 ± 0.0053 | 0.6334 ± 0.0004 | 0.6349 ± 0.0005 | 0.6361 ± 0.0007 |
| 06 LLM top-10 | 0.5670 ± 0.0022 | 0.6267 ± 0.0008 | 0.5625 ± 0.0071 | 0.6253 ± 0.0006 | 0.6309 ± 0.0005 | 0.6338 ± 0.0010 | 0.6355 ± 0.0027 |
| 06.1 LLM top-5 data-free | 0.5298 ± 0.0037 | 0.6030 ± 0.0009 | 0.5324 ± 0.0011 | 0.6037 ± 0.0010 | 0.6017 ± 0.0007 | 0.6026 ± 0.0005 | 0.6063 ± 0.0006 |
| 06.2 LLM top-5 data-informed | 0.5578 ± 0.0008 | 0.5964 ± 0.0006 | 0.5557 ± 0.0036 | 0.5981 ± 0.0028 | 0.6038 ± 0.0003 | 0.6046 ± 0.0008 | 0.6029 ± 0.0009 |
| 10 CatBoost-SHAP top-10 | — | — | — | — | 0.6389 ± 0.0003 | 0.6415 ± 0.0008 | 0.6450 ± 0.0006 |
| 12 fusion tabpfn_shap__qwen2-5-7b_data_free | 0.6043 ± 0.0015 | 0.6294 ± 0.0025 | 0.5991 ± 0.0048 | 0.6281 ± 0.0008 | 0.6418 ± 0.0003 | 0.6432 ± 0.0001 | 0.6374 ± 0.0009 |

## Test AUC, phase2_frac 1.0, target abs (mean ± std over seeds)

| feature set | MLP | AutoInt | ResNet | FTTransformer | LightGBM | XGBoost | CatBoost |
|---|---|---|---|---|---|---|---|
| 01b all features | 0.6012 ± 0.0038 | 0.6631 ± 0.0013 | 0.6177 ± 0.0066 | 0.6509 ± 0.0069 | 0.6682 ± 0.0003 † | 0.6829 ± 0.0003 | 0.6768 ± 0.0015 † |
| 02 MLP-SHAP top-10 | 0.6252 ± 0.0042 | 0.6666 ± 0.0074 | 0.6469 ± 0.0042 | 0.6741 ± 0.0004 | 0.6691 ± 0.0002 † | 0.6828 ± 0.0006 | 0.6559 ± 0.0002 † |
| 02b MLP-SHAP top-5 | 0.6395 ± 0.0032 | 0.6420 ± 0.0114 | 0.6235 ± 0.0043 | 0.6414 ± 0.0024 | 0.6709 ± 0.0009 † | 0.6714 ± 0.0010 | 0.6569 ± 0.0001 † |
| 06 LLM top-10 | 0.5796 ± 0.0019 | 0.6611 ± 0.0017 | 0.5923 ± 0.0128 | 0.6577 ± 0.0038 | 0.6585 ± 0.0002 † | 0.6729 ± 0.0001 | 0.6745 ± 0.0014 † |
| 06.1 LLM top-5 data-free | 0.5559 ± 0.0021 | 0.6144 ± 0.0019 | 0.5466 ± 0.0016 | 0.6161 ± 0.0016 | 0.6255 ± 0.0017 † | 0.6170 ± 0.0002 | 0.6190 ± 0.0001 † |
| 06.2 LLM top-5 data-informed | 0.5629 ± 0.0013 | 0.6199 ± 0.0037 | 0.5609 ± 0.0021 | 0.6161 ± 0.0035 | 0.6427 ± 0.0019 † | 0.6415 ± 0.0013 | 0.6185 ± 0.0001 † |
| 10 CatBoost-SHAP top-10 | — | — | — | — | 0.6639 ± 0.0003 † | 0.6780 ± 0.0003 | 0.6768 ± 0.0002 † |
| 12 fusion tabpfn_shap__qwen2-5-7b_data_free | 0.6291 ± 0.0039 | 0.6549 ± 0.0022 | 0.6272 ± 0.0030 | 0.6517 ± 0.0022 | 0.6667 ± 0.0001 † | 0.6787 ± 0.0024 | 0.6633 ± 0.0001 † |

† LightGBM / CatBoost at phase2_frac 1.0 are **lower bounds**: training stops at the 2000-tree cap (`common/gbdt.MAX_ROUNDS`) before early stopping. With a 10,000 cap (all features, seed 42): LightGBM 0.6682 → 0.6763, CatBoost 0.6776 → 0.6817 (`shap/10_catboost_check/cap_check.py`). Their arm-to-arm differences at 1.0 mix feature effects with how far each fit got; compare GBDTs at 1.0 with XGBoost (not capped) or at 0.1 (T6: reported, not rerun).

- AUC row '11 XGBoost-SHAP top-10' skipped: no 11_*/results.csv yet
- AUC row '13 TabPFN-SHAP top-10' skipped: no 13_*/results.csv yet
