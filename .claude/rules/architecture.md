# Architecture

## `Datasets/` — data construction (raw BTS CSV → model-ready representations)
- `Flight_tab.py` — tabular representation (categorical: carrier, airport indices, calendar; continuous: weather, coordinates, scheduled times).
- `Flight_chain.py` — flight chains linking consecutive flights by aircraft/crew, for temporal delay propagation.
- `Flight_networks.py` — DGL graphs: airports as nodes, flights as edges, for network modeling.
- `data_extract.py`, `data_pro.py` — ETL: cleaning, outlier removal, datetime→minutes, feature engineering.

## `exp/Tab_exp/` — tabular experiments (the actively developed area)
- `Deep_Model_Classifier.py` / `Deep_Model_Regressor.py` / `Deep_Model_LSS.py` — standalone benchmarks of all `mambular` models for classification / regression / distributional tasks.
- `ablations/` — feature-set ablations on 2020, all driven by `ablations/common/` (shared seeded runner, see its README). Arms live in `ablations/<group>/<arm>/`, grouped by method (groups listed in `common/layout.py`; discovery code uses it):
  - `baseline/`: `01b_baseline_matched_training` (reference: all features), `01_baseline_all_features` (same features, legacy training overrides), `07_random_subset`.
  - `shap/`: `02_shap_only`, `02b_shap_top5` (MLP SHAP), `10_catboost_check` (CatBoost TreeSHAP top-10 + tree-cap checks, T3/T6), `11_xgb_shap_top10` (XGBoost TreeSHAP), `13_tabpfn_shap` (TabPFN SHAP; own Colab notebook, needs `TABPFN_TOKEN` for v3).
  - `huim/`: `03_shap_plus_huim` (proposed), `04_huim_only`, `08_all_plus_huim`.
  - `llm/`: `05_baseline_100_data` (LLM-Select rankings), `06_llm_top10`, `06_1_llm_top5_datafree`, `06_2_llm_top5_datainformed`.
  - `fusion/`: `12_shap_llm_fusion` (SHAP model × LLM model grid of rank-fused top-10s, validation-day screen to pick a cell; Ollama Colab notebook for more LLMs).
  - `followups/` — **not ablations**: `09_encoding_swap` (SHAP vs LLM gap 06 vs 02/02b is encoding, T4). `aggregate.py` shows 09 and 10 as follow-up columns (AUC + Δ) next to arms 06, 02b and 02, not as fixes of those arms.
  - The Phase-1 signature keeps the pre-regroup `../../shap_huim_extractions` spelling (`runner._location_free`), so old `best_params.json` entries stay valid.
  - Each arm: `config.yaml` + thin `run.py` → `results.csv`, `best_params.json`, `predictions/`; pre-runner outputs kept as `*_legacy.*`.
  - `aggregate.py` → `aggregate/ABLATIONS.md` (mean ± std over seeds, Δ table); `paired_test.py` → paired DeLong tests.
  - `colab/` — run any runner arm on a Colab GPU: generated `notebooks/<group>__<arm>.ipynb` (clone the repo, call the same runner, write to Google Drive), `colab_merge.py` adds the Drive results to the repo (only new rows/files). For new runs only; existing results are not rerun on Colab. See `colab/README.md`.
  - `representation/` — representation ablation on a 50k all-years sample (own configs, not the runner): `bakeoff/` (embeddings x fixed MLP head, GBDT rows) and `skrub_head/` (skrub + TabFM head, Colab notebook). See `representation/README.md`.
- `shap_huim_extractions/` — SHAP+HUIM mining: `01_2024_baseline/` (+ `01_2024_sorted/`: same patterns, numerically ranked), `02_2020_train/` (2020 train days only); each writes `csvs/`, `txt/`.

## `util/` — analysis & figures
- `check/shap_check.py` — recompute SHAP global feature-importance ranking.
- `check/mi.py` — mutual-information ranking. ⚠️ contains **hardcoded stale `D:\project\...` paths**; fix paths before use.
- `figures/` — plotting scripts: `propagation.py` (delay-propagation Sankey), `month_delay.py`, `geo_delay.py`, `ts_delay.py` (temporal/geographic trends), `Table_delay.py`, `airport.py`, `radar.py`. Output PNGs live in `util/figures/<subdir>/`.
