# Tabular ablations

Which features — and which models — predict US domestic flight delay
(`|ARR_DELAY| > 15 min`, binary) from the 2020 tabular data? The ablations vary the
**feature set** (all features, SHAP-selected top-10 / top-5, SHAP + HUIM patterns, HUIM
only, all features + HUIM, LLM-selected, random subsets) and evaluate each with four mambular
deep models (MLP, AutoInt, ResNet, FT-Transformer) and three GBDTs (LightGBM, XGBoost,
CatBoost) under one protocol:

- temporal split by day of month — train days 1–9, validation 10–12, test 13–31 (all
  2,547,088 test rows, identical for every arm);
- hyper-parameter search on 10% of train (10 candidates × 3 folds, ROC-AUC), then a
  final fit on 10% of train (`phase2_frac` 0.1) and, separately, on all of it (1.0);
- seeds 42 / 43 / 44, reported as mean ± std; AUC from predicted probabilities.

The shared, seeded runner and the library issues it handles are described in
[`common/README.md`](common/README.md). One-page summary of the results:
[`SUM_best_results.md`](SUM_best_results.md).

## Arms

Arms are grouped by method: `ablations/<group>/<arm>/` (list in `common/layout.py`). The
numbers are kept from the order the arms were run, so reports still call them "02", "10".

| group | what it holds |
|---|---|
| `baseline/` | all features (01, 01b) and random subsets (07) |
| `shap/` | SHAP rankings: MLP (02, 02b), CatBoost (10), XGBoost (11), TabPFN (13) |
| `huim/` | HUIM pattern arms (03, 04, 08) |
| `llm/` | LLM-Select rankings (05) and their arms (06, 06.1, 06.2) |
| `fusion/` | SHAP × LLM rank fusion grid (12) |
| `followups/` | checks that explain other arms' results (09) |

| folder | feature set | README |
|---|---|---|
| `baseline/01b_baseline_matched_training` | all raw features — **reference** | [→](baseline/01b_baseline_matched_training/README.md) |
| `baseline/01_baseline_all_features` | same features, original (non-comparable) training settings | [→](baseline/01_baseline_all_features/README.md) |
| `shap/02_shap_only` | top-10 SHAP features | [→](shap/02_shap_only/README.md) |
| `shap/02b_shap_top5` | top-5 SHAP features (same size as the LLM top-5 arms) | [→](shap/02b_shap_top5/README.md) |
| `huim/03_shap_plus_huim` | top-10 SHAP features + 40 HUIM pattern columns (proposed method) | [→](huim/03_shap_plus_huim/README.md) |
| `huim/04_huim_only` | HUIM pattern columns only | [→](huim/04_huim_only/README.md) |
| `llm/05_baseline_100_data` | LLM feature ranking (no training) feeding the 06 arms | [→](llm/05_baseline_100_data/README.md) |
| `llm/06_llm_top10` | top-10 LLM-selected features | [→](llm/06_llm_top10/README.md) |
| `llm/06_1_llm_top5_datafree` | top-5 LLM features, prompt without data | [→](llm/06_1_llm_top5_datafree/README.md) |
| `llm/06_2_llm_top5_datainformed` | top-5 LLM features, prompt with 100 sample rows | [→](llm/06_2_llm_top5_datainformed/README.md) |
| `baseline/07_random_subset` | k = 10 / 5 features drawn at random from the 18 (chance baseline, T2); seed 42, one search per subset | [→](baseline/07_random_subset/RESULTS.md) |
| `huim/08_all_plus_huim` | all features + 40 HUIM pattern columns, run on `late` (T1) | [→](huim/08_all_plus_huim/RESULTS.md) |
| `shap/10_catboost_check` | top-10 by CatBoost's own TreeSHAP; also the tree-cap checks (T3, T6) | [→](shap/10_catboost_check/README.md) |
| `shap/11_xgb_shap_top10` | top-10 by XGBoost's own TreeSHAP | [→](shap/11_xgb_shap_top10/README.md) |
| `fusion/12_shap_llm_fusion` | SHAP model × LLM grid, rank-fused top-10s, validation-day screen | [→](fusion/12_shap_llm_fusion/README.md) |
| `shap/13_tabpfn_shap` | top-10 by TabPFN SHAP; TabPFN as classifier (own Colab notebook) | [→](shap/13_tabpfn_shap/README.md) |
| `followups/` | not ablations: 09 encoding swap (T4) | [→](followups/README.md) |
| `representation/` | representation × head on a 50k all-years sample (bake-off, TabFM head) | [→](representation/README.md) |
| `aggregate/` | generated tables over all arms, paired tests | [→](aggregate/README.md) |
| `queue/` | job queue that runs all arms / seeds / fractions unattended | [→](queue/README.md) |

T1–T6 are the research questions in [`../../../PROJECT_TARGETS.md`](../../../PROJECT_TARGETS.md).

All models are trained and tested on 2020. 02 / 03 / 04 read their SHAP ranking and
HUIM patterns from `features.extraction_dir` under `../shap_huim_extractions/`:
**`02_2020_train`** (default, primary — mined on 2020 training days only, so no
validation or test day influences the selection) or `01_2024_baseline` (mined on 2024,
the method's original source; kept as a cross-year transfer check).

Each arm folder holds `config.yaml` (its feature set), `run.py`, `results.csv`,
`best_params.json` (Phase-1 selection), a generated `RESULTS.md`, and — gitignored —
`predictions/` with the test probabilities.

## Main findings (seeds 42/43/44, final fit on 10% of train)

| feature set | best deep model | best GBDT |
|---|---|---|
| all features (01b) | 0.6289 (AutoInt) | **0.6459** (CatBoost) |
| SHAP top-10 (02) | 0.6263 (FT-Transformer) | 0.6418 (XGBoost) |
| SHAP top-5 (02b) | 0.6172 (MLP) | 0.6361 (CatBoost) |
| SHAP top-10 + HUIM (03) | 0.6235 (FT-Transformer) | 0.6418 (XGBoost) |
| HUIM only (04) | 0.5884 (MLP) | 0.5890 (CatBoost) |
| LLM top-10 (06) | 0.6267 (AutoInt) | 0.6355 (CatBoost) |

(02–04: SHAP ranking and HUIM patterns mined on the 2020 training days.)

**Final fit on all of train** (`phase2_frac` 1.0, seeds 42/43/44; search unchanged):

| feature set | best deep model | best GBDT |
|---|---|---|
| all features (01b) | 0.6631 (AutoInt) | 0.6829 (XGBoost) |
| SHAP top-10 (02) | 0.6741 (FT-Transformer) | 0.6828 (XGBoost) |
| SHAP top-5 (02b) | 0.6420 (AutoInt) | 0.6714 (XGBoost) |
| SHAP top-10 + HUIM (03) | 0.6702 (AutoInt) | **0.6830** (XGBoost) |
| HUIM only (04) | 0.5903 (MLP) | 0.5910 † (CatBoost) |
| LLM top-10 (06) | 0.6611 (AutoInt) | 0.6745 † (CatBoost) |

† LightGBM / CatBoost at 1.0 are lower bounds: they stop at the 2000-tree cap (T6). With a
10,000 cap (all features, seed 42) LightGBM goes 0.6682 → 0.6763, CatBoost 0.6776 → 0.6817.
Compare GBDTs at 1.0 with XGBoost or at 0.1. CatBoost's lead on the LLM set at 1.0 is this
cap: refit with equal params, SHAP and LLM top-10 tie (T3).

One cell is incomplete: FT-Transformer on 03 at 1.0 has 2 seeds (42, 44). Seed 43 collapsed
to a constant prediction and is excluded (T5, `aggregate/degenerate_runs.csv`).

1. GBDTs beat every deep model on every feature set.
2. The HUIM pattern columns add no measurable signal: 03 − 02 is within the seed spread
   for every model. Added to all features (08, target `late`, T1) they move the GBDTs by
   −0.001 to +0.0003; only MLP / ResNet gain (+0.005 at 1.0) and stay below the GBDTs.
3. SHAP selection is better than chance (07, T2): the SHAP top-k beats almost every random
   subset of the same size. With all of train it lifts the deep models above all features
   (FT-Transformer +0.0232, ResNet +0.0292, MLP +0.0240). Its edge over the LLM sets is the
   encoding, not the information: continuous airport coordinates instead of categorical
   airport indices (follow-up 09, T4).
4. Training data volume matters more than the feature set: fitting on all of train
   instead of 10% adds 2–5 AUC points to the strong models (e.g. XGBoost 0.6443 → 0.6829,
   AutoInt 0.6289 → 0.6631).
5. Seed-to-seed std (0.001–0.010) far exceeds the test-sampling error (DeLong SE
   ≈ 0.0002); judge differences against the seed std.

### Patterns from another year (2024)

The method was first run with the SHAP ranking and HUIM patterns mined on **2024** data
and applied to 2020 models. To check whether patterns found in one year still help in
another, arms 02–04 were also run with that 2024 extraction (models still trained and
tested on 2020; final fit on 10% of train; patterns ranked by numeric utility,
`01_2024_sorted`):

| feature set | best deep model | best GBDT |
|---|---|---|
| all features (01b), for comparison | 0.6289 | 0.6459 |
| SHAP top-10, 2024 ranking (02) | 0.6258 | 0.6453 |
| SHAP top-10 + HUIM, 2024 patterns (03) | 0.6208 | 0.6452 |
| HUIM only, 2024 patterns (04) | 0.5675 | 0.5677 |

The 2024 ranking still selects useful features, but the 2024 patterns transfer poorly:
on their own they reach 0.5677, against 0.5890 for patterns mined on 2020. (The original
`01_2024_baseline` files ranked patterns as text and picked lower-ranked ones; those rows are
in `ABLATIONS.md` as the "lower-ranked patterns" baseline.)

Full tables: [`aggregate/ABLATIONS.md`](aggregate/ABLATIONS.md).

## How to reproduce

Run from the repository root after downloading the dataset into
`Datasets/Aeolus/Flight_Tab/Tab/` and `uv sync`.

```bash
A=exp/Tab_exp/ablations
E24="--set features.extraction_dir=../../../shap_huim_extractions/01_2024_sorted/csvs"
# (01_2024_baseline instead of 01_2024_sorted gives the "lower-ranked patterns" rows)

# 0. optional self-checks of the runner's library patches (print OK / IDENTICAL)
uv run python $A/common/verify_fast_loader.py --accelerator gpu
(cd $A && uv run python -m common.pretab_patch && uv run python -m common.mambular_patch)

# 1. inputs (both committed): 2020-train SHAP/HUIM extraction, LLM rankings
uv run python exp/Tab_exp/shap_huim_extractions/02_2020_train/run.py      # ~30 min
uv run python exp/Tab_exp/shap_huim_extractions/03_2020_train_late/run.py # late target (08)
uv run python $A/05_baseline_100_data/run.py                              # needs Ollama qwen2.5:7b

# 2. seed 42: search + final fit for every arm (deep models; add
#    --models LightGBM,XGBoost,CatBoost for the GBDTs)
uv run python $A/01b_baseline_matched_training/run.py --seed 42
for arm in shap/02_shap_only huim/03_shap_plus_huim huim/04_huim_only; do
  uv run python $A/$arm/run.py --seed 42          # 2020-train extraction (default)
  uv run python $A/$arm/run.py --seed 42 $E24     # cross-year check (2024 extraction)
done
for arm in shap/02b_shap_top5 llm/06_llm_top10 llm/06_1_llm_top5_datafree llm/06_2_llm_top5_datainformed; do
  uv run python $A/$arm/run.py --seed 42
done
uv run python $A/08_all_plus_huim/run.py --seed 42 --target late \
  --set features.extraction_dir=../../../shap_huim_extractions/03_2020_train_late/csvs

# 3. seeds 43, 44 and the all-of-train final fit reuse the stored search:
#    same commands with  --seed 43 --reuse-params
#    and with           --reuse-params --set training.phase2_frac=1.0

# 4. random subsets (seed 42 only, one search per subset): top_n 10 and 5,
#    subset_seed 0..9 for the GBDTs, 0..4 for the deep models; same for phase2_frac=1.0
uv run python $A/07_random_subset/run.py --seed 42 --set features.top_n=10 --set features.subset_seed=0

# 5. follow-ups 09 / 10: see followups/README.md

# 6. tables
uv run python $A/aggregate/find_degenerate.py   # collapsed runs -> aggregate/degenerate_runs.csv
uv run python $A/aggregate.py          # aggregate/*, <arm>/RESULTS.md
uv run python $A/paired_test.py        # aggregate/paired_tests.*
uv run python $A/common/check_configs.py
```

Notes:
- Every run is deterministic; a finished `(model, seed, target, phase2_frac, extraction)`
  is skipped, so commands can be re-issued.
- Runs can go in parallel (locked writes, `.running__*` claims). On a 32 GB machine keep
  at most three or four concurrent runs; after a restart delete leftover `.running__*`.
- Runtime on one RTX 5060 Ti: search + final fit of the four deep models for one arm
  3–6 h; an extra seed 20–25 min; the three GBDTs 5–15 min per arm; an all-of-train final
  fit of the deep models 10–60 min per arm.
- `--target late|3class` selects other targets; results are kept per target.
- The whole schedule (arms × seeds × fractions × targets) can also run unattended through
  the job queue: [`queue/README.md`](queue/README.md).
- Any runner arm can also run on a Colab GPU from its generated notebook, with results
  merged back from Google Drive: [`colab/README.md`](colab/README.md).
