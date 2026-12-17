# 13 — TabPFN + SHAP

**Question.** Arm 02 uses the top-10 of an **MLP**'s SHAP ranking, followups/10 the top-10
of **CatBoost**'s TreeSHAP. Both rankings come from a model trained on this data, and
followups/10 showed that a SHAP ranking is specific to the model it explains. What does a
**foundation model** pick? TabPFN is pre-trained on synthetic tables and fits 2020 only in
context. Part A ranks the features by TabPFN-SHAP and trains the usual models on that top-10.
Part B (optional) uses TabPFN as the classifier on the SHAP top-10 sets.

## Part A — TabPFN as the model SHAP explains (`rank.py` → runner arm)

`rank.py` uses the leakage-safe day protocol of `02_2020_train` and followups/10:

| step | setting |
|---|---|
| encoding | runner's train-fit encoding of 01b (all 18 features: 5 label-encoded categoricals, 13 scaled continuous; `common.features.build_features`) |
| context (TabPFN "training" rows) | stratified sample of ≤ `--context` 10,000 rows of FL_DAY 1–7, seed `run.phase1_seed` (42) |
| explained rows | `--n-explain` 1,000 rows of FL_DAY 8–9 (never in the context) |
| explained output | P(delay) (`predict_proba[:, 1]`), not hard labels |
| explainer | `shap.PermutationExplainer` with `maskers.Independent` over `--bg` 50 background rows sampled from the context; `--n-perm` 1 antithetic permutation per row (max_evals = 2·18+1 = 37) |
| TabPFN | `TabPFNClassifier.create_default_for_version(--model-version v3)`, 4 estimators (`--n-estimators`; package default 8), categorical indices passed, `fit_mode=fit_with_cache` (context keys/values cached once: ~3× faster per predict call than `fit_preprocessors`, <3 GB GPU memory for 5,000-row calls) |

Why this explainer: TabPFN has no tree or gradient structure to exploit, so the explainer
must be model-agnostic. `KernelExplainer` needs ~2,000 coalitions × background rows per
explained row, about 50× the calls of one antithetic permutation, which is too slow for TabPFN.
Permutation SHAP with one forward+backward permutation is exact in efficiency
(base + ΣSHAP = P(delay)). It is noisy for a single row but stable once averaged over 1,000
rows. The background is a random sample, not k-means centres: centres would average label
codes into categories that do not exist. `rank.py` logs TabPFN's AUC on the explained rows
as a sanity check, and the efficiency error.

Outputs (next to `--out`, default this folder): `tabpfn_shap_ranking.csv` (`Feature,Mean|SHAP|`,
the same format as followups/10's `catboost_shap_ranking.csv`), `tabpfn_shap_meta.json` (settings,
AUC, timings, library versions, GPU), `tabpfn_shap_values.npz` (per-row SHAP values,
explained rows, base values).

The arm itself (`config.yaml`): `features.mode: llm_only` (= "top_n rows of a ranked
Feature CSV"), `top_n: 10`, `importance_file: tabpfn_shap_ranking.csv`. The
extraction name is `tabpfn_shap_ranking`. There are no training overrides: the runner, models and
seeds are the same as 02 / 10.

## Part B — TabPFN as the classifier (`tabpfn_classify.py`)

For each ranked CSV (default: MLP-SHAP from `02_2020_train` and the TabPFN-SHAP ranking) and
seed: top-`--top-n` features encoded as in the runner, TabPFN fit on a stratified ≤10,000-row
context from the **train split** (FL_DAY ≤ 9), the **full** test split (2,547,088 rows, never
subsampled) predicted in batches of `--batch-size`. Metrics come from `common.metrics.evaluate`
(AUC from probabilities, accuracy, macro-F1, AP). Its `test_hash` is checked against
`ablations/test_hashes.json` (read only: the script never writes the registry). Writes
`results_tabpfn.csv` (one row per feature set × seed: model, feature_set, n_features, context,
auc, accuracy, macro_f1, test_hash, minutes, …) and `predictions/TabPFN__s<seed>__<target>__ctx<N>__<set>.npy`
((n_test, 2) float32, test-row order, so `paired_test.py`-style comparisons are possible).

> **Not a like-for-like row.** TabPFN sees ≤10k training rows, with no hyperparameter search and
> no early stopping. The runner's models train on 10 % (`phase2_frac` 0.1, ~126k rows) or
> 100 % of train after a Phase-1 search. Compare Part B rows with each other (feature set A vs
> B under TabPFN), not with `results.csv` rows.

## Run time

Measured locally on an RTX 5060 Ti with TabPFN **v2** (v3 weights need a key) and scaled to Colab.
These figures are estimates: v3 is a larger model than v2, and a T4 is ~2–3× slower than this GPU.

Measured (`--model-version v2`, context 10,000, `fit_with_cache`, 18 features for Part A,
10 for Part B; scratch benchmark, data loading ~0.5 min not included):

| what | setting | measured | Colab estimate |
|---|---|---|---|
| Part A, per explained row | bg 100, 8 estimators | 7.5 s | — |
| | bg 50, 8 estimators | 3.4 s | — |
| | bg 100, 4 estimators | 3.2 s | — |
| | **bg 50, 4 estimators (default)** | **1.6 s → 1,000 rows ≈ 27 min** | L4 ~0.5 h, T4 ~1–1.5 h |
| Part B, full test (2.55M rows) | 8 estimators | 1,240 rows/s → 34 min | L4 ~35 min, T4 ~1–1.5 h |
| | **4 estimators (default)** | **2,790 rows/s → 15 min** | L4 ~15 min, T4 ~30–45 min |
| TabPFN fit (cache build) | 10k context | 13 s | — |

Peak GPU memory was under 4 GB in every setting. Time scales linearly with `--n-explain`,
`--bg`, `--n-estimators` and `--n-perm`. The defaults use 4 estimators instead of the
package's 8, which halves the time. The ranking only averages |SHAP| over rows, and for
Part B what matters is that every feature set uses the same setting. `rank.py` prints an ETA every 50 rows,
`tabpfn_classify.py` every batch. Rejected: `KernelExplainer` (~2,000 coalitions per row, about 50×
the cost) and `fit_preprocessors` (~250 rows/s instead of ~800, because the context is re-encoded on every call).

## Run

**Licence / key.** tabpfn 8.1.0 (pinned in `uv.lock`) defaults to TabPFN **v3**. The v2.5, v2.6
and v3 weights are licence-gated: log in at <https://ux.priorlabs.ai>, accept the licence, and
put your API key in the environment variable **`TABPFN_TOKEN`**. tabpfn reads it in
`browser_auth.get_cached_token` and caches it in `~/.cache/tabpfn/auth_token`. Both scripts check
for it before loading data and stop with these instructions if it is missing. They set
`TABPFN_NO_BROWSER=1`, so tabpfn never waits for a browser login or a key prompt.
`--model-version v2` needs no key (older model, weights on Hugging Face). Once the weights are
in the cache (`TABPFN_MODEL_CACHE_DIR`, default `%APPDATA%/tabpfn` on Windows), no key is needed.

**Locally**

```bash
A=exp/Tab_exp/ablations/shap/13_tabpfn_shap
export TABPFN_TOKEN=...                                        # not needed with --model-version v2
uv run python $A/rank.py                                       # -> $A/tabpfn_shap_ranking.csv (+ meta, npz)
uv run python $A/run.py --seed 42                              # runner arm (MLP, AutoInt, ResNet, FT)
uv run python $A/run.py --seed 43 --reuse-params               # more seeds; GBDTs: --models LightGBM,XGBoost,CatBoost
uv run python $A/tabpfn_classify.py --seed 42 43 44            # Part B: MLP-SHAP and TabPFN-SHAP top-10
```

On GPUs with compute capability ≥ 8 but no FlashAttention kernel (RTX 50xx with torch 2.7),
tabpfn's grouped-query attention falls back to PyTorch's MATH kernel and runs out of memory
(24 GB for 3,700 test rows). `tabpfn_utils.avoid_math_attention` detects this case and switches
tabpfn to its non-GQA path, the one it already uses on a T4 (same results). On a T4, L4 or A100
nothing changes.

**On Colab:** `colab_tabpfn_shap.ipynb` (generated by `make_notebook.py`; regenerate after
editing it). It reuses the clone/install/flush cells of `colab/make_notebooks.py` and the
`colab/colab_session.py` helpers, so the environment is the repo's `uv.lock` (Python 3.12).
Before the first run, add the Colab secret `TABPFN_TOKEN` (and `GH_TOKEN` if the repo is private).
The notebook (1) runs `rank.py` and writes the ranking to
`MyDrive/aeolus/runs/shap__13_tabpfn_shap/tabpfn_shap_ranking.csv` and into the cloned arm folder,
(2) runs the shared runner for this arm (results in the same Drive folder, merged by
`colab_merge.py`), (3) optionally runs Part B into `MyDrive/aeolus/runs/shap__13_tabpfn_shap/tabpfn_classifier/`.

**After a Colab run, by hand:**
1. Copy `tabpfn_shap_ranking.csv`, `tabpfn_shap_meta.json` and `tabpfn_shap_values.npz` from
   `G:/My Drive/aeolus/runs/shap__13_tabpfn_shap/` into this folder and **commit them**.
   `colab_merge.py` merges `results.csv`, `best_params.json` and `predictions/`, but not ranking
   files. Without the CSV, local runs of this arm fail and the runner rows cannot be reproduced.
2. `colab_merge.py "G:/My Drive/aeolus/runs" --arm shap/13_tabpfn_shap --apply` for the runner results.
3. Part B: copy `tabpfn_classifier/results_tabpfn.csv` into this folder, and
   `tabpfn_classifier/predictions/*.npy` into `predictions/` (gitignored), skipping files that already exist.

## Results

Run locally on 2026-12-17 (RTX 5060 Ti, **TabPFN v2**, no key needed; v3 not run). Test hash
7cab2c005e188b58 everywhere. Full tables: `RESULTS.md`, `../../aggregate/ABLATIONS.md`.

**TabPFN-SHAP top-10:** CRS_ELAPSED_TIME, O_LONGITUDE, D_LONGITUDE, O_LATITUDE, O_TEMP,
OP_CARRIER, O_WSPD, OP_CARRIER_FL_NUM, ORIGIN_INDEX, CRS_DEP_TIME_MIN (coordinates and indices mixed).

**Part A (runner, mean over seeds 42/43/44), seed-paired 13 − 02 (MLP-SHAP top-10):**

| model | 0.1 | 13 − 02 @0.1 | 1.0 | 13 − 02 @1.0 |
|---|---|---|---|---|
| MLP | 0.5871 | −0.018 | 0.5973 | −0.028 |
| ResNet | 0.5800 | −0.016 | 0.5931 | −0.054 |
| AutoInt | 0.6262 | +0.001 | 0.6603 | −0.006 |
| FT-Transformer | 0.6226 | −0.004 | 0.6581 | −0.016 |
| LightGBM | 0.6418 | +0.002 | 0.6681 † | −0.001 |
| XGBoost | 0.6443 | +0.002 | 0.6818 | −0.001 |
| CatBoost | 0.6431 | +0.006 | 0.6741 † | +0.018 (lower bound, T6) |

Signs are the same on all three seeds except AutoInt at 1.0. The ranking helps the GBDTs at 0.1
(CatBoost 0.6431, the closest top-10 to all features 0.6459) and hurts MLP / ResNet, the opposite
of the XGBoost-SHAP ranking (arm 11).

**Part B (TabPFN v2 as the classifier, 10k context rows, 4 estimators, full test, ~15 min/run):**
MLP-SHAP top-10 0.6077 ± 0.0013, TabPFN-SHAP top-10 0.6097 ± 0.0013. Far below the GBDTs on the
same features (≈0.644 at 0.1): with 10k context rows TabPFN is not competitive on this data.
