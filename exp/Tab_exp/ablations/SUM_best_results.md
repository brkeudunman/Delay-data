# Best results — summary

Tabular flight-delay classification on **2020** (train `FL_DAY` 1–9, val 10–12, test 13–31;
2,547,088 test rows; target `|ARR_DELAY| > 15 min`, 42.4% positive). Mean ± std over seeds
42/43/44 from the shared runner; SHAP ranking and HUIM patterns mined on the 2020 training
days unless noted. Full tables: [`aggregate/ABLATIONS.md`](aggregate/ABLATIONS.md);
research questions T1–T6 and their answers: [`../../../PROJECT_TARGETS.md`](../../../PROJECT_TARGETS.md).
Updated 2026-12-13.

## Headline

- **Best model: XGBoost, 0.683 AUC** with the final fit on all of train. All features
  (0.6829), SHAP top-10 (0.6828) and SHAP + HUIM (0.6830) lie within 0.0003: the feature
  set barely matters for it.
- **GBDTs beat every deep model on every feature set.** Best deep model: FT-Transformer on
  the SHAP top-10, 0.6741 (all of train).
- **Data volume beats feature engineering:** going from 10% to 100% of train in the final fit
  adds 2–5 AUC points (XGBoost 0.6443 → 0.6829); no feature set comes close for the strong models.
- **HUIM patterns add nothing measurable (T1):** 03 (SHAP + HUIM) ≈ 02 (SHAP only) within seed
  noise; added to all features (08, target `late`) they move the GBDTs by −0.001 to +0.0003.
  HUIM alone (04) is the weakest arm (≈0.59).
- **SHAP selection beats chance; its edge over the LLM is encoding (T2, T4):** SHAP top-k beats
  almost every random subset of the same size, but the SHAP − LLM gap disappears once the LLM
  set gets the airport coordinates (it already has the same airports as categorical indices).
- **LightGBM / CatBoost at 1.0 are lower bounds (T6, marked †):** the 2000-tree cap stops them
  before early stopping.

## Final fit on all of train (`phase2_frac` 1.0) — recommended primary setting

Best feature set per model (arms 01b, 02, 02b, 03, 04, 06, 06.1, 06.2; cells with 3 seeds):

| Model | Best feature set | AUC | F1-macro | Acc. | All features (01b) | Δ vs all |
|---|---|---:|---:|---:|---:|---:|
| XGBoost | 03 SHAP + HUIM | **0.6830** ± 0.0006 | 0.6234 | 0.6408 | 0.6829 | +0.0001 |
| CatBoost † | 03 SHAP + HUIM | **0.6777** ± 0.0003 | 0.6170 | 0.6372 | 0.6768 | +0.0009 |
| LightGBM † | 02b SHAP top-5 | **0.6709** ± 0.0009 | 0.6120 | 0.6331 | 0.6682 | +0.0027 |
| FT-Transformer | 02 SHAP top-10 | **0.6741** ± 0.0004 | 0.6157 | 0.6338 | 0.6509 | +0.0232 |
| AutoInt | 03 SHAP + HUIM | **0.6702** ± 0.0022 | 0.6091 | 0.6327 | 0.6631 | +0.0070 |
| ResNet | 02 SHAP top-10 | **0.6469** ± 0.0042 | 0.5892 | 0.6179 | 0.6177 | +0.0292 |
| MLP | 02b SHAP top-5 | **0.6395** ± 0.0032 | 0.5823 | 0.6135 | 0.6012 | +0.0383 |

Where 03 (SHAP + HUIM) is the nominal best, the patterns add +0.0002 (XGBoost) and +0.0036
(AutoInt) over 02, the same features without patterns: within seed noise. CatBoost's 03 − 02 of
+0.0219 is the tree cap, not the patterns (02 was tuned to lr 0.03 and cut at 2000 trees, T3).
The large deep-model gains over all features come from the selection, and mostly from its
encoding: the SHAP sets hold the continuous airport coordinates (T4).

† lower bound: training stopped at the 2000-tree cap (`common/gbdt.MAX_ROUNDS`). With a 10,000
cap (all features, seed 42) LightGBM goes 0.6682 → 0.6763 and CatBoost 0.6776 → 0.6817. Their
arm-to-arm differences at 1.0 are confounded; compare GBDTs at 1.0 with XGBoost or at 0.1.

## Final fit on 10% of train (`phase2_frac` 0.1, the arms' default)

| Model | Best feature set | AUC | F1-macro | Acc. | All features (01b) | Δ vs all |
|---|---|---:|---:|---:|---:|---:|
| XGBoost | 01b all features | **0.6443** ± 0.0004 | 0.5865 | 0.6157 | 0.6443 | +0.0000 |
| CatBoost | 01b all features | **0.6459** ± 0.0005 | 0.5898 | 0.6172 | 0.6459 | +0.0000 |
| LightGBM | 01b all features | **0.6417** ± 0.0005 | 0.5850 | 0.6143 | 0.6417 | +0.0000 |
| FT-Transformer | 01b all features | **0.6286** ± 0.0007 | 0.5777 | 0.6067 | 0.6286 | +0.0000 |
| AutoInt | 01b all features | **0.6289** ± 0.0027 | 0.5699 | 0.6079 | 0.6289 | +0.0000 |
| ResNet | 02b SHAP top-5 | **0.6013** ± 0.0010 | 0.5477 | 0.5939 | 0.5931 | +0.0081 |
| MLP | 02b SHAP top-5 | **0.6172** ± 0.0036 | 0.5637 | 0.6022 | 0.5906 | +0.0266 |

With 10% of train, all features is best for every GBDT and attention model; only MLP and
ResNet do better with a selected set.

## What the follow-up checks found (T1–T6)

| ID | question | answer | where |
|---|---|---|---|
| T1 | Do HUIM patterns add information beyond the raw features? | **No.** 08 − 01b (`late`): GBDTs −0.001 to +0.0003, FT-Transformer ≈ 0; only MLP / ResNet gain (+0.005 at 1.0) and stay below the GBDTs. | `huim/08_all_plus_huim` |
| T2 | Is SHAP / LLM selection better than chance? | **SHAP yes, LLM barely.** SHAP top-k beats every random subset in almost all deep-model cells (+0.01 to +0.08 over the random median) and 8–10 of 10 for GBDTs; the LLM sets sit near the random median for MLP / ResNet. | `baseline/07_random_subset` |
| T3 | Why does CatBoost prefer the LLM set at 1.0? | **Training budget, not features.** Refit with equal params the sets tie (SHAP top-10 0.6774, LLM top-10 0.6759). | `shap/10_catboost_check` |
| T4 | Is the SHAP vs LLM gap information or encoding? | **Encoding.** Adding the 4 coordinates to the LLM top-10 reproduces the gap (MLP +0.0373 / +0.0593, ResNet +0.0337 / +0.0624 at 0.1 / 1.0). | `followups/09_encoding_swap` |
| T5 | FT-Transformer collapse in arm 03 | 4 runs predicted a constant; excluded from all means, not rerun. | `aggregate/degenerate_runs.csv` |
| T6 | GBDT tree cap at 1.0 | Reported, not rerun (decided 2026-12-13): see † above. | `shap/10_catboost_check/cap_check.py` |

SHAP rankings are model-specific: CatBoost's own TreeSHAP top-10 gives CatBoost 0.6450 at 0.1,
+0.008 over the MLP-SHAP ranking and level with all features (follow-up 10).

## Patterns mined on 2024 (cross-year check)

Arms 02–04 repeated with the SHAP ranking and HUIM patterns mined on 2024 (models still trained
and tested on 2020). The 2024 SHAP ranking gives the single highest cell, XGBoost on its top-10,
0.6840 ± 0.0002 at 1.0, within noise of the 2020 rows above. The patterns transfer poorly: HUIM
only reaches ≈0.57 (vs ≈0.59 with 2020 patterns), and with SHAP + HUIM no deep model beats all
features.

## Representation ablation (separate setting, not comparable in absolute terms)

50k flights from 2016–2024, split 14,690 / 4,985 / 30,325, 3 seeds
([`representation/`](representation/README.md)):

| Representation + head | Test AUC |
|---|---:|
| **skrub + TabFM (pretrained, in-context)** | **0.6336 ± 0.0001** |
| raw columns + CatBoost | 0.6009 ± 0.0019 |
| skrub + LightGBM | 0.5994 ± 0.0008 |
| skrub + MLP | 0.5982 ± 0.0017 |
| skrub + HUIM patterns + MLP | 0.5919 ± 0.0014 |

TabFM beats every trained head by ≈3 points on this sample; it has not yet been run on the
2020 ablation split.

## Caveats

- Seed std is 0.001–0.010 (up to ≈0.013 for some all-of-train cells); differences smaller than
  that are not meaningful, even when per-seed DeLong p-values are tiny (SE ≈ 0.0002).
- Hyper-parameters are searched on 10% of train for every arm; only the final fit uses more data.
  The search mostly picks lr 0.03 for the GBDTs, which is why LightGBM / CatBoost hit the tree
  cap at 1.0 (†).
- FT-Transformer × 03 × all of train has 2 seeds (42, 44): seed 43 collapsed to a constant
  prediction and is excluded (T5), so the cell is left out of the tables above.
- Target `abs` also counts early arrivals as delays (≈80% of its positives, see
  [`aggregate/target_breakdown.md`](aggregate/target_breakdown.md)); `late` results are in the
  "Target comparison" section of `ABLATIONS.md`.
- Results produced before the shared runner (`results_legacy.csv`) are not comparable.
