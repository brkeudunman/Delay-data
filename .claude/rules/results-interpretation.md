# Notes for interpreting results

Source of truth: `exp/Tab_exp/ablations/aggregate/ABLATIONS.md` (mean ± std over seeds
42/43/44, from `aggregate.py`) and `aggregate/paired_tests.md` (paired DeLong). Numbers
below are 2020, target `abs`, `phase2_frac` 0.1, as of the shared-runner reruns.

- **Legacy numbers are not comparable.** `results_legacy.csv` files (and older handoff
  pages) used hard-label "AUC" (≈ balanced accuracy), per-split label encoding, a hyper-
  parameter search that never changed the model, and one seed. Their "SHAP+HUIM adds 1–2%
  AUC" does not survive the fixed pipeline.
- **GBDTs are the strongest models**: CatBoost on all features 0.6459 ± 0.0005, XGBoost
  0.6443, LightGBM 0.6417; best mambular models (AutoInt, FT-Transformer) ≈ 0.629.
- **HUIM pattern columns add nothing measurable.** 03 − 02 (same SHAP features ± HUIM) is
  between −0.0015 and +0.003 for every model and both extractions, within seed noise
  (except AutoInt with 2024 patterns: −0.012). HUIM-only (04) is the worst arm.
- **HUIM on top of all features (08, target `late`)**: 08 − 01b is −0.001 to +0.0003 for the
  GBDTs and ≈0 for FT-Transformer at 1.0; only MLP/ResNet gain (+0.005 at 1.0, seed-consistent)
  and still trail the GBDTs. The `late` 03 − 02 gain (+0.002–0.006, GBDTs) is feature recovery
  — the late patterns re-add OP_CARRIER, longitudes, O_WSPD dropped by the SHAP top-10.
- **2024-mined patterns** (`01_2024_baseline`) never beat all features (03 − 01b < 0 for all
  mambular models). **2020-train patterns** help only weak models: MLP +0.017 (mostly from
  the SHAP selection, 02 − 01b = +0.014); with GBDTs the 2020 SHAP top-10 is ~0.002–0.009
  *below* all features.
- **LLM top-10 vs SHAP top-10** (2020-train SHAP, seed-paired): ties on AutoInt/FT at 0.1
  (0.627 vs 0.625, 0.625 vs 0.626); trails with LightGBM/XGBoost (0.631/0.634 vs 0.640/0.642)
  and MLP/ResNet (−0.03 to −0.04); CatBoost ≈ tie (0.636 vs 0.637). At `phase2_frac` 1.0
  SHAP leads everywhere (FT +0.016, MLP/ResNet +0.05); CatBoost's apparent LLM win (0.6745
  vs 0.6559) is a tuning artifact — with equal params the two tie (0.6759 vs 0.6774, T3). **LLM top-5** (either prompt) trails SHAP top-5 for every
  model: 1–3 points on attention models and GBDTs, 5–9 on MLP/ResNet. **The gap is an encoding
  effect (follow-up 09, T4):** SHAP picks continuous coordinates, the LLM categorical airport indices
  (same information — one coordinate pair per airport). Adding the 4 coordinates to the LLM
  top-10 reproduces the SHAP − LLM gap for every model (MLP/ResNet +0.03–0.06, LightGBM/
  XGBoost +0.01; FT at 1.0 half), and swapping O_LAT/O_LON → ORIGIN_INDEX in SHAP top-5
  costs MLP/ResNet 0.02–0.05 and GBDTs ~0.006 but helps AutoInt/FT at 1.0 (+0.01). So
  SHAP's advantage over LLM-Select is mostly picking an MLP-friendly encoding, not better
  information. (CatBoost's −0.016 from adding coordinates at 1.0 is the same tuning artifact.)
- **SHAP rankings are model-specific (follow-up 10, T3):** CatBoost's own TreeSHAP top-10 (indices
  first) gives CatBoost 0.6450 at 0.1, +0.008 over the MLP ranking and level with all
  features; LightGBM / XGBoost do slightly better with the MLP ranking.
- **XGBoost's SHAP ranking (arm 11, T7):** its TreeSHAP top-10 beats the MLP-SHAP top-10 for
  MLP / ResNet (0.1: +0.018 / +0.011; 1.0: +0.029 / +0.016, every seed; ~+0.05 over all features
  at 1.0) but loses for AutoInt / FT (1.0: −0.017 / −0.028). GBDTs: +0.002 at 0.1, XGBoost −0.001
  at 1.0. A model's own SHAP ranking is not generally best for that model (CatBoost yes, XGBoost no).
- **TabPFN's SHAP ranking (arm 13, T8, TabPFN v2):** a mixed indices + coordinates top-10. vs the
  MLP-SHAP top-10 it helps GBDTs at 0.1 (+0.002 to +0.006; CatBoost 0.6431, closest top-10 to all
  features) and hurts MLP / ResNet (−0.02 at 0.1, −0.03 / −0.05 at 1.0) and FT (−0.016 at 1.0).
  TabPFN v2 itself as the classifier (10k context) scores only 0.608–0.610 on the full test split.
- **SHAP × LLM rank fusion (arm 12, T9):** on the validation screen no fused cell beats its own SHAP
  ranking except the MLP-SHAP row (+0.0015). The trained best cell (TabPFN-SHAP × qwen data-free)
  lies between its parents: above LLM-only (06) for MLP / ResNet / GBDTs, below its SHAP row for
  GBDTs and for AutoInt / FT at 1.0; XGBoost 1.0 0.6787 vs 0.6829 all features. Rank fusion with an
  LLM adds nothing over picking the right SHAP ranking per model.
- **GBDT tree cap at 1.0 (T6, decided 2026-12-13: reported, not rerun):** `gbdt.MAX_ROUNDS`
  = 2000 cuts off LightGBM and CatBoost on the full split (lr 0.03, the usual Phase-1 pick,
  and even lr 0.1 CatBoost reached 1995): all features seed 42, LightGBM 0.6682 → 0.6763
  and CatBoost 0.6776 → 0.6817 with a 10,000 cap. Treat every LightGBM / CatBoost number
  at 1.0 as a **lower bound** (marked † in all generated reports; `results.csv` does not log
  trees used, so all are marked) and their arm differences at 1.0 as confounded. Compare
  GBDTs at 1.0 with XGBoost (early-stops ~1700) or at 0.1; deep models are unaffected.
- **Random-subset baseline (07, seed 42; 10 subsets GBDTs, 5 deep models):** SHAP top-k beats
  every random subset of the same size for almost all deep-model cells (+0.01 to +0.08 over
  the random median) and 8–10 of 10 for GBDTs, except CatBoost k10 at 1.0 (2 of 10; affected by the tree cap, T6). LLM sets
  are ≈ the random median for MLP / ResNet and above chance mainly on AutoInt / FT and GBDTs.
  One training seed per subset: report ranks and margins, not p-values.
- **Noise:** seed-to-seed std is 0.001–0.010 AUC; the DeLong SE on 2.5M test rows is ~0.0002.
  Training noise dominates, so per-seed DeLong p-values overstate significance — judge
  differences against the seed std (and sign consistency across seeds).
- Bake-off (50k sample, all years, `representation/bakeoff/RESULTS_GBDT.md`): skrub + TabFM
  0.6336 ≫ raw + CatBoost 0.6009 ≈ skrub + LightGBM 0.5994 ≈ skrub + MLP 0.5982 > skrub + HUIM 0.5919.
- **Collapsed fits are excluded**: 4 FT-Transformer runs in arm 03 (late s42 @0.1/@1.0,
  s44 @1.0; abs s43 @1.0) predicted a constant (failed optimisation). They are listed in
  `aggregate/degenerate_runs.csv` and left out of means / deltas / paired tests (not re-run).
- Checkpoints are temporary (deleted after each run); predictions live in
  `<arm>/predictions/` (gitignored).
