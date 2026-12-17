# Project targets

What the tabular study must still deliver, as of 2026-12-17. Each target is a research
question with a **done when** line; tick it only when its results are committed and
written into `.claude/rules/results-interpretation.md`.

Numbers: 2020, target `abs`, unless noted. Arm folders live in
`exp/Tab_exp/ablations/<group>/` (baseline, shap, huim, llm, fusion, followups); follow-up 09 in
`followups/`, follow-up 10 in `shap/10_catboost_check/`. Source of truth for figures:
`exp/Tab_exp/ablations/aggregate/ABLATIONS.md`. Finished targets keep only their name in the Done list at the end.

| ID | target | status |
|---|---|---|
| T6 | GBDT results at 1.0 are cut off by the 2000-tree cap | decided: report only (caveat in reports + rules; write-up pending) |

---

## T6 — GBDT results at 1.0 are cut off by the 2000-tree cap

Found by T3. `common/gbdt.MAX_ROUNDS` = 2000; Phase 1 (10 % of train) mostly picks lr 0.03,
which on the full split needs more trees. All features, 01b params, seed 42, 1.0
(`shap/10_catboost_check/cap_check.py`):

| model | cap 2000 | cap 10,000 (trees used) |
|---|---|---|
| LightGBM | 0.6682 (capped) | 0.6763 (4252) |
| CatBoost | 0.6776 | 0.6817 (4845, 66 min) |
| XGBoost | 0.6828 (early-stopped at 1698) | not affected |

Effect: LightGBM / CatBoost numbers at 1.0 with lr 0.03 are lower bounds (−0.004 to −0.008
or more), and arm-to-arm differences at 1.0 for these two models mix feature effects with
how far each run got. 0.1 results and XGBoost are not affected; deep models are not affected.

Options:
- **Report it** (no compute): state the cap in the write-up, lean on 0.1 and XGBoost for
  GBDT comparisons at 1.0.
- **Rerun at 1.0 with a higher cap** (e.g. 10,000): raising MAX_ROUNDS changes the Phase-1
  signature, so keep Phase-1 params fixed (copy them) and refit only Phase 2. LightGBM is
  ~6 min per fit; CatBoost up to ~1 h. All arms × 3 seeds ≈ 100+ CatBoost fits, so likely
  restrict to the arms the thesis cites (01b, 02, 03, 06, 08, 09).

- [x] decide: report only, or rerun (which arms) — **2026-12-13: report only**, no reruns
- [x] caveat in the rules file (`results-interpretation.md`)
- [x] caveat in the generated reports: `aggregate.py` marks every LightGBM / CatBoost AUC
  at 1.0 with † and adds the note to `ABLATIONS.md` and each arm's `RESULTS.md`
- [ ] caveat in the thesis write-up (GBDT comparisons at 1.0 lean on XGBoost and on 0.1)

**Done when:** either the caveat is in the rules file and write-up, or the affected 1.0 GBDT
rows are rerun and the reports regenerated.

## Done (earlier items, from commit history)

| item | target | done |
|---|---|---|
| T1 | Do HUIM patterns add information beyond the raw features? (no) | 2026-12-05 |
| T2 | Is SHAP / LLM feature selection better than chance? (SHAP yes, LLM barely) | 2026-12-05 |
| T3 | Why does CatBoost prefer the LLM set to the SHAP set? (tree cap) | 2026-12-06 |
| T4 | Is the SHAP vs LLM gap about information or about encoding? (encoding) | 2026-12-06 |
| T5 | FT-Transformer collapse in arm 03 (excluded) | 2026-12-05 |
| T7 | Does XGBoost's own SHAP ranking pick a better top-10 than the MLP's? (MLP/ResNet yes, AutoInt/FT no) | 2026-12-16 |
| T8 | What does a foundation model's SHAP ranking pick? (TabPFN v2: helps GBDTs, hurts MLP/ResNet; TabPFN as classifier 0.61) | 2026-12-17 |
| T9 | Which SHAP model × LLM fusion picks the best top-10? (none beats the right SHAP ranking per model) | 2026-12-17 |
| 0 | Shared seeded runner for arms 01–06 | `ablations: shared seeded runner` |
| 1 | SHAP/HUIM extraction on 2020 train days only | `SHAP/HUIM: 2020 train-only extraction` |
| 2 | Arm 01b with matched training, FT-Transformer in every arm | `ablations: 01b arm` |
| 3 | Seed-42 runs of 01b/02/03/04 with both extractions | `ablations: seed-42 runs` |
| 4 | 3 seeds per arm + paired DeLong tests | `ablations: 3 seeds for every arm` |
| 5 | GBDT baselines + bake-off rows; 2024 sorted-extraction check | `ablations: LightGBM / XGBoost / CatBoost baselines` |
| 6 | `late` target | `feat(ablations): late target` |
| 7 | Random-subset baseline (partial — see T2) | `feat(ablations): ... random-subset baseline` |
