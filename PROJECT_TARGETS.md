# Project targets

What the tabular study must still deliver, as of 2026-12-13. Each target is a research
question with a **done when** line; tick it only when its results are committed and
written into `.claude/rules/results-interpretation.md`.

Numbers: 2020, target `abs`, unless noted. Follow-up analyses (09, 10) live in
`exp/Tab_exp/ablations/followups/`. Source of truth for figures:
`exp/Tab_exp/ablations/aggregate/ABLATIONS.md`. Arm folders live in
`exp/Tab_exp/ablations/`.

| ID | target | status |
|---|---|---|
| T1 | Do HUIM patterns add information beyond the raw features? | answered: no (reports refresh with T2) |
| T2 | Is SHAP / LLM feature selection better than chance? | answered: SHAP yes, LLM barely |
| T3 | Why does CatBoost prefer the LLM set to the SHAP set? | answered: tree cap, not features |
| T4 | Is the SHAP vs LLM gap about information or about encoding? | answered: encoding |
| T5 | Fix or exclude the FT-Transformer collapse in arm 03 on `late` | done: excluded |
| T6 | GBDT results at 1.0 are cut off by the 2000-tree cap | decided: report only (caveat in reports + rules; write-up pending) |

---

## T1 — Do HUIM patterns add information beyond the raw features?

**Arm:** `08_all_plus_huim` (all features + 40 HUIM pattern columns), target `late`,
patterns from `shap_huim_extractions/03_2020_train_late`. Compared with `01b`.

**Why:** on `late`, 03 − 02 looked positive, but the late patterns re-introduce features the
SHAP top-10 dropped. 08 − 01b holds the raw features fixed, so it measures the patterns only.

**Status:** training complete 2026-12-05 (42 rows, `08_all_plus_huim/results.csv`).
- [x] 0.1, all models, seeds 42/43/44
- [x] 1.0, GBDTs, seeds 42/43/44; deep models seed 42
- [x] 1.0, deep models, seeds 43/44
- [x] final step: aggregate + report refreshed 2026-12-05 (main queue checkpoint)
- [x] 08 vs 01b added to `paired_test.py` defaults; `paired_tests_late.md` regenerated

Resume if interrupted (finished jobs are skipped):
```
uv run python exp/Tab_exp/ablations/queue/run_queue.py --jobs exp/Tab_exp/ablations/queue/jobs_08.yaml --workdir exp/Tab_exp/ablations/queue/run_08
```

**Result (08 − 01b, mean of 3 seeds):** GBDTs −0.001 to +0.0003 at both fractions, mixed signs
— no gain; FT-Transformer +0.002 (0.1) / +0.0001 (1.0). Only MLP and ResNet gain, +0.005 at
1.0 (consistent across seeds), and they stay below the GBDTs. The `late` 03 − 02 gain for
GBDTs was feature recovery, not pattern value.

**Done when:** all 1.0 seeds are in, paired tests on `late` are regenerated, and the
conclusion is in the rules file.

- [x] Afterwards (with T2): update `exp/Tab_exp/ablations/SUM_best_results.md` (and the
  ablations `README.md`), done 2026-12-13.

## T2 — Is SHAP / LLM feature selection better than chance?

**Arm:** `07_random_subset` — k = 5 and 10 features drawn at random from the 18
(`subsets.json`), one seed per subset.

| part | subsets done |
|---|---|
| GBDTs, 0.1 and 1.0 | 10 / 10 — complete |
| deep models, 0.1 | 5 / 10 |
| deep models, 1.0 | 5 / 10 (completed 2026-12-05) |

**So far:** SHAP beats every random subset for deep models and 8–10 of 10 for GBDTs,
except CatBoost k10 at 1.0 (2 / 10, see T3). The LLM sets beat most random subsets for
GBDTs, but LLM top-10 beats only 1 of 5 for MLP and ResNet at 0.1.

**Result (seed 42, deep models now 5 subsets at both fractions):** SHAP beats all 5 random
subsets in 12 of 16 deep-model cells and 4 of 5 in the rest, 0.011–0.082 above the random
median. The LLM sets sit near the random median for MLP / ResNet (beat 1–4 of 5, −0.019 to
+0.008) and above all 5 only on AutoInt / FT (at 0.1, and at k10 for 1.0). GBDTs: see the 10-subset ranks above.

**Decided 2026-12-05: minimal scope.** The 20 s5–s9 deep-model jobs are marked done/dropped in
`queue/state.json` (backup kept outside the repo); the queue starts automatically after T1.

Options considered (runs after T1; same GPU lane, main queue `queue/state.json`):
- **Minimal, ~1.5 GPU h:** k5 s2–s4 at 1.0 → 5 subsets for deep models at both fractions.
  Enough for "SHAP beats chance".
- **Full, ~31 GPU h:** s5–s9 for deep models → 10 subsets like the GBDTs. Needed to claim
  "LLM top-10 is no better than chance for MLP / ResNet".

To run only part of the pending jobs, trim them in `queue/state.json` (or regenerate with
`queue/make_jobs.py`) before `queue/start_queue.cmd`.

**Done when:** the chosen subsets are complete and SHAP / LLM are reported as a rank among
random subsets of the same size (margin over the random median, not p-values).

## T3 — Why does CatBoost prefer the LLM set to the SHAP set?

At 1.0, CatBoost on the SHAP top-10 scores 0.6559, below the LLM top-10 (0.6745, all three
seeds), below all features (0.6768), and above only 2 of 10 random subsets. The other GBDTs
do not show this.

**Answer (2026-12-06, follow-up `followups/10_catboost_check`, see its README): the training budget.**
The losing runs were tuned in Phase 1 (10 % of train) to lr 0.03 / depth 6, the winner to
lr 0.1 / depth 8. At lr 0.03 CatBoost on the full split stops at the 2000-tree cap. Refit
with the same params (seed 42, 1.0), the sets tie: SHAP top-10 0.6774, LLM top-10 0.6759,
LLM + coords 0.6770 (lr 0.1 / depth 8); 0.6558 / 0.6590 / 0.6591 at lr 0.03 (all capped).
The "coordinates cost CatBoost 0.016" note from T4 is the same artifact.

Also: CatBoost's own SHAP top-10 (indices first) gives CatBoost 0.6450 at 0.1, +0.008 over
the MLP ranking and level with all features; LightGBM / XGBoost do slightly better with the
MLP ranking. A SHAP ranking is specific to the model it explains.

- [x] Compute a CatBoost SHAP top-10 (CPU, short) and train CatBoost on it.
- [x] Explain or report the reversal.

**Done when:** the reversal is explained or stated openly in the write-up.

## T6 — GBDT results at 1.0 are cut off by the 2000-tree cap

Found by T3. `common/gbdt.MAX_ROUNDS` = 2000; Phase 1 (10 % of train) mostly picks lr 0.03,
which on the full split needs more trees. All features, 01b params, seed 42, 1.0
(`followups/10_catboost_check/cap_check.py`):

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

## T4 — Is the SHAP vs LLM gap about information or about encoding?

SHAP picks continuous coordinates (O/D LATITUDE, LONGITUDE); the LLM picks categorical
ORIGIN_INDEX / DEST_INDEX. In 2020 every airport index maps to exactly one coordinate pair
(316 airports, checked), so the two are the **same information in another encoding**.

**Follow-up:** `followups/09_encoding_swap` (see its README; explains 06 vs 02 / 02b, not an ablation), two information-equivalent variants:
- `llm10_plus_coords` = LLM top-10 + 4 coordinates → 09 − 06 isolates adding coordinates;
- `shap5_index` = SHAP top-5 with O_LAT + O_LON → ORIGIN_INDEX → 09 − 02b isolates removing them.

**Status:** done 2026-12-06 (`followups/09_encoding_swap/results.csv`, 84 rows, no collapsed fits).

**Result — the SHAP vs LLM gap is an encoding effect, not better feature selection.**
Adding the coordinates to the LLM top-10 (no new information) reproduces the SHAP − LLM gap
almost exactly (mean over seeds, AUC):

| model | 0.1: SHAP10 − LLM10 | 0.1: LLM10+coords − LLM10 | 1.0: SHAP10 − LLM10 | 1.0: LLM10+coords − LLM10 |
|---|---|---|---|---|
| LightGBM | +0.009 | +0.010 | +0.011 | +0.011 |
| XGBoost | +0.008 | +0.009 | +0.010 | +0.009 |
| CatBoost | +0.002 | +0.003 | −0.019 | −0.016 |
| FT-Transformer | +0.001 | +0.001 | +0.016 | +0.008 |
| AutoInt | −0.002 | −0.001 | +0.005 | +0.009 |
| ResNet | +0.033 | +0.034 | +0.055 | +0.062 |
| MLP | +0.038 | +0.037 | +0.046 | +0.059 |

Every per-seed delta has the same sign as its mean. The reverse swap agrees: replacing
O_LATITUDE + O_LONGITUDE in the SHAP top-5 by ORIGIN_INDEX costs MLP −0.035 / −0.048,
ResNet −0.022 / −0.029 and the GBDTs −0.006 to −0.009 (0.1 / 1.0), while AutoInt and
FT-Transformer gain at 1.0 (+0.012, +0.011): attention models handle the index embedding
well, MLP-type models and trees prefer the continuous coordinates.

Only FT-Transformer at 1.0 keeps half of the gap (+0.008 of +0.016) after the swap.
CatBoost at 1.0 looked like the exception (adding the coordinates seemed to *cost* 0.016 on
all three seeds). T3 showed this is a parameter artifact: 06 and 09 were tuned to different
learning rates and the lr 0.03 run hit the 2000-tree cap. With equal params the gap is
+0.001.

- [x] runs complete
- [x] 09 − 06 and 09 − 02b per model, seed-paired; conclusion in the rules file

## T5 — FT-Transformer collapse in arm 03 — done 2026-12-05

**Cause:** 4 FT-Transformer fits in arm 03 (10 layers, lr 1e-3, d_model 128) never left the
prior: train loss stayed at the base-rate entropy (0.290 vs 0.288 for 8.4 % positives) and
every test row got the same probability (std ≤ 9e-5; healthy runs ≥ 0.0146). Runs: `late`
s42 @0.1, s42 @1.0, s44 @1.0, and `abs` s43 @1.0. Not a feature effect: the same params
train normally in arm 08 and on other seeds.

**Fix:** `aggregate/find_degenerate.py` writes `aggregate/degenerate_runs.csv`; `aggregate.py`
and `paired_test.py` exclude those runs and ABLATIONS.md lists them. They are not re-run
(re-rolling only failed seeds would bias the arm upward); cells below 3 seeds show `n<3`.
The runner now prints a WARNING when a fit returns constant predictions.

**Effect:** FT-Transformer 03 − 02 on `late` becomes +0.0018 (0.1, 2 seeds) and −0.0003
(1.0, 1 seed), in line with the other models; the earlier −0.04 / −0.06 were the collapses.

Also found: arm 03 × FT-Transformer × `abs` × 1.0 never had a seed 44 run (main table).
Run started 2026-12-05 (planned seed, not a replacement).

---

## Done (earlier items, from commit history)

| former item | target | commit |
|---|---|---|
| 0 | Shared seeded runner for arms 01–06 | `ablations: shared seeded runner` |
| 1 | SHAP/HUIM extraction on 2020 train days only | `SHAP/HUIM: 2020 train-only extraction` |
| 2 | Arm 01b with matched training, FT-Transformer in every arm | `ablations: 01b arm` |
| 3 | Seed-42 runs of 01b/02/03/04 with both extractions | `ablations: seed-42 runs` |
| 4 | 3 seeds per arm + paired DeLong tests | `ablations: 3 seeds for every arm` |
| 5 | GBDT baselines + bake-off rows; 2024 sorted-extraction check | `ablations: LightGBM / XGBoost / CatBoost baselines` |
| 6 | `late` target | `feat(ablations): late target` |
| 7 | Random-subset baseline (partial — see T2) | `feat(ablations): ... random-subset baseline` |
