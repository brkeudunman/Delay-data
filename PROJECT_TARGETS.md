# Project targets

What the tabular study must still deliver, as of 2026-12-05. Each target is a research
question with a **done when** line; tick it only when its results are committed and
written into `.claude/rules/results-interpretation.md`.

Numbers: 2020, target `abs`, unless noted. Source of truth for figures:
`exp/Tab_exp/ablations/aggregate/ABLATIONS.md`. Arm folders live in
`exp/Tab_exp/ablations/`.

| ID | target | status |
|---|---|---|
| T1 | Do HUIM patterns add information beyond the raw features? | answered: no (reports refresh with T2) |
| T2 | Is SHAP / LLM feature selection better than chance? | answered: SHAP yes, LLM barely |
| T3 | Why does CatBoost prefer the LLM set to the SHAP set? | open |
| T4 | Is the SHAP vs LLM gap about information or about encoding? | open |
| T5 | Fix or exclude the FT-Transformer collapse in arm 03 on `late` | open |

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
- [ ] `paired_test.py` has no 08 vs 01b pair yet — add it for a DeLong row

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

- [ ] Afterwards (with T2): update `exp/Tab_exp/ablations/SUM_best_results.md`.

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

- [ ] Compute a CatBoost SHAP top-10 (CPU, short) and train CatBoost on it.
- [ ] Explain or report the reversal.

**Done when:** the reversal is explained or stated openly in the write-up.

## T4 — Is the SHAP vs LLM gap about information or about encoding?

SHAP picks continuous coordinates (O/D LATITUDE, LONGITUDE); the LLM picks categorical
ORIGIN_INDEX / DEST_INDEX / OP_CARRIER — largely the same information in another encoding.
This probably drives the large MLP / ResNet gaps (SHAP +0.03 to +0.09).

- [ ] Optional check: swap coordinates ↔ airport indices in one set and retrain.
- [ ] State the confound in the write-up either way.

**Done when:** the write-up states the confound, with or without the swap check.

## T5 — Fix or exclude the FT-Transformer collapse in arm 03 on `late`

FT-Transformer in 03 on `late` scores 0.584 (0.1) and 0.563 (1.0), against ~0.624 in 02.
This makes its 03 − 02 and 08 − 03 on `late` meaningless.

- [ ] Investigate (training log, early stopping, prediction spread), or exclude it from
      those comparisons with a note.

**Done when:** the `late` tables either have a valid FT-Transformer row or mark it excluded.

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
