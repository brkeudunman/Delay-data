# Project targets

What the tabular study must still deliver, as of 2026-12-16. Each target is a research
question with a **done when** line; tick it only when its results are committed and
written into `.claude/rules/results-interpretation.md`.

Numbers: 2020, target `abs`, unless noted. Arm folders live in
`exp/Tab_exp/ablations/<group>/` (baseline, shap, huim, llm, fusion, followups); follow-up 09 in
`followups/`, follow-up 10 in `shap/10_catboost_check/`. Source of truth for figures:
`exp/Tab_exp/ablations/aggregate/ABLATIONS.md`. How to run arms 11–13: section
"Running arms 11–13" below.

| ID | target | status |
|---|---|---|
| T1 | Do HUIM patterns add information beyond the raw features? | answered: no (reports refresh with T2) |
| T2 | Is SHAP / LLM feature selection better than chance? | answered: SHAP yes, LLM barely |
| T3 | Why does CatBoost prefer the LLM set to the SHAP set? | answered: tree cap, not features |
| T4 | Is the SHAP vs LLM gap about information or about encoding? | answered: encoding |
| T5 | Fix or exclude the FT-Transformer collapse in arm 03 on `late` | done: excluded |
| T6 | GBDT results at 1.0 are cut off by the 2000-tree cap | decided: report only (caveat in reports + rules; write-up pending) |
| T7 | Does XGBoost's own SHAP ranking pick a better top-10 than the MLP's? (arm 11) | answered: better for MLP/ResNet, worse for AutoInt/FT, ≈ for GBDTs |
| T8 | What does a foundation model's SHAP ranking pick? (arm 13, TabPFN) | built, not run |
| T9 | Which SHAP model × LLM fusion picks the best top-10? (arm 12) | grid built (qwen columns), new LLMs + full run pending |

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

**Answer (2026-12-06, follow-up `shap/10_catboost_check`, see its README): the training budget.**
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

## Running arms 11–13 (Colab + PC)

Rules for T7–T9:

1. **Colab = deep models** (MLP, AutoInt, ResNet, FTTransformer) on an L4 runtime.
   **PC = GBDTs** (LightGBM, XGBoost, CatBoost): Colab has only 2 CPU cores.
2. One Colab session at a time. Never run the same arm with the same settings (same
   `PHASE2_FRAC` and model) in two places: the merge reports a conflict.
3. `PHASE2_FRAC = 0.1` and `1.0` never overwrite each other: separate rows, separate files.
4. After a disconnect, **Run all** again: finished models are skipped.
5. When a Colab run is done, run the **last cell** (finishes writing to Drive).
6. Switching runtime mid-run (e.g. T4 → L4): Interrupt, run the last cell, delete the
   `.running__*` files in the arm's Drive run folder, change runtime, Run all.

Commands run from the repo root. Loops are given for PowerShell (`foreach`) and bash (`for`;
also for `!` in Claude Code).

**Shared final step after each arm (~5 min): merge, aggregate, commit.**

```bash
uv run python exp/Tab_exp/ablations/colab/colab_merge.py "G:/My Drive/aeolus/runs" --arm <group>/<arm>          # dry run
uv run python exp/Tab_exp/ablations/colab/colab_merge.py "G:/My Drive/aeolus/runs" --arm <group>/<arm> --apply  # write
uv run python exp/Tab_exp/ablations/aggregate.py                                                                 # -> ABLATIONS.md
```

A **`best_params conflict`** is harmless when both sides picked the same `params` with the same
`phase1_sig` (only the CV scores differ in the 4th decimal: hardware). If the chosen `params`
differ, stop and check before going on (the repo entry is kept). Then commit and push.

Order: **T7 → T8 → T9** (arm 12's grid uses the rankings of arms 11 and 13 as rows).

## T7 — Does XGBoost's own SHAP ranking pick a better top-10 than the MLP's?

**Arm:** `shap/11_xgb_shap_top10` — XGBoost TreeSHAP top-10 (all 254k rows of days 8–9),
otherwise identical to arm 02. Compared with 02 (MLP-SHAP), 10 (CatBoost-SHAP), 01b (all).

**Status:** training complete 2026-12-16 (42 rows; no collapsed fits).
- [x] PC, GBDTs at 1.0, seeds 42/43/44
- [x] Colab, 7 models at 0.1, seeds 42/43/44; merged
- [x] Colab, deep models at 1.0, seeds 42/43/44 (~1–1.5 h per seed on T4, less on L4).
  Notebook `exp/Tab_exp/ablations/colab/notebooks/shap__11_xgb_shap_top10.ipynb`:

  ```python
  SEEDS = [42, 43, 44]
  MODELS = "MLP,AutoInt,ResNet,FTTransformer"   # no GBDTs: the 1.0 GBDTs ran on the PC
  PHASE2_FRAC = 1.0
  REUSE_PARAMS = True
  ```

- [x] merge (`--arm shap/11_xgb_shap_top10`), aggregate, commit
- [x] conclusion in the rules file

**Result (11 − 02, seed-paired, AUC):** at 0.1 better for MLP (+0.016 / +0.018 / +0.021;
0.6232 vs 0.6050, also +0.033 over all features) and ResNet (+0.008 to +0.016); GBDTs +0.001 to
+0.003 on every seed (XGBoost 0.6443 = all features); AutoInt / FT −0.001 to −0.010 (noisy). At
1.0: XGBoost −0.001 to −0.002 on every seed, LightGBM −0.0005, CatBoost −0.004 (lower bound,
T6). Deep models at 1.0: MLP 0.6537 vs 0.6252 (+0.021 to +0.035), ResNet 0.6627 vs 0.6469
(+0.015 to +0.017), both ~+0.05 over all features; AutoInt 0.6498 vs 0.6666 (−0.010 to −0.021) and
FT-Transformer 0.6461 ± 0.010 vs 0.6741 (−0.018 to −0.038), every seed. So the XGBoost ranking
suits MLP-type models and hurts the attention models; for GBDTs it is about as good as the MLP
ranking. Unlike CatBoost (T3), XGBoost's own ranking does not help XGBoost. No top-10 beats
XGBoost on all features (0.6829).

**Done when:** 42 rows in `results.csv` (7 models × 3 seeds × 2 fractions), the row in
`ABLATIONS.md` filled, conclusion in the rules file.

## T8 — What does a foundation model's SHAP ranking pick? (TabPFN + SHAP)

**Arm:** `shap/13_tabpfn_shap` — Part A: permutation SHAP of TabPFN's P(delay) (context ≤10k
rows of days 1–7, 1,000 explained rows of days 8–9) → top-10 → the usual runner arm. Part B
(optional): TabPFN as the classifier on the MLP-SHAP and TabPFN-SHAP top-10 sets, full test split.
Own notebook: `exp/Tab_exp/ablations/shap/13_tabpfn_shap/colab_tabpfn_shap.ipynb`.

**Status:** built and tested end-to-end with TabPFN v2 on the PC; no real run yet.

Once, before the first run (~5 min):
- [ ] Pick **v3** (newer, needs a key) or **v2** (no key, tested). v3: log in at
  <https://ux.priorlabs.ai>, accept the licence, copy the key from
  <https://ux.priorlabs.ai/account>, add it as the Colab secret **`TABPFN_TOKEN`** (key icon in
  the left bar; give the notebook access). Never write the key into a file or notebook.
- [ ] `MyDrive/aeolus/data/` holds `Flight_tab_2020.csv` and `data_info_2020.yaml`.

Runs:
- [ ] **Colab, ranking + deep models at 0.1 + Part B** (L4: ranking ~0.5 h, deep models as long
  as arm 11, Part B ~15 min per set and seed). Parameters (leave the rest):

  ```python
  MODEL_VERSION = "v3"          # "v2" without a key
  SEEDS = [42, 43, 44]
  MODELS = "MLP,AutoInt,ResNet,FTTransformer"
  PHASE2_FRAC = 0.1
  RUN_RUNNER = True
  RUN_PART_B = True             # False if short on time
  ```

  On an out-of-memory error: `PART_B_BATCH = 20_000`, Run all again.
- [ ] **Copy the ranking into the repo by hand** (`colab_merge` does not copy it): from
  `G:/My Drive/aeolus/runs/shap__13_tabpfn_shap/` copy `tabpfn_shap_ranking.csv`,
  `tabpfn_shap_meta.json`, `tabpfn_shap_values.npz` into `exp/Tab_exp/ablations/shap/13_tabpfn_shap/`.
  Part B: `tabpfn_classifier/results_tabpfn.csv` → the same folder,
  `tabpfn_classifier/predictions/*.npy` → its `predictions/` (skip existing files).
  **Commit and push at once:** the PC GBDTs, the 1.0 Colab run and T9's TabPFN row read it.
- [ ] **PC, GBDTs at 0.1 and 1.0** (~3–4 h, can run while Colab runs). PowerShell:

  ```powershell
  foreach ($s in 42,43,44) { uv run python exp/Tab_exp/ablations/shap/13_tabpfn_shap/run.py --seed $s --models LightGBM,XGBoost,CatBoost --reuse-params }
  foreach ($s in 42,43,44) { uv run python exp/Tab_exp/ablations/shap/13_tabpfn_shap/run.py --seed $s --models LightGBM,XGBoost,CatBoost --reuse-params --set training.phase2_frac=1.0 }
  ```

  bash:

  ```bash
  for s in 42 43 44; do uv run python exp/Tab_exp/ablations/shap/13_tabpfn_shap/run.py --seed $s --models LightGBM,XGBoost,CatBoost --reuse-params; done
  for s in 42 43 44; do uv run python exp/Tab_exp/ablations/shap/13_tabpfn_shap/run.py --seed $s --models LightGBM,XGBoost,CatBoost --reuse-params --set training.phase2_frac=1.0; done
  ```

- [ ] **Colab, deep models at 1.0:** same notebook with `PHASE2_FRAC = 1.0`,
  `RUN_PART_B = False`; keep `RERUN_RANKING = False` (reuses the ranking on Drive).
- [ ] merge (`--arm shap/13_tabpfn_shap`), aggregate, commit; fill the README's Results section

**Done when:** 42 rows in `results.csv`, `tabpfn_shap_ranking.csv` committed, and (if Part B ran)
6 rows in `results_tabpfn.csv` (2 sets × 3 seeds). Compare Part B rows only with each other:
TabPFN sees ≤10k rows, so they are not like-for-like with runner rows.

## T9 — Which SHAP model × LLM fusion picks the best top-10?

**Arm:** `fusion/12_shap_llm_fusion` — rows = the model SHAP explains (MLP, CatBoost, XGBoost,
TabPFN), columns = the LLM ranking the features (qwen2.5:7b, llama3.1:8b, gemma2:9b,
mistral:7b), cell = reciprocal-rank fusion (k = 60) top-10. One cell is picked on the
validation days (XGBoost screen, test days never used), then trained like any arm.

**Status:** grid built with the qwen columns; best cell so far `mlp_shap_2020__qwen2-5-7b_data_free`
(val AUC 0.6413 vs its SHAP-only set 0.6398; all features 0.6442). See the arm README.

- [ ] **Colab, 3 new LLM rankings** (~30–60 min, T4 is enough, no key):
  `exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/llm_grid_colab.ipynb`, defaults
  (`LLM_MODELS = ["llama3.1:8b", "gemma2:9b", "mistral:7b"]`, `VARIANTS = ["data_free"]`,
  `RUN_SCREENING = False`), Run all.
- [ ] **Copy by hand** `*.csv`, `*.json`, `raw/` from
  `G:/My Drive/aeolus/runs/fusion__12_shap_llm_fusion/llm_rankings/` into
  `exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/llm_rankings/` (create the folder).
- [ ] **PC, build and screen** (~30–60 min; needs T8's ranking committed for the TabPFN row):

  ```bash
  uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/build_grid.py
  uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/build_matrices.py
  uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/screen_grid.py --seeds 42,43,44
  ```

- [ ] **Pick a cell** from `fusion/12_shap_llm_fusion/grid/SCREENING.md` (gaps under 2× the seed
  std are ties). Commit and push `llm_rankings/`, `fused/`, `grid/`, `matrices/`, `figures/`:
  Colab reads the new `fused/*.csv` from GitHub.
- [ ] **Full ablation of the cell** (~1 day; `<cell>` = the name without `.csv`).
  Colab, deep models, `PHASE2_FRAC = 0.1` then `1.0`, notebook
  `exp/Tab_exp/ablations/colab/notebooks/fusion__12_shap_llm_fusion.ipynb`:

  ```python
  SEEDS = [42, 43, 44]
  MODELS = "MLP,AutoInt,ResNet,FTTransformer"
  EXTRA_SET = ["features.importance_file=fused/<cell>.csv"]
  ```

  PC, GBDTs. PowerShell:

  ```powershell
  foreach ($s in 42,43,44) { uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/run.py --seed $s --models LightGBM,XGBoost,CatBoost --reuse-params --set features.importance_file=fused/<cell>.csv }
  foreach ($s in 42,43,44) { uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/run.py --seed $s --models LightGBM,XGBoost,CatBoost --reuse-params --set features.importance_file=fused/<cell>.csv --set training.phase2_frac=1.0 }
  ```

  bash:

  ```bash
  for s in 42 43 44; do uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/run.py --seed $s --models LightGBM,XGBoost,CatBoost --reuse-params --set features.importance_file=fused/<cell>.csv; done
  for s in 42 43 44; do uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/run.py --seed $s --models LightGBM,XGBoost,CatBoost --reuse-params --set features.importance_file=fused/<cell>.csv --set training.phase2_frac=1.0; done
  ```

- [ ] merge (`--arm fusion/12_shap_llm_fusion`), `build_matrices.py` again (adds the cell's row to
  the AUC matrix), aggregate, commit

**Done when:** 42 rows for the chosen cell in `results.csv`, its row in `matrices/MATRICES.md`
filled, and the cell compared seed-paired with its SHAP row (02/10/11/13) and LLM column (06);
GBDTs at 1.0 compared on XGBoost only (T6).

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
