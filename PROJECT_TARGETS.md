# Project targets

What the tabular study must still deliver, as of 2026-12-16. Each target is a research
question with a **done when** line; tick it only when its results are committed and
written into `.claude/rules/results-interpretation.md`.

Numbers: 2020, target `abs`, unless noted. Arm folders live in
`exp/Tab_exp/ablations/<group>/` (baseline, shap, huim, llm, fusion, followups); follow-up 09 in
`followups/`, follow-up 10 in `shap/10_catboost_check/`. Source of truth for figures:
`exp/Tab_exp/ablations/aggregate/ABLATIONS.md`. How to run arms 12–13: section
"Running arms 12–13" below. Finished targets keep only their name in the Done list at the end.

| ID | target | status |
|---|---|---|
| T6 | GBDT results at 1.0 are cut off by the 2000-tree cap | decided: report only (caveat in reports + rules; write-up pending) |
| T8 | What does a foundation model's SHAP ranking pick? (arm 13, TabPFN) | built, not run |
| T9 | Which SHAP model × LLM fusion picks the best top-10? (arm 12) | grid built (qwen columns), new LLMs + full run pending |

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

## Running arms 12–13 (Colab + PC)

Rules for T8–T9:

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

Order: **T8 → T9** (arm 12's grid uses the rankings of arms 11 and 13 as rows).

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

| item | target | done |
|---|---|---|
| T1 | Do HUIM patterns add information beyond the raw features? (no) | 2026-12-05 |
| T2 | Is SHAP / LLM feature selection better than chance? (SHAP yes, LLM barely) | 2026-12-05 |
| T3 | Why does CatBoost prefer the LLM set to the SHAP set? (tree cap) | 2026-12-06 |
| T4 | Is the SHAP vs LLM gap about information or about encoding? (encoding) | 2026-12-06 |
| T5 | FT-Transformer collapse in arm 03 (excluded) | 2026-12-05 |
| T7 | Does XGBoost's own SHAP ranking pick a better top-10 than the MLP's? (MLP/ResNet yes, AutoInt/FT no) | 2026-12-16 |
| 0 | Shared seeded runner for arms 01–06 | `ablations: shared seeded runner` |
| 1 | SHAP/HUIM extraction on 2020 train days only | `SHAP/HUIM: 2020 train-only extraction` |
| 2 | Arm 01b with matched training, FT-Transformer in every arm | `ablations: 01b arm` |
| 3 | Seed-42 runs of 01b/02/03/04 with both extractions | `ablations: seed-42 runs` |
| 4 | 3 seeds per arm + paired DeLong tests | `ablations: 3 seeds for every arm` |
| 5 | GBDT baselines + bake-off rows; 2024 sorted-extraction check | `ablations: LightGBM / XGBoost / CatBoost baselines` |
| 6 | `late` target | `feat(ablations): late target` |
| 7 | Random-subset baseline (partial — see T2) | `feat(ablations): ... random-subset baseline` |
