# Colab Notebooks for Ablation Arms — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One generated Colab notebook per shared-runner ablation arm, which runs that arm on a Colab GPU and writes to Google Drive, plus a local script that merges the Drive results back into the repo.

**Architecture:** The notebook clones the fork, then calls a small helper module from the clone (`colab_session.py`) for all logic, so that logic is unit-tested locally. The notebooks themselves are generated from one template (`make_notebooks.py`). `colab_merge.py` reads the Drive-for-desktop folder and appends only new rows, params, predictions and side files to the repo; it writes only with `--apply`.

**Tech Stack:** Python 3.12, pandas, pyyaml, stdlib `json` (notebooks are written as nbformat 4.4 JSON, no `nbformat` dependency), pytest via `uv run --with pytest` (no pyproject change).

**Spec:** `docs/superpowers/specs/2026-12-13-colab-notebooks-design.md`

## Global Constraints

- No change to `exp/Tab_exp/ablations/common/`, `aggregate.py`, `paired_test.py` or `results.csv` columns. No new entry in `pyproject.toml`.
- Everything new lives in `exp/Tab_exp/ablations/colab/`. Tests: `uv run --with pytest pytest exp/Tab_exp/ablations/colab/tests -q` from the repo root.
- `colab_session.py`, `naming.py` and `colab_merge.py` must import without torch/mambular (torch is imported only inside `env_record`).
- Colab pins (one constant `PINS` in `make_notebooks.py`): `mambular==1.5.1`, `pretab==0.0.1`, `lightning==2.6.1` (spec), plus `scikit-learn==1.8.0`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `catboost==1.2.10`, `pandas>=2.0.3,<3.0.0`, `psutil`, `pyyaml` (plan call: same versions as `uv.lock`). torch and numpy are Colab's own.
- Drive layout: `<DRIVE_ROOT>/data/Flight_tab_2020.csv`, `<DRIVE_ROOT>/data/data_info_2020.yaml`, `<DRIVE_ROOT>/runs/<run folder>/`. Default `DRIVE_ROOT = "/content/drive/MyDrive/aeolus"`.
- Run folder name = arm path relative to `exp/Tab_exp/ablations/` with `/` → `__` (e.g. `followups__09_encoding_swap`).
- Notebook defaults (spec): `SEEDS=[42]`, `TARGET="abs"`, `MODELS="MLP,AutoInt,ResNet,FTTransformer"`, `PHASE2_FRAC=0.1`, `REUSE_PARAMS=True`, `EXTRA_SET=[]`, `REPO_REF="main"`, `REPO_URL="https://github.com/brkeudunman/Delay-data.git"`. Exception: `followups/10_catboost_check` defaults to `MODELS="LightGBM,XGBoost,CatBoost"` (its config says GBDTs only).
- No secrets in notebooks or the repo. The token comes only from the Colab secret `GH_TOKEN` and is removed from the git remote right after the clone.
- `colab_merge.py` writes nothing without `--apply`.

## Review Focus

1. **Merging the same Drive folder twice** (people re-run merges): the second `--apply` adds 0 rows and 0 files. Test in Task 1.
2. **A Colab `results.csv` with a column the repo file lacks** (newer runner on the clone): the column is kept, appended after the repo's columns, empty for old rows. Test in Task 1.
3. **A run folder whose arm no longer exists** (renamed arm, typo on Drive): reported, other arms still merged, exit code 1. Test in Task 1.
4. **A local run active on the same arm** (`results.csv.lock` in the repo arm dir): that arm is skipped with a message and nothing is written to it. Test in Task 1.
5. **Re-opening the notebook after a disconnect**: `prepare_run_folder` never overwrites the Drive `results.csv` / `best_params.json` with the repo copy, and a private repo without `GH_TOKEN` fails fast instead of hanging on a git password prompt. Tests in Task 2 and Task 3.

---

### Task 1: Run-folder naming and `colab_merge.py`

**Files:**
- Create: `exp/Tab_exp/ablations/colab/naming.py`
- Create: `exp/Tab_exp/ablations/colab/colab_merge.py`
- Create: `exp/Tab_exp/ablations/colab/tests/conftest.py` (puts `colab/` on `sys.path`)
- Test: `exp/Tab_exp/ablations/colab/tests/test_naming.py`, `exp/Tab_exp/ablations/colab/tests/test_colab_merge.py`

**Interfaces:**
- Produces (`naming.py`):
  - `ABLATIONS_DIR: Path` (= `Path(__file__).resolve().parents[1]`)
  - `run_folder_name(arm_rel: str) -> str` — `"followups/09_encoding_swap"` → `"followups__09_encoding_swap"`
  - `arm_rel_from_folder(folder: str) -> str` — the inverse
- Produces (`colab_merge.py`):
  - `SKIP_KEY = ["model", "seed", "target", "phase2_frac", "extraction"]` (copy of `common/runner.py:61`)
  - `merge_results(repo_df: pd.DataFrame, colab_df: pd.DataFrame) -> tuple[pd.DataFrame, int, list[dict]]` — (merged frame, rows added, conflicts as key dicts)
  - `merge_json(repo: dict, colab: dict) -> tuple[dict, list[str], list[str]]` — (merged, added keys, conflicting keys; repo value kept)
  - `merge_arm(run_dir: Path, arm_dir: Path, ablations_dir: Path, apply: bool) -> dict` — summary `{"arm", "rows_added", "conflicts", "params_added", "files_copied", "skipped_reason"}`
  - `main(argv: list[str] | None = None) -> int` — CLI `colab_merge.py RUNS_DIR [--arm ARM_REL] [--apply]`

- [ ] **Step 1: Create the branch and commit the spec and plan**

```bash
git checkout -b colab-notebooks
git add docs/superpowers/specs/2026-12-13-colab-notebooks-design.md docs/superpowers/plans/2026-12-13-colab-notebooks.md
git commit -m "docs: design and plan for Colab notebooks per ablation arm"
```

- [ ] **Step 2: Write the failing tests**

`test_naming.py`:
- `test_round_trip`: for `"03_shap_plus_huim"` and `"followups/09_encoding_swap"`, `arm_rel_from_folder(run_folder_name(x)) == x`, and `run_folder_name("followups/09_encoding_swap") == "followups__09_encoding_swap"`.

`test_colab_merge.py` (build tiny fixture trees in `tmp_path`: `ablations/<arm>/results.csv`, `best_params.json`, `ablations/test_hashes.json`, and `runs/<folder>/...`; rows use the real `RESULT_COLUMNS` header from `common/runner.py`):
- `test_skip_key_matches_runner`: `ast`-parse `common/runner.py`, read the `SKIP_KEY` assignment, assert it equals `colab_merge.SKIP_KEY`.
- `test_adds_only_new_rows`: repo has (MLP, 42, abs, 0.1, 02_2020_train); colab has that row unchanged + (MLP, 43, ...) → `rows_added == 1`, merged has 2 rows, `conflicts == []`.
- `test_conflict_keeps_repo_row`: same key, colab `auc` differs → `rows_added == 0`, one conflict, merged `auc` equals the repo value.
- `test_extra_column_kept` (Review Focus 2): colab has an extra column `gpu` → merged columns = repo columns + `["gpu"]`; old rows are NaN there.
- `test_merge_json_added_and_conflicts`: `merge_json({"a": 1}, {"a": 2, "b": 3}) == ({"a": 1, "b": 3}, ["b"], ["a"])`.
- `test_dry_run_writes_nothing`: `merge_arm(..., apply=False)` reports `rows_added == 1`; repo `results.csv` bytes unchanged.
- `test_apply_then_idempotent` (Review Focus 1): `main([runs, "--apply"])` returns 0; a second identical call reports 0 rows added and copies 0 files; `results.csv` bytes identical after both calls.
- `test_copies_side_files`: run folder has `predictions/MLP__s43__abs__p0.1__02_2020_train.npy`, `_ytest/abs__x.npy`, `colab_env.jsonl` (2 lines) → after `--apply`, the prediction is in `<arm>/predictions/`, the label file in `ablations/_ytest/`, and `<arm>/colab_runs.jsonl` has the 2 lines; re-apply does not duplicate lines.
- `test_test_hash_conflict_is_error`: run folder `test_hashes.json` has the same key with a different `test_hash` → `main` returns 1 and nothing is written.
- `test_unknown_arm_reported` (Review Focus 3): runs dir has `nope_arm/` and a valid arm → valid arm merged, `main` returns 1, output names `nope_arm`.
- `test_lock_skips_arm` (Review Focus 4): repo `<arm>/results.csv.lock` exists → summary `skipped_reason` mentions the lock; repo files unchanged.

- [ ] **Step 3: Run the tests and verify they fail**

Run: `uv run --with pytest pytest exp/Tab_exp/ablations/colab/tests -q`
Expected: FAIL / errors with `ModuleNotFoundError: No module named 'naming'` / `'colab_merge'`.

- [ ] **Step 4: Implement `naming.py` and `colab_merge.py`**

- Key comparison exactly like the runner: both frames from `pd.read_csv`, compare `df[SKIP_KEY].astype(str)` row tuples.
- Conflict = same key and any of `auc, accuracy, f1_macro, test_hash` differs (as `str`).
- Column order of the written CSV: repo columns, then new colab columns in their colab order.
- `merge_arm` order: (1) skip with reason if `<arm>/results.csv.lock` or `best_params.json.lock` exists; (2) results; (3) `best_params.json` via `merge_json`; (4) copy-if-missing `predictions/*.npy` → `<arm>/predictions/`, `_ytest/*.npy` → `ablations/_ytest/`; (5) `subsets.json` via `merge_json` into `<arm>/subsets.json`; (6) append `colab_env.jsonl` lines not already in `<arm>/colab_runs.jsonl`. Writes happen only when `apply`.
- `main`: first check every run folder's `test_hashes.json` against `ablations/test_hashes.json` (conflict → print, return 1 before any write; new keys are added on `--apply`); then `merge_arm` per folder (or only `--arm`); warn (do not skip) when a run folder holds `.running__*`; print one line per arm; return 1 if any arm was unknown, else 0.

- [ ] **Step 5: Run the tests and verify they pass**

Run: `uv run --with pytest pytest exp/Tab_exp/ablations/colab/tests -q`
Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git add exp/Tab_exp/ablations/colab/naming.py exp/Tab_exp/ablations/colab/colab_merge.py exp/Tab_exp/ablations/colab/tests
git commit -m "feat(colab): merge script for Colab run folders on Drive"
```

---

### Task 2: `colab_session.py` (logic the notebook calls on Colab)

**Files:**
- Create: `exp/Tab_exp/ablations/colab/colab_session.py`
- Test: `exp/Tab_exp/ablations/colab/tests/test_colab_session.py`

**Interfaces:**
- Consumes: `naming.ABLATIONS_DIR`, `naming.run_folder_name`
- Produces:
  - `copy_data(drive_data_dir: Path, local_dir: Path) -> Path` — copies `Flight_tab_2020.csv` and `data_info_2020.yaml` unless a file of the same size is already there; returns `local_dir`; `FileNotFoundError` naming the missing Drive path otherwise.
  - `prepare_run_folder(run_dir: Path, arm_dir: Path) -> list[str]` — creates `run_dir`; copies `results.csv` / `best_params.json` from `arm_dir` only if missing in `run_dir`; deletes `run_dir/.running__*` and `run_dir/*.lock`; returns human-readable actions.
  - `build_command(arm_dir: Path, run_dir: Path, data_dir: Path, seed: int, target: str, models: str, phase2_frac: float, reuse_params: bool, extra_set: list[str], python: str = sys.executable) -> list[str]`
  - `run_streamed(cmd: list[str]) -> int` — prints child output line by line, returns the exit code.
  - `copy_side_files(arm_dir: Path, run_dir: Path) -> list[str]` — `ABLATIONS_DIR/test_hashes.json` → `run_dir/`, `ABLATIONS_DIR/_ytest/*.npy` → `run_dir/_ytest/`, `arm_dir/subsets.json` → `run_dir/` if present.
  - `env_record(repo_dir: Path, cmd: list[str], returncode: int) -> dict` — keys `timestamp, gpu, commit, cmd, returncode, versions` (`versions` = `torch, numpy, pandas, mambular, pretab, lightning, scikit-learn` via `importlib.metadata`; `gpu` = `torch.cuda.get_device_name(0)` or `"cpu"`).
  - `append_jsonl(path: Path, record: dict) -> None`
  - `rows_since(results_csv: Path, since: str) -> pd.DataFrame` — rows with `timestamp >= since` (format `%Y-%m-%d %H:%M:%S`), columns `model, seed, target, phase2_frac, extraction, auc`.

- [ ] **Step 1: Write the failing tests**

- `test_prepare_seeds_and_clears`: `arm_dir` with `results.csv`, `best_params.json`; `run_dir` with `.running__MLP__42__abs__0.1__x` and `results.csv.lock` → both copied, marker and lock gone.
- `test_prepare_never_overwrites` (Review Focus 5): `run_dir/results.csv` already has content `"drive"` → still `"drive"` after the call.
- `test_build_command`: for seed 43, `models="MLP"`, `phase2_frac=1.0`, `reuse_params=True`, `extra_set=["features.top_n=5"]`, `python="py"` →
  `["py", str(arm_dir/"run.py"), "--seed", "43", "--target", "abs", "--models", "MLP", "--out-dir", str(run_dir), "--set", f"paths.data_dir={data_dir.as_posix()}", "--set", "training.phase2_frac=1.0", "--set", "features.top_n=5", "--reuse-params"]`; with `reuse_params=False` the last element is absent.
- `test_copy_data_skips_same_size` and `test_copy_data_missing_raises`.
- `test_copy_side_files`: with a monkeypatched `colab_session.ABLATIONS_DIR` holding `test_hashes.json` and `_ytest/abs__h.npy`, and `arm_dir/subsets.json` → all three land in `run_dir`.
- `test_env_record_keys`: keys exactly as listed; `returncode` echoed.
- `test_rows_since`: 2 rows with timestamps before/after `since` → 1 row returned.
- `test_no_torch_on_import`: in a subprocess, `import colab_session, sys; assert "torch" not in sys.modules`.

- [ ] **Step 2: Run the tests and verify they fail**

Run: `uv run --with pytest pytest exp/Tab_exp/ablations/colab/tests/test_colab_session.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'colab_session'`.

- [ ] **Step 3: Implement `colab_session.py`**

`run_streamed`: `subprocess.Popen(cmd, stdout=PIPE, stderr=STDOUT, text=True, bufsize=1)`, print each line with `flush=True`. `env_record` imports torch inside the function.

- [ ] **Step 4: Run the tests and verify they pass**

Run: `uv run --with pytest pytest exp/Tab_exp/ablations/colab/tests -q`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add exp/Tab_exp/ablations/colab/colab_session.py exp/Tab_exp/ablations/colab/tests/test_colab_session.py
git commit -m "feat(colab): session helpers for running an arm on Colab"
```

---

### Task 3: `make_notebooks.py` and the generated notebooks

**Files:**
- Create: `exp/Tab_exp/ablations/colab/make_notebooks.py`
- Create (generated, committed): `exp/Tab_exp/ablations/colab/notebooks/<run folder>.ipynb` × 12
- Test: `exp/Tab_exp/ablations/colab/tests/test_make_notebooks.py`

**Interfaces:**
- Consumes: `naming.ABLATIONS_DIR`, `naming.run_folder_name`; the notebook calls the Task 2 functions by those exact names.
- Produces:
  - `PINS: list[str]`, `ARM_DEFAULTS: dict[str, dict]`, `EXCLUDED_ARMS = {"01_baseline_all_features"}`
  - `discover_arms(ablations_dir: Path = ABLATIONS_DIR) -> list[str]` — sorted posix paths relative to `ablations_dir` of every `run.py` (depth 1 and `followups/*`) whose text contains `from common.runner import main`, minus `EXCLUDED_ARMS`.
  - `build_notebook(arm_rel: str, description: str) -> dict` — nbformat 4.4 JSON; `metadata` has `kernelspec` (python3), `accelerator: "GPU"`, `colab: {"provenance": []}`.
  - `main(argv: list[str] | None = None) -> int` — writes all notebooks; `--check` writes nothing and returns 1 if any file on disk differs from what would be generated (or is missing or orphaned).

Notebook cells, in order (all code cells are plain Python, no `!` magics, so they compile):
1. Markdown: arm path, the arm's `experiment.description` from its `config.yaml`, one-time Drive setup (upload the two data files to `MyDrive/aeolus/data/`), "Runtime → Change runtime type → GPU", "Run all".
2. Parameters (defaults from Global Constraints, `ARM = "exp/Tab_exp/ablations/<arm_rel>"`, `DRIVE_ROOT`).
3. Install: record `importlib.metadata.version("numpy")`, `pip install -q *PINS`, re-read it in a fresh subprocess; if it changed, print "Restart the session (Runtime → Restart session), then Run all again" and `raise SystemExit`.
4. Drive + clone: `drive.mount("/content/drive")`; token from `google.colab.userdata.get("GH_TOKEN")` if it exists (missing secret → no token); remove any old `/content/Delay-data`; `git clone` with env `GIT_TERMINAL_PROMPT=0`, then `git checkout REPO_REF`, then `git remote set-url origin REPO_URL` (token-free). Never print the URL with the token; on failure print "clone failed: repo private? add a GH_TOKEN secret".
5. Prepare: `sys.path.insert(0, f"{REPO}/exp/Tab_exp/ablations/colab")`, `import colab_session as cs`, `cs.copy_data(...)`, `cs.prepare_run_folder(...)`, print actions; `SESSION_START = time.strftime(...)`.
6. Run: for each seed, `cmd = cs.build_command(...)`, `rc = cs.run_streamed(cmd)`, `cs.copy_side_files(...)`, `cs.append_jsonl(run_dir/"colab_env.jsonl", cs.env_record(REPO, cmd, rc))`; stop at the first non-zero `rc`.
7. Summary: `cs.rows_since(run_dir/"results.csv", SESSION_START)`.
8. Markdown + code: "When done: flush Drive" → `drive.flush_and_unmount()`.

- [ ] **Step 1: Write the failing tests**

- `test_discover_arms`: equals `["01b_baseline_matched_training", "02_shap_only", "02b_shap_top5", "03_shap_plus_huim", "04_huim_only", "06_1_llm_top5_datafree", "06_2_llm_top5_datainformed", "06_llm_top10", "07_random_subset", "08_all_plus_huim", "followups/09_encoding_swap", "followups/10_catboost_check"]`.
- `test_notebook_shape`: for every arm, `nbformat == 4`, `metadata["accelerator"] == "GPU"`, every code cell's source `compile()`s, the parameter cell contains `ARM = "exp/Tab_exp/ablations/<arm_rel>"`.
- `test_catboost_defaults`: the parameter cell for `followups/10_catboost_check` contains `MODELS = "LightGBM,XGBoost,CatBoost"`; for `03_shap_plus_huim` it contains `MODELS = "MLP,AutoInt,ResNet,FTTransformer"`.
- `test_clone_cell_safe` (Review Focus 5): the clone cell's source contains `GIT_TERMINAL_PROMPT`, `remote", "set-url` (or the equivalent arg list) and `GH_TOKEN`, and contains no `print(` whose argument includes the token variable.
- `test_cells_use_session_api`: the notebook source references `copy_data`, `prepare_run_folder`, `build_command`, `run_streamed`, `copy_side_files`, `env_record`, `append_jsonl` and `rows_since`, and each name exists in `colab_session`.
- `test_check_mode`: after `main([])` into a `tmp_path` output dir (add an `--out DIR` option), `main(["--check", "--out", DIR])` returns 0; after editing one notebook it returns 1.

- [ ] **Step 2: Run the tests and verify they fail**

Run: `uv run --with pytest pytest exp/Tab_exp/ablations/colab/tests/test_make_notebooks.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'make_notebooks'`.

- [ ] **Step 3: Implement `make_notebooks.py`**

Write JSON with `json.dumps(nb, indent=1, ensure_ascii=False) + "\n"` so regeneration is byte-stable. Cell sources are stored as lists of lines.

- [ ] **Step 4: Run the tests and verify they pass**

Run: `uv run --with pytest pytest exp/Tab_exp/ablations/colab/tests -q`
Expected: all tests pass.

- [ ] **Step 5: Generate the notebooks and check them**

Run: `uv run python exp/Tab_exp/ablations/colab/make_notebooks.py && uv run python exp/Tab_exp/ablations/colab/make_notebooks.py --check`
Expected: 12 files in `colab/notebooks/`; the `--check` run exits 0.

- [ ] **Step 6: Commit**

```bash
git add exp/Tab_exp/ablations/colab/make_notebooks.py exp/Tab_exp/ablations/colab/notebooks exp/Tab_exp/ablations/colab/tests/test_make_notebooks.py
git commit -m "feat(colab): generate one Colab notebook per runner arm"
```

---

### Task 4: Docs, and the Colab smoke test handed to the user

**Files:**
- Create: `exp/Tab_exp/ablations/colab/README.md`
- Modify: `exp/Tab_exp/ablations/README.md` (one short "Running on Colab" pointer)
- Modify: `.claude/rules/setup-and-commands.md` (the three commands under the ablation block)
- Modify: `.claude/rules/architecture.md` (one bullet for `colab/` under `ablations/`)

- [ ] **Step 1: Write `colab/README.md`**

Sections: one-time Drive setup (folder layout from Global Constraints; Drive for desktop path, e.g. `G:/My Drive/aeolus/runs`); running a notebook (upload, GPU runtime, edit parameters, Run all, restart once if told); after a disconnect (re-run, finished models are skipped); merging (`uv run python exp/Tab_exp/ablations/colab/colab_merge.py "G:/My Drive/aeolus/runs"` then `--apply`, then `aggregate.py`); rules (one session per arm; merge only after the session finished and Drive synced; existing results are not rerun on Colab, per the spec); regenerating notebooks after adding an arm (`make_notebooks.py`, `--check`).

- [ ] **Step 2: Update the three docs**

- [ ] **Step 3: Run the full checks**

Run: `uv run --with pytest pytest exp/Tab_exp/ablations/colab/tests -q && uv run python exp/Tab_exp/ablations/colab/make_notebooks.py --check && uv run python exp/Tab_exp/ablations/common/check_configs.py`
Expected: tests pass, `--check` exits 0, `check_configs.py` output unchanged from `main`.

- [ ] **Step 4: Commit**

```bash
git add exp/Tab_exp/ablations/colab/README.md exp/Tab_exp/ablations/README.md .claude/rules/setup-and-commands.md .claude/rules/architecture.md
git commit -m "docs(colab): how to run an arm on Colab and merge the results"
```

- [ ] **Step 5: Hand the smoke test to the user (cannot run locally)**

Push the branch first (ask the user). Then the user runs, on Colab:
1. Upload `colab/notebooks/03_shap_plus_huim.ipynb`, GPU runtime.
2. Set `REPO_REF = "colab-notebooks"`, `MODELS = "MLP"`, `DRIVE_ROOT = "/content/drive/MyDrive/aeolus_smoke"`, `EXTRA_SET = ["training.n_iter=1", "training.max_epochs=1"]`, `REUSE_PARAMS = False`, `SEEDS = [99]`.
3. Run all. Expected: one new MLP row printed in the summary cell; `aeolus_smoke/runs/03_shap_plus_huim/` holds `results.csv`, `predictions/`, `colab_env.jsonl`.
4. Locally: `uv run python exp/Tab_exp/ablations/colab/colab_merge.py "G:/My Drive/aeolus_smoke/runs"` (dry run). Expected: `03_shap_plus_huim: 1 row to add`. Do **not** `--apply` the smoke run.
