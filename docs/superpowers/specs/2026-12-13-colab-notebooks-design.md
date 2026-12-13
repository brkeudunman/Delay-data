# Colab notebooks for the ablation arms — design (short)

Date: 2026-12-13 · Size: small project (~2–3 h build + one Colab smoke test)

## Intent

Run any ablation arm on a Colab GPU from one uploaded `.ipynb`, independent of the other
arms, and get its results back into the repo without hand-editing CSVs. The shared runner
stays the single source of training code, so Colab rows are comparable with local rows.

Decided (user, 2026-12-13): existing ablation results are **not** rerun on Colab. Colab is
for new runs (new arms, seeds, targets or settings), so no existing cell mixes local and
Colab hardware. `colab_runs.jsonl` still records which rows came from Colab.

## Goals

- One notebook per runner arm: `01b, 02, 02b, 03, 04, 06, 06_1, 06_2, 07, 08`,
  `followups/09, followups/10` (12 notebooks).
- Data in through Google Drive; results out through Google Drive for desktop plus a merge script.
- A Colab disconnect loses at most the model in progress; rerunning the notebook resumes.

## Non-goals

- No copy of the runner code into notebooks (approach A, dropped).
- No notebook for `01_baseline_all_features` (legacy overrides, not comparable) or
  `05_baseline_100_data` (Ollama LLM scoring, no GPU training).
- No change to runner behaviour, `results.csv` columns or `aggregate.py`.
- GBDTs are not in the default model list (Colab has 2 vCPUs; they stay local), but can be selected.

## Anti-goals (failure even if it "works")

- A merge that overwrites or duplicates an existing result row.
- Colab results that differ from a local run for any reason other than hardware/library build.
- Tokens or secrets stored in a notebook or in the repo.

## Constraints

- The runner runs in a Python 3.12 venv built with `uv sync --locked` from the repo's
  `uv.lock`: every library version equals the local runs (`pretab_patch` / `mambular_patch`
  patch mambular/pretab internals). Changed 2026-12-13 after the first Colab test: the
  original plan pip-installed `mambular==1.5.1` etc. into Colab's own Python and kept its
  torch/numpy, but Colab's Python is 3.13, where pip refuses mambular (Requires-Python
  `<=3.13`) and its numpy `<=1.26.4` has no wheels. The versions used are recorded per run.
- Colab free RAM is ~12.7 GB; an FT-Transformer search on HUIM features peaks at 6–8 GB.
- One Colab session per arm at a time: the runner's `.running__*` PID markers mean
  nothing across machines.
- Merge only after the Colab session has finished and Drive for desktop has synced.

## Approaches

| Decision | Considered | Picked | Why |
|---|---|---|---|
| Notebook independence | A: runner inlined per notebook (generated) · B: notebook clones the repo and calls the shared runner | **B** (user) | A duplicates 1,334 lines × 12; a fix in one copy misses the others and breaks the "arms differ only in features" check |
| Data in | Kaggle download per session · Drive upload once | **Drive** (user) | Kaggle needs a token in Colab and its file may not match the local CSV row for row |
| Results out | git push from Colab · Drive + local merge script | **Drive for desktop + merge** (user) | git push needs a write token and cannot carry `predictions/*.npy` (gitignored), which `paired_test.py` needs |

## Design

Files, all new, in `exp/Tab_exp/ablations/colab/`:

- `make_notebooks.py` — generates `notebooks/<arm>.ipynb` from one template, so the
  notebooks differ only in the arm path and default parameters. Arms are discovered (every
  `run.py` that calls `common.runner.main`, minus `01_baseline_all_features`), so a new arm
  gets its notebook by rerunning the script.
- `colab_merge.py <runs_dir> [--arm ARM] [--apply]` — dry run by default.
- `README.md` — one-time Drive setup, how to run a notebook, how to merge.

Notebook cells:

1. **Parameters**: `SEEDS` (default `[42]`), `TARGET` (`abs`), `MODELS`
   (`MLP,AutoInt,ResNet,FTTransformer`), `PHASE2_FRAC` (`0.1`), `REUSE_PARAMS` (`True`),
   `EXTRA_SET` (list of `key=value`, e.g. extraction dir or random-subset seed),
   `REPO_REF` (branch or commit, default `main`), `DRIVE_ROOT` (`MyDrive/aeolus`).
2. **Mount Drive, clone the fork** at `REPO_REF` (uses Colab secret `GH_TOKEN` if set, for a private repo).
3. **Install**: `uv sync --locked` in the clone (Python from `.python-version`); print the
   venv's Python, torch version and GPU.
4. **Data**: copy `DRIVE_ROOT/data/Flight_tab_2020.csv` + `data_info_2020.yaml` to `/content/data`.
5. **Run folder** `DRIVE_ROOT/runs/<arm>/`: on first use seed it with the repo's
   `results.csv` and `best_params.json` (finished rows are skipped, `--reuse-params`
   works); delete stale `.running__*` and `*.lock` files.
6. **Run**: per seed, `python <arm>/run.py --seed S --target ... --models ...
   --out-dir <run folder> --set paths.data_dir=/content/data [--set ...] [--reuse-params]`
   as a subprocess, output streamed. `test_hash` against the committed `test_hashes.json`
   stops the run if the Drive CSV differs from the local one.
7. **Record**: append to `<run folder>/colab_env.jsonl` (GPU, Python, torch/numpy/mambular versions of the venv,
   repo commit, timestamp, command); copy `test_hashes.json`, `_ytest/*.npy` (test labels
   `paired_test.py` reads) and (arm 07) `subsets.json` into the run folder; show the rows
   added in this session.

`colab_merge.py`, per arm folder under `<runs_dir>` (e.g. `G:\My Drive\aeolus\runs`):

- `results.csv`: append rows whose key `(model, seed, target, phase2_frac, extraction)`
  is not in the repo's file. Same key with different numbers → keep the repo row, report it.
- `best_params.json`: add new entries; same key, different content → keep repo, report.
- `predictions/*.npy`: copy files the repo does not have.
- `test_hashes.json`, `subsets.json`: add new keys; a conflicting hash is an error.
- `_ytest/*.npy`: copy files the repo does not have into `ablations/_ytest/`.
- `colab_env.jsonl` → appended to `<arm>/colab_runs.jsonl` (committed), so it stays
  known which rows came from Colab and on what hardware.
- Prints a per-arm summary; writes only with `--apply`.

## Verification

- Locally: `make_notebooks.py` output opens and every notebook's run cell resolves to an
  existing arm; `colab_merge.py` dry-run and `--apply` on a synthetic runs folder
  (new rows, duplicate rows, conflicting row, new prediction file).
- On Colab (user): one notebook with `MODELS=MLP`, `EXTRA_SET=[training.n_iter=1,
  training.max_epochs=1]` into a scratch `DRIVE_ROOT`, then a dry-run merge of that folder.

## Left to the builder

- How the template is stored (nbformat in code vs a JSON template file).
- Exact cell text and progress output.
- Whether the Drive-mounted lock files work; if not, run into `/content/runs/<arm>` and
  copy to Drive after each seed (loses at most one seed on disconnect instead of one model).
