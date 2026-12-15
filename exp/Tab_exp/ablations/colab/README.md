# Running an ablation arm on Colab

Every arm that uses the shared runner has its own notebook in [`notebooks/`](notebooks/).
Upload one to Colab and run it on a GPU. The notebook clones this repo, runs the arm through
the same runner as a local run (`common/runner.py`), and writes the results to Google Drive.
Back on the PC, `colab_merge.py` copies the new results into the repo.

Existing results are **not** rerun on Colab: Colab is for new runs (new arms, seeds,
targets or settings), so no result mixes local and Colab hardware. Every Colab run is
logged in `<arm>/colab_runs.jsonl` (GPU, library versions, commit, command).

Design: [`docs/superpowers/specs/2026-12-13-colab-notebooks-design.md`](../../../../docs/superpowers/specs/2026-12-13-colab-notebooks-design.md).

## Once: Google Drive

```
MyDrive/aeolus/
├── data/
│   ├── Flight_tab_2020.csv      # from Datasets/Aeolus/Flight_Tab/Tab/ (525 MB)
│   └── data_info_2020.yaml
└── runs/                        # created by the notebooks, one folder per arm
```

With Google Drive for desktop, `MyDrive/aeolus/runs` appears on the PC, e.g. as
`G:/My Drive/aeolus/runs`.

If the GitHub repo is private: create a GitHub token with read access to it, add it in
Colab as the secret `GH_TOKEN` (key icon in the left bar), and let the notebook use it.
The token never appears in the notebook, the output, or the cloned repo's remote.

## Run an arm

1. Open [colab.research.google.com](https://colab.research.google.com) → Upload → the arm's notebook, e.g. `notebooks/huim__03_shap_plus_huim.ipynb`.
2. Runtime → Change runtime type → GPU.
3. Edit the parameters cell: `SEEDS`, `TARGET`, `MODELS`, `PHASE2_FRAC`, `REUSE_PARAMS`,
   `EXTRA_SET` (runner overrides without `--set`, e.g. `["features.top_n=5", "features.subset_seed=3"]`
   for arm 07), `REPO_REF` (branch or commit).
4. Runtime → Run all. The install cell builds `REPO_DIR/.venv` from the repo's `uv.lock` with
   Python 3.12 (`.python-version`), a few minutes the first time in a session; the runner runs
   there, with the same library versions as local runs. Colab's own Python (3.13) cannot install
   mambular 1.5.1 (it allows Python `<=3.13`, read by pip as 3.13.0 only, and numpy `<=1.26.4`,
   which has no 3.13 wheels).
5. When it is done, run the last cell (flushes and unmounts Drive). To run more seeds after
   that, Run all again: the run cell refuses to start while Drive is unmounted.

Each finished model is written to `MyDrive/aeolus/runs/<arm>/` right away. After a
disconnect, Run all again: finished models are skipped and the run folder is never reset
from the repo. Run **one Colab session per arm** at a time (the runner's in-progress markers
do not work across machines).

GBDTs (LightGBM, XGBoost, CatBoost) are not in the default `MODELS`: Colab gives two CPU
cores, so they are faster on the PC. Arm `shap/10_catboost_check` is GBDT-only and
defaults to them.

## Merge the results on the PC

Merge only after the Colab session has finished and Drive for desktop has synced.

```bash
uv run python exp/Tab_exp/ablations/colab/colab_merge.py "G:/My Drive/aeolus/runs"           # dry run
uv run python exp/Tab_exp/ablations/colab/colab_merge.py "G:/My Drive/aeolus/runs" --apply   # write
#   --arm huim/03_shap_plus_huim   (or followups/09_encoding_swap) to merge one arm only
uv run python exp/Tab_exp/ablations/aggregate.py
```

The merge only adds: result rows with a new `(model, seed, target, phase2_frac,
extraction)`, new `best_params.json` entries, missing `predictions/*.npy` and `_ytest/*.npy`
files, new `subsets.json` / `test_hashes.json` entries and new `colab_runs.jsonl` lines.
Merging the same folder twice changes nothing. A row or entry whose key exists with
different values is reported and the repo's copy kept (metrics are compared as numbers, so
the last-digit float drift of the runner's CSV rewrite is not a conflict). A different
`test_hash` (the Drive CSV is not the local CSV) stops the merge before anything is written.
The merge takes the runner's own lock files on `results.csv`, `best_params.json` and
`subsets.json`, so local runs can keep going; if one holds a lock for over a minute, that arm
is skipped and the exit code is 1 (merge again later).

## Files

| file | role |
|---|---|
| `make_notebooks.py` | writes `notebooks/<arm>.ipynb` for every runner arm (`--check`: exit 1 if out of date) |
| `colab_session.py` | what the notebook runs after cloning: data copy, run folder, runner command, env log |
| `colab_merge.py` | merges Drive run folders into the repo (dry run unless `--apply`) |
| `naming.py` | arm path ↔ run folder name (`followups/09_encoding_swap` ↔ `followups__09_encoding_swap`) |
| `tests/` | `uv run --with pytest pytest exp/Tab_exp/ablations/colab/tests -q` |

After adding an arm (or changing the template), regenerate the notebooks:

```bash
uv run python exp/Tab_exp/ablations/colab/make_notebooks.py
```
