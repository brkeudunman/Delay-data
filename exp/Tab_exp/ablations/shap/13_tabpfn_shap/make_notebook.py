"""
make_notebook.py — write colab_tabpfn_shap.ipynb (Part A ranking + runner arm + Part B).

The clone, install and flush cells are the ones colab/make_notebooks.py puts into every arm
notebook (imported, not copied); the other cells call colab/colab_session.py helpers in the
cloned repo, so this notebook builds the same environment and writes the runner's results to
MyDrive/aeolus/runs/shap__13_tabpfn_shap/ where colab_merge.py finds them.

    uv run python exp/Tab_exp/ablations/shap/13_tabpfn_shap/make_notebook.py           # (re)write
    uv run python exp/Tab_exp/ablations/shap/13_tabpfn_shap/make_notebook.py --check   # exit 1 if stale
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABL = HERE.parents[1]
sys.path.insert(0, str(ABL / "colab"))
from make_notebooks import CLONE, FLUSH, INSTALL, REPO_URL  # noqa: E402

ARM_REL = HERE.relative_to(ABL).as_posix()          # shap/13_tabpfn_shap
OUT = HERE / "colab_tabpfn_shap.ipynb"

INTRO = f"""# TabPFN + SHAP (`{ARM_REL}`) on Colab

**Part A.** TabPFN (a pre-trained tabular foundation model) is the model SHAP explains:
context = ≤10k stratified rows of 2020 train days 1–7, permutation SHAP of P(delay) on
1,000 rows of days 8–9 → `tabpfn_shap_ranking.csv`. The runner then trains the arm's models
(default MLP, AutoInt, ResNet, FT-Transformer) on that ranking's top-10, exactly like arm 02
(MLP-SHAP top-10) and followups/10 (CatBoost-SHAP top-10).

**Part B (optional).** TabPFN as the classifier on SHAP top-10 feature sets (MLP-SHAP from
02, and the new TabPFN-SHAP), fit on ≤10k train rows, scored on the **full** test split
(same `test_hash` as the runner). Not a like-for-like runner row: the runner trains on 10 %
or 100 % of train.

**Once, before the first run**
- Upload `Flight_tab_2020.csv` and `data_info_2020.yaml` to `MyDrive/aeolus/data/`.
- TabPFN v3 weights (the default `MODEL_VERSION`) are licence-gated: log in at
  https://ux.priorlabs.ai, accept the licence, copy your API key from
  https://ux.priorlabs.ai/account and add it as the Colab secret **`TABPFN_TOKEN`** (key icon
  in the left bar; allow this notebook to use it). The key is only put into this session's
  environment; it is never printed or written to the repo or Drive (tabpfn itself caches it
  on the VM in `~/.cache/tabpfn/`). `MODEL_VERSION = "v2"` needs no key.
- If the GitHub repo is private: Colab secret `GH_TOKEN` with read access.

**Each run:** Runtime → Change runtime type → **GPU** (T4 is enough; L4 is faster). Edit the
parameters cell, then Runtime → Run all.

**Run time (defaults; measured with TabPFN v2 on an RTX 5060 Ti, Colab scaled by ~1–3×, v3 may
be slower — see the arm README):** install a few minutes; data copy + load a few minutes per
script; Part A ranking ≈ 27 min measured → ~0.5 h on an L4, ~1–1.5 h on a T4 (`rank.py` prints
an ETA after the first 50 rows); runner as for arm 02 (four deep models, one seed); Part B
≈ 15 min measured per feature set and seed (2.5M test rows) → ~15–45 min on Colab, so
2 sets × 1 seed ≈ 0.5–1.5 h.

**Results** go to `MyDrive/aeolus/runs/{ARM_REL}/`:
- `tabpfn_shap_ranking.csv` (+ `tabpfn_shap_meta.json`, `tabpfn_shap_values.npz`): **copy
  these into `exp/Tab_exp/ablations/{ARM_REL}/` on your PC and commit them** —
  `colab_merge.py` does not merge ranking files.
- `results.csv`, `best_params.json`, `predictions/`: the runner's, merged by `colab_merge.py`.
- `tabpfn_classifier/` (Part B): `results_tabpfn.csv` + `predictions/`, not merged — copy by hand
  (see the arm README).

A finished ranking on Drive is reused on the next Run all (set `RERUN_RANKING = True` to redo
it); finished runner models and Part B rows are skipped."""

PARAMS = f"""# 1. Parameters: edit, then Runtime > Run all
ARM = {json.dumps("exp/Tab_exp/ablations/" + ARM_REL)}  # this notebook's arm: leave as is
REPO_URL = {json.dumps(REPO_URL)}
REPO_REF = "main"       # branch, tag or commit to run
MODEL_VERSION = "v3"    # TabPFN weights: v3 (default, needs TABPFN_TOKEN) | v2.6 | v2.5 | v2 (no key)
N_ESTIMATORS = 4        # TabPFN ensemble size, Part A and B (package default 8 = 2x the time)
# Part A: ranking
CONTEXT = 10_000        # TabPFN context rows (stratified, days 1-7); <= 10k stays in every version's limits
N_EXPLAIN = 1000        # explained rows (days 8-9)
BG = 50                 # SHAP background rows (sampled from the context); cost is linear in it
N_PERM = 1              # antithetic permutations per explained row (cost is linear in it)
RERUN_RANKING = False   # False: reuse the ranking already on Drive (or committed in the repo)
# Runner arm (same as the generated arm notebooks)
SEEDS = [42]            # e.g. [42, 43, 44]; also used by Part B
TARGET = "abs"          # abs | late
MODELS = "MLP,AutoInt,ResNet,FTTransformer"
PHASE2_FRAC = 0.1
REUSE_PARAMS = True
EXTRA_SET = []          # runner overrides without "--set"
RUN_RUNNER = True
# Part B: TabPFN as the classifier
RUN_PART_B = True
PART_B_FEATURE_SETS = [  # ranked Feature CSVs, relative to the repo root
    "exp/Tab_exp/shap_huim_extractions/02_2020_train/csvs/shap_feature_importance.csv",  # MLP-SHAP (02)
    "exp/Tab_exp/ablations/shap/13_tabpfn_shap/tabpfn_shap_ranking.csv",                       # TabPFN-SHAP (Part A)
]
PART_B_TOP_N = 10
PART_B_CONTEXT = 10_000
PART_B_BATCH = 50_000   # test rows per TabPFN predict call (lower it on an out-of-memory error)
DRIVE_ROOT = "/content/drive/MyDrive/aeolus"  # data/ (input) and runs/ (results)
REPO_DIR = "/content/Delay-data"
DATA_DIR = "/content/data"  # local copy of the data: faster to read than Drive"""

PREPARE = """# 4. TabPFN key, data, Drive run folder
import os, shutil, time
import pandas as pd
from naming import run_folder_name
ARM_DIR = Path(REPO_DIR) / ARM
RUN_DIR = Path(DRIVE_ROOT) / "runs" / run_folder_name(Path(ARM).relative_to("exp/Tab_exp/ablations").as_posix())
try:
    from google.colab import userdata
    _key = userdata.get("TABPFN_TOKEN")
except Exception:  # no secret, or no access granted
    _key = None
if _key:
    os.environ["TABPFN_TOKEN"] = _key  # this session's environment only (inherited by the scripts)
    print("TABPFN_TOKEN: set from the Colab secret")
elif MODEL_VERSION != "v2":
    print(f"WARNING: no Colab secret TABPFN_TOKEN: TabPFN {MODEL_VERSION} weights cannot be downloaded "
          "(rank.py / tabpfn_classify.py will stop with instructions). Add the secret or use MODEL_VERSION = 'v2'.")
del _key
os.environ["TABPFN_NO_BROWSER"] = "1"  # never wait for a browser login / key prompt
cs.copy_data(Path(DRIVE_ROOT) / "data", Path(DATA_DIR))
for _action in cs.prepare_run_folder(RUN_DIR, ARM_DIR):
    print(_action)
print("run folder:", RUN_DIR)
SESSION_START = time.strftime("%Y-%m-%d %H:%M:%S")


def run_logged(cmd):
    \"\"\"Run a script in the venv (output streams below); log it to RUN_DIR/tabpfn_env.jsonl.\"\"\"
    print("\\n$", " ".join(str(c) for c in cmd[1:]), flush=True)
    rc = cs.run_streamed([str(c) for c in cmd])
    cs.append_jsonl(RUN_DIR / "tabpfn_env.jsonl", cs.env_record(Path(REPO_DIR), [str(c) for c in cmd], rc))
    if rc != 0:
        raise SystemExit(f"{Path(str(cmd[1])).name} failed (exit {rc}): see the output above.")"""

RANK = """# 5. Part A: TabPFN-SHAP ranking -> Drive and the cloned arm folder (the runner reads it there)
cs.require_drive(Path(DRIVE_ROOT))
RANK_DRIVE = RUN_DIR / "tabpfn_shap_ranking.csv"
RANK_REPO = ARM_DIR / "tabpfn_shap_ranking.csv"
if RANK_DRIVE.exists() and not RERUN_RANKING:
    print("reusing the ranking from an earlier session:", RANK_DRIVE)
elif RANK_REPO.exists() and not RERUN_RANKING:
    for _f in ("tabpfn_shap_ranking.csv", "tabpfn_shap_meta.json", "tabpfn_shap_values.npz"):
        if (ARM_DIR / _f).exists():
            shutil.copy2(ARM_DIR / _f, RUN_DIR / _f)
    print("using the ranking committed in the repo (set RERUN_RANKING = True to recompute)")
else:
    run_logged([VENV_PY, ARM_DIR / "rank.py", "--context", CONTEXT, "--n-explain", N_EXPLAIN,
                "--bg", BG, "--n-perm", N_PERM, "--n-estimators", N_ESTIMATORS, "--model-version", MODEL_VERSION, "--target", TARGET,
                "--data-dir", DATA_DIR, "--out", RANK_DRIVE])
shutil.copy2(RANK_DRIVE, RANK_REPO)
print("\\nTabPFN-SHAP top-10:")
print(pd.read_csv(RANK_DRIVE).head(10).to_string(index=False))"""

RUN = """# 6. Runner: the arm's models on the TabPFN-SHAP top-10 (same call as the generated arm notebooks)
if RUN_RUNNER:
    cs.require_drive(Path(DRIVE_ROOT))
    for seed in SEEDS:
        cmd = cs.build_command(ARM_DIR, RUN_DIR, Path(DATA_DIR), seed=seed, target=TARGET, models=MODELS,
                               phase2_frac=PHASE2_FRAC, reuse_params=REUSE_PARAMS, extra_set=EXTRA_SET,
                               python=VENV_PY)
        print("\\n$", " ".join(cmd[1:]), flush=True)
        rc = cs.run_streamed(cmd)
        cs.copy_side_files(ARM_DIR, RUN_DIR)
        cs.append_jsonl(RUN_DIR / "colab_env.jsonl", cs.env_record(Path(REPO_DIR), cmd, rc))
        if rc != 0:
            raise SystemExit(f"seed {seed} failed (exit {rc}): see the output above. Finished models are saved.")
    print(cs.rows_since(RUN_DIR / "results.csv", SESSION_START).to_string(index=False))"""

PART_B = """# 7. Part B (optional): TabPFN as the classifier on the SHAP top-10 sets, full test split
if RUN_PART_B:
    cs.require_drive(Path(DRIVE_ROOT))
    PB_DIR = RUN_DIR / "tabpfn_classifier"
    run_logged([VENV_PY, ARM_DIR / "tabpfn_classify.py",
                "--features-from", *[Path(REPO_DIR) / p for p in PART_B_FEATURE_SETS],
                "--top-n", PART_B_TOP_N, "--context", PART_B_CONTEXT, "--batch-size", PART_B_BATCH,
                "--seed", *SEEDS, "--target", TARGET, "--n-estimators", N_ESTIMATORS, "--model-version", MODEL_VERSION,
                "--data-dir", DATA_DIR, "--out-dir", PB_DIR])
    print(pd.read_csv(PB_DIR / "results_tabpfn.csv")[["feature_set", "seed", "context", "auc", "accuracy",
                                                      "macro_f1", "test_hash", "minutes"]].to_string(index=False))"""


def _cell(kind: str, src: str) -> dict:
    lines = src.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def build() -> dict:
    cells = [_cell("markdown", INTRO)]
    cells += [_cell("code", s) for s in (PARAMS, CLONE, INSTALL, PREPARE, RANK, RUN, PART_B, FLUSH)]
    return {"cells": cells,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="write nothing; exit 1 if the notebook is stale")
    a = p.parse_args(argv)
    nb = build()
    if a.check:
        ok = OUT.exists() and json.loads(OUT.read_text(encoding="utf-8")) == nb
        print("up to date" if ok else f"out of date: {OUT.name}")
        return 0 if ok else 1
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
