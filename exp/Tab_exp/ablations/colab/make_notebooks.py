"""
make_notebooks.py — write one Colab notebook per shared-runner ablation arm into
colab/notebooks/<run folder>.ipynb. All notebooks come from the template below and differ
only in the arm and its default parameters; the logic they run lives in colab_session.py.

    uv run python exp/Tab_exp/ablations/colab/make_notebooks.py           # (re)write all
    uv run python exp/Tab_exp/ablations/colab/make_notebooks.py --check   # exit 1 if out of date

Arms are discovered: every <group>/<arm>/run.py (groups: common/layout.py) that calls the shared
runner, except EXCLUDED_ARMS. A new arm gets its notebook by rerunning this script.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from naming import ABLATIONS_DIR, run_folder_name

sys.path.insert(0, str(ABLATIONS_DIR))
from common.layout import ARM_GROUPS  # noqa: E402  (stdlib only)

NOTEBOOK_DIR = Path(__file__).resolve().parent / "notebooks"
EXCLUDED_ARMS = {"baseline/01_baseline_all_features",  # legacy training overrides, not comparable
                 "shap/13_tabpfn_shap"}  # own notebook (shap/13_tabpfn_shap/colab_tabpfn_shap.ipynb): ranks on Colab first
RUNNER_IMPORT = "from common.runner import main"
REPO_URL = "https://github.com/brkeudunman/Delay-data.git"
DEFAULT_MODELS = "MLP,AutoInt,ResNet,FTTransformer"
ARM_DEFAULTS = {"shap/10_catboost_check": {"MODELS": "LightGBM,XGBoost,CatBoost"}}


def discover_arms(ablations_dir: Path = ABLATIONS_DIR) -> list[str]:
    runs = [r for g in ARM_GROUPS for r in ablations_dir.glob(f"{g}/*/run.py")]
    arms = {r.parent.relative_to(ablations_dir).as_posix() for r in runs
            if RUNNER_IMPORT in r.read_text(encoding="utf-8")}
    return sorted(arms - EXCLUDED_ARMS)


def _description(arm_rel: str) -> str:
    cfg = yaml.safe_load((ABLATIONS_DIR / arm_rel / "config.yaml").read_text(encoding="utf-8"))
    return str(cfg.get("experiment", {}).get("description", "")).strip()


# ── cells ─────────────────────────────────────────────────────────────────────
def _intro(arm_rel: str, description: str) -> str:
    quoted = "\n".join("> " + ln for ln in description.splitlines()) if description else ""
    return f"""# Ablation arm `{arm_rel}` on Colab

{quoted}

**Once, before the first run:** upload `Flight_tab_2020.csv` and `data_info_2020.yaml` to
`MyDrive/aeolus/data/` in Google Drive. If the GitHub repo is private, add a Colab secret
`GH_TOKEN` (key icon in the left bar) holding a token with read access, and let this notebook use it.

**Each run:**
1. Runtime → Change runtime type → GPU.
2. Edit the parameters cell below, then Runtime → Run all.

The install cell builds a Python 3.12 environment from the repo's `uv.lock` (a few minutes the
first time in a session): the runner gets the same library versions as local runs.

Results go to `MyDrive/aeolus/runs/{run_folder_name(arm_rel)}/`. Each finished model is saved
right away: after a disconnect, Run all again and finished models are skipped. Run one Colab
session per arm at a time. On your PC, merge with `colab_merge.py`
(see `exp/Tab_exp/ablations/colab/README.md`)."""


def _params(arm_rel: str) -> str:
    models = ARM_DEFAULTS.get(arm_rel, {}).get("MODELS", DEFAULT_MODELS)
    q = json.dumps
    return f"""# 1. Parameters: edit, then Runtime > Run all
ARM = {q("exp/Tab_exp/ablations/" + arm_rel)}  # this notebook's arm: leave as is
SEEDS = [42]            # e.g. [42, 43, 44]
TARGET = "abs"          # abs | late | 3class
MODELS = {q(models)}  # any of MLP,AutoInt,ResNet,FTTransformer,LightGBM,XGBoost,CatBoost
PHASE2_FRAC = 0.1       # share of the train split for the final fit; 1.0 = all of it
REUSE_PARAMS = True     # reuse Phase-1 params from best_params.json when they match
EXTRA_SET = []          # runner overrides without "--set", e.g. ["features.top_n=5"]
REPO_URL = {q(REPO_URL)}
REPO_REF = "main"       # branch, tag or commit to run
DRIVE_ROOT = "/content/drive/MyDrive/aeolus"  # data/ (input) and runs/ (results)
REPO_DIR = "/content/Delay-data"
DATA_DIR = "/content/data"  # local copy of the data: faster to read than Drive"""


CLONE = """# 2. Mount Drive and clone the repo
import os, shutil, stat, subprocess, sys
from google.colab import drive
drive.mount("/content/drive")
try:
    from google.colab import userdata
    _token = userdata.get("GH_TOKEN")
except Exception:  # no secret, or no access granted: clone without a token
    _token = None
_url = REPO_URL.replace("https://", f"https://x-access-token:{_token}@", 1) if _token else REPO_URL
def _force_remove(func, path, _exc):  # git's pack files are read-only; Windows refuses to delete them
    os.chmod(path, stat.S_IWRITE)
    func(path)

if os.path.exists(REPO_DIR):  # fresh clone on every Run all
    shutil.rmtree(REPO_DIR, **({"onexc": _force_remove} if sys.version_info >= (3, 12) else {"onerror": _force_remove}))
_clone = subprocess.run(["git", "-c", "credential.helper=", "clone", "-q", _url, REPO_DIR],
                        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, capture_output=True, text=True)
if _clone.returncode != 0:
    _err = _clone.stderr.replace(_token, "***") if _token else _clone.stderr
    raise SystemExit(f"clone failed: {_err.strip()}\\nIf the repo is private, add a Colab secret GH_TOKEN "
                     "with read access and let this notebook use it.")
subprocess.run(["git", "-C", REPO_DIR, "remote", "set-url", "origin", REPO_URL], check=True)  # drop the token
subprocess.run(["git", "-C", REPO_DIR, "checkout", "-q", REPO_REF], check=True)
print("repo:", subprocess.run(["git", "-C", REPO_DIR, "log", "-1", "--format=%h %s"],
                              capture_output=True, text=True).stdout.strip())"""

INSTALL = """# 3. Install: Python 3.12 + the repo's uv.lock, in REPO_DIR/.venv (Colab's own Python is not used)
import sys
from pathlib import Path
sys.path.insert(0, f"{REPO_DIR}/exp/Tab_exp/ablations/colab")
for _m in ("colab_session", "naming"):
    sys.modules.pop(_m, None)  # a fresh clone may have changed them
import colab_session as cs
print("installing from uv.lock (a few minutes the first time in a session) ...", flush=True)
VENV_PY = cs.install_env(Path(REPO_DIR))
_info = cs.venv_info(VENV_PY)
print(f"python {_info['python']}, torch {_info['versions']['torch']}, GPU: {_info['gpu']}")
if _info["gpu"] == "cpu":
    print("WARNING: torch sees no GPU. Runtime > Change runtime type > GPU (the deep models need it).")"""

PREPARE = """# 4. Copy the data and prepare the Drive run folder
import time
from naming import run_folder_name
ARM_DIR = Path(REPO_DIR) / ARM
RUN_DIR = Path(DRIVE_ROOT) / "runs" / run_folder_name(Path(ARM).relative_to("exp/Tab_exp/ablations").as_posix())
cs.copy_data(Path(DRIVE_ROOT) / "data", Path(DATA_DIR))
for _action in cs.prepare_run_folder(RUN_DIR, ARM_DIR):
    print(_action)
print("run folder:", RUN_DIR)
SESSION_START = time.strftime("%Y-%m-%d %H:%M:%S")"""

RUN = """# 5. Run the arm, one seed at a time (runner output streams below)
cs.require_drive(Path(DRIVE_ROOT))  # stops if Drive was unmounted (e.g. by the last cell)
for seed in SEEDS:
    cmd = cs.build_command(ARM_DIR, RUN_DIR, Path(DATA_DIR), seed=seed, target=TARGET, models=MODELS,
                           phase2_frac=PHASE2_FRAC, reuse_params=REUSE_PARAMS, extra_set=EXTRA_SET,
                           python=VENV_PY)
    print("\\n$", " ".join(cmd[1:]), flush=True)
    rc = cs.run_streamed(cmd)
    cs.copy_side_files(ARM_DIR, RUN_DIR)
    cs.append_jsonl(RUN_DIR / "colab_env.jsonl", cs.env_record(Path(REPO_DIR), cmd, rc))
    if rc != 0:
        raise SystemExit(f"seed {seed} failed (exit {rc}): see the output above. Finished models are saved.")"""

SUMMARY = """# 6. Rows added in this session
print(cs.rows_since(RUN_DIR / "results.csv", SESSION_START).to_string(index=False))"""

FLUSH = """# 7. When you are done: write everything to Drive before the session ends
drive.flush_and_unmount()
print("Drive flushed. Merge on your PC with colab_merge.py (exp/Tab_exp/ablations/colab/README.md).")"""


def _cell(kind: str, src: str) -> dict:
    lines = src.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def build_notebook(arm_rel: str, description: str) -> dict:
    cells = [_cell("markdown", _intro(arm_rel, description))]
    cells += [_cell("code", s) for s in (_params(arm_rel), CLONE, INSTALL, PREPARE, RUN, SUMMARY, FLUSH)]
    return {"cells": cells,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Write one Colab notebook per runner arm.")
    p.add_argument("--check", action="store_true", help="write nothing; exit 1 if any notebook is out of date")
    p.add_argument("--out", default=str(NOTEBOOK_DIR), help="output folder (default: colab/notebooks)")
    a = p.parse_args(argv)
    out = Path(a.out)
    wanted = {run_folder_name(arm) + ".ipynb": build_notebook(arm, _description(arm)) for arm in discover_arms()}
    existing = {f.name for f in out.glob("*.ipynb")} if out.is_dir() else set()

    if a.check:  # compare parsed JSON, so a CRLF checkout is not "out of date"
        stale = [n for n, nb in wanted.items()
                 if n not in existing or json.loads((out / n).read_text(encoding="utf-8")) != nb]
        stale += sorted(existing - set(wanted))
        for n in stale:
            print(f"out of date: {n}")
        if stale:
            print("regenerate: uv run python exp/Tab_exp/ablations/colab/make_notebooks.py")
        return 1 if stale else 0

    out.mkdir(parents=True, exist_ok=True)
    for name, nb in wanted.items():
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    for name in sorted(existing - set(wanted)):
        (out / name).unlink()
        print(f"removed {name} (no such arm)")
    print(f"{len(wanted)} notebooks -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
