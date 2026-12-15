import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd

import make_notebooks as mk
from uvproject import write_locked_project

COLAB_DIR = Path(__file__).resolve().parents[1]
ARMS = ["baseline/01b_baseline_matched_training", "baseline/07_random_subset", "followups/09_encoding_swap",
        "fusion/12_shap_llm_fusion", "huim/03_shap_plus_huim", "huim/04_huim_only", "huim/08_all_plus_huim",
        "llm/06_1_llm_top5_datafree", "llm/06_2_llm_top5_datainformed", "llm/06_llm_top10",
        "shap/02_shap_only", "shap/02b_shap_top5", "shap/10_catboost_check", "shap/11_xgb_shap_top10"]


# ── test utilities ────────────────────────────────────────────────────────────
def code_cells(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def params(nb: dict) -> dict:
    ns: dict = {}
    exec(code_cells(nb)[0], ns)
    return ns


# Fake runner: one results row per call; exits 1 for seed 43 (failure path).
FAKE_RUN = textwrap.dedent("""
    import argparse, csv, sys, time
    from pathlib import Path
    p = argparse.ArgumentParser()
    for a in ("--seed", "--target", "--models", "--out-dir"):
        p.add_argument(a)
    p.add_argument("--set", action="append")
    p.add_argument("--reuse-params", action="store_true")
    a = p.parse_args()
    print("fake runner", a.seed, a.set)
    if a.seed == "43":
        sys.exit(1)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)  # like runner.py: out_dir.mkdir(parents=True)
    out = Path(a.out_dir) / "results.csv"
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "seed", "target", "phase2_frac", "extraction", "auc", "timestamp"])
        w.writerow([a.models, a.seed, a.target, 0.1, "x", 0.6, time.strftime("%Y-%m-%d %H:%M:%S")])
""")

# Runs the notebook's code cells in order with google.colab faked (the install cell runs uv for real).
DRIVER = textwrap.dedent("""
    import json, os, sys, types
    cfg = json.load(open(sys.argv[1]))
    def _unmount():
        print("FLUSHED")
        if cfg.get("rerun_after_unmount"):  # Drive disappears from the VM, like a real unmount
            os.rename(cfg["overrides"]["DRIVE_ROOT"], cfg["overrides"]["DRIVE_ROOT"] + "_unmounted")
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda p: print("MOUNT", p), flush_and_unmount=_unmount)
    def _get(key):
        if cfg["token"] is None:
            raise KeyError(key)
        return cfg["token"]
    colab.userdata = types.SimpleNamespace(get=_get)
    sys.modules["google"] = types.ModuleType("google")
    sys.modules["google.colab"] = colab
    ns = {}
    for i, src in enumerate(cfg["cells"]):
        exec(src, ns)
        if i == 0:
            ns.update(cfg["overrides"])
    if cfg.get("rerun_after_unmount"):  # user edits SEEDS and reruns only the run cell
        ns["SEEDS"] = [44]
        exec(next(s for s in cfg["cells"] if s.startswith("# 5.")), ns)
""")


def git(*args, cwd):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                   capture_output=True)


def fake_repo(tmp_path: Path) -> Path:
    """A git repo with the real colab helpers, a fake huim/03_shap_plus_huim/run.py and a tiny uv.lock."""
    repo = write_locked_project(tmp_path / "origin")
    abl = repo / "exp" / "Tab_exp" / "ablations"
    (abl / "colab").mkdir(parents=True)
    for f in ("colab_session.py", "naming.py"):
        shutil.copy2(COLAB_DIR / f, abl / "colab" / f)
    (abl / "huim/03_shap_plus_huim").mkdir(parents=True)
    (abl / "huim/03_shap_plus_huim" / "run.py").write_text(FAKE_RUN)
    (abl / "test_hashes.json").write_text('{"k": {"test_hash": "h"}}')
    git("init", "-q", "-b", "main", cwd=repo)
    git("add", "-A", cwd=repo)
    git("commit", "-q", "-m", "init", cwd=repo)
    return repo


def run_notebook(tmp_path: Path, nb: dict, overrides: dict, token=None,
                 rerun_after_unmount=False) -> subprocess.CompletedProcess:
    cfg_file, driver = tmp_path / "cfg.json", tmp_path / "driver.py"
    cfg_file.write_text(json.dumps({"cells": code_cells(nb), "overrides": overrides, "token": token,
                                    "rerun_after_unmount": rerun_after_unmount}))
    driver.write_text(DRIVER)
    return subprocess.run([sys.executable, str(driver), str(cfg_file)], capture_output=True, text=True,
                          cwd=tmp_path)


def drive_with_data(tmp_path: Path) -> Path:
    drive = tmp_path / "drive"
    (drive / "data").mkdir(parents=True)
    (drive / "data" / "Flight_tab_2020.csv").write_text("a,b\n1,2\n")
    (drive / "data" / "data_info_2020.yaml").write_text("columns_info: {}\n")
    return drive


# ── tests ─────────────────────────────────────────────────────────────────────
def test_discover_arms():
    assert mk.discover_arms() == ARMS


def test_notebook_shape():
    for arm in ARMS:
        nb = mk.build_notebook(arm, "desc")
        assert nb["nbformat"] == 4
        assert nb["metadata"]["accelerator"] == "GPU"
        for src in code_cells(nb):
            compile(src, arm, "exec")
        assert params(nb)["ARM"] == f"exp/Tab_exp/ablations/{arm}"


def test_catboost_defaults():
    assert params(mk.build_notebook("shap/10_catboost_check", ""))["MODELS"] == "LightGBM,XGBoost,CatBoost"
    p = params(mk.build_notebook("huim/03_shap_plus_huim", ""))
    assert (p["MODELS"], p["SEEDS"], p["TARGET"], p["PHASE2_FRAC"], p["REUSE_PARAMS"], p["EXTRA_SET"]) == \
        ("MLP,AutoInt,ResNet,FTTransformer", [42], "abs", 0.1, True, [])
    assert (p["REPO_REF"], p["DRIVE_ROOT"]) == ("main", "/content/drive/MyDrive/aeolus")


def test_notebook_runs_end_to_end(tmp_path):
    repo, drive = fake_repo(tmp_path), drive_with_data(tmp_path)
    clone = tmp_path / "clone"
    nb = mk.build_notebook("huim/03_shap_plus_huim", "desc")
    proc = run_notebook(tmp_path, nb, {"REPO_URL": str(repo), "REPO_DIR": str(clone), "DRIVE_ROOT": str(drive),
                                       "DATA_DIR": str(tmp_path / "data"), "SEEDS": [42, 44],
                                       "EXTRA_SET": ["features.top_n=5"]})
    assert proc.returncode == 0, proc.stdout + proc.stderr

    run_dir = drive / "runs" / "huim__03_shap_plus_huim"
    rows = pd.read_csv(run_dir / "results.csv")
    assert rows["seed"].tolist() == [42, 44]
    env = [json.loads(ln) for ln in (run_dir / "colab_env.jsonl").read_text().splitlines()]
    assert [e["returncode"] for e in env] == [0, 0]
    assert "features.top_n=5" in env[0]["cmd"]
    assert clone / ".venv" in Path(env[0]["cmd"][0]).parents  # the runner ran in the locked venv
    assert env[0]["python"].startswith("3.12.")
    assert json.loads((run_dir / "test_hashes.json").read_text()) == {"k": {"test_hash": "h"}}
    assert (tmp_path / "data" / "Flight_tab_2020.csv").exists()
    out = proc.stdout
    assert "MOUNT" in out and "FLUSHED" in out
    assert subprocess.run(["git", "-C", str(clone), "remote", "get-url", "origin"], capture_output=True,
                          text=True).stdout.strip() == str(repo)


def test_notebook_rerun_replaces_old_clone(tmp_path):
    """Run all twice in one session: the old clone (git's read-only pack files) must be removed."""
    repo, drive = fake_repo(tmp_path), drive_with_data(tmp_path)
    nb = mk.build_notebook("huim/03_shap_plus_huim", "desc")
    overrides = {"REPO_URL": str(repo), "REPO_DIR": str(tmp_path / "clone"), "DRIVE_ROOT": str(drive),
                 "DATA_DIR": str(tmp_path / "data")}
    assert run_notebook(tmp_path, nb, overrides).returncode == 0
    second = run_notebook(tmp_path, nb, overrides)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "repo:" in second.stdout


def test_notebook_stops_at_failed_seed(tmp_path):
    repo, drive = fake_repo(tmp_path), drive_with_data(tmp_path)
    nb = mk.build_notebook("huim/03_shap_plus_huim", "desc")
    proc = run_notebook(tmp_path, nb, {"REPO_URL": str(repo), "REPO_DIR": str(tmp_path / "clone"),
                                       "DRIVE_ROOT": str(drive), "DATA_DIR": str(tmp_path / "data"),
                                       "SEEDS": [42, 43, 44]})
    assert proc.returncode != 0
    assert "seed 43" in proc.stdout + proc.stderr
    run_dir = drive / "runs" / "huim__03_shap_plus_huim"
    assert pd.read_csv(run_dir / "results.csv")["seed"].tolist() == [42]
    env = [json.loads(ln) for ln in (run_dir / "colab_env.jsonl").read_text().splitlines()]
    assert [e["returncode"] for e in env] == [0, 1]


def test_rerun_after_unmount_stops(tmp_path):
    """After the flush cell unmounted Drive, rerunning the run cell must not write to the VM disk."""
    repo, drive = fake_repo(tmp_path), drive_with_data(tmp_path)
    nb = mk.build_notebook("huim/03_shap_plus_huim", "desc")
    proc = run_notebook(tmp_path, nb, {"REPO_URL": str(repo), "REPO_DIR": str(tmp_path / "clone"),
                                       "DRIVE_ROOT": str(drive), "DATA_DIR": str(tmp_path / "data")},
                        rerun_after_unmount=True)
    assert proc.returncode != 0
    assert "not mounted" in proc.stdout + proc.stderr
    assert not drive.exists()                       # nothing recreated where Drive used to be
    rows = pd.read_csv(tmp_path / "drive_unmounted" / "runs" / "huim__03_shap_plus_huim" / "results.csv")
    assert rows["seed"].tolist() == [42]


def test_failed_clone_hides_token(tmp_path):
    nb = mk.build_notebook("huim/03_shap_plus_huim", "desc")
    proc = run_notebook(tmp_path, nb, {"REPO_URL": "https://127.0.0.1:9/nope.git",
                                       "REPO_DIR": str(tmp_path / "clone"), "DRIVE_ROOT": str(tmp_path)},
                        token="SECRET123")
    assert proc.returncode != 0
    assert "GH_TOKEN" in proc.stdout + proc.stderr
    assert "SECRET123" not in proc.stdout + proc.stderr


def test_check_mode(tmp_path):
    out = tmp_path / "notebooks"
    assert mk.main(["--out", str(out)]) == 0
    assert sorted(p.name for p in out.glob("*.ipynb")) == sorted(a.replace("/", "__") + ".ipynb" for a in ARMS)
    assert mk.main(["--check", "--out", str(out)]) == 0
    nb_file = out / "huim__03_shap_plus_huim.ipynb"
    nb_file.write_text(nb_file.read_text().replace("MLP,AutoInt", "MLP"))
    assert mk.main(["--check", "--out", str(out)]) == 1
    assert mk.main(["--out", str(out)]) == 0
    (out / "stale_arm.ipynb").write_text("{}")
    assert mk.main(["--check", "--out", str(out)]) == 1
    assert mk.main(["--out", str(out)]) == 0
    assert not (out / "stale_arm.ipynb").exists()
