import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import colab_session as cs
from uvproject import make_lock_stale, write_locked_project

COLAB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = Path(__file__).resolve().parents[5]


def test_prepare_seeds_and_clears(tmp_path):
    arm_dir, run_dir = tmp_path / "arm", tmp_path / "run"
    arm_dir.mkdir()
    (arm_dir / "results.csv").write_text("repo-results")
    (arm_dir / "best_params.json").write_text("{}")
    run_dir.mkdir()
    (run_dir / ".running__MLP__42__abs__0.1__x").write_text("123 2026-12-13")
    (run_dir / "results.csv.lock").write_text("")

    cs.prepare_run_folder(run_dir, arm_dir)

    assert (run_dir / "results.csv").read_text() == "repo-results"
    assert (run_dir / "best_params.json").read_text() == "{}"
    assert not list(run_dir.glob(".running__*"))
    assert not list(run_dir.glob("*.lock"))


def test_prepare_creates_folder_without_repo_files(tmp_path):
    arm_dir, run_dir = tmp_path / "arm", tmp_path / "runs" / "arm"
    arm_dir.mkdir()
    cs.prepare_run_folder(run_dir, arm_dir)
    assert run_dir.is_dir() and not (run_dir / "results.csv").exists()


def test_prepare_never_overwrites(tmp_path):
    arm_dir, run_dir = tmp_path / "arm", tmp_path / "run"
    arm_dir.mkdir()
    run_dir.mkdir()
    (arm_dir / "results.csv").write_text("repo")
    (arm_dir / "best_params.json").write_text('{"repo": 1}')
    (run_dir / "results.csv").write_text("drive")
    (run_dir / "best_params.json").write_text('{"drive": 1}')
    cs.prepare_run_folder(run_dir, arm_dir)
    assert (run_dir / "results.csv").read_text() == "drive"
    assert (run_dir / "best_params.json").read_text() == '{"drive": 1}'


def test_build_command(tmp_path):
    arm_dir, run_dir, data_dir = tmp_path / "arm", tmp_path / "run", tmp_path / "data"
    cmd = cs.build_command(arm_dir, run_dir, data_dir, seed=43, target="abs", models="MLP",
                           phase2_frac=1.0, reuse_params=True, extra_set=["features.top_n=5"], python="py")
    assert cmd == ["py", str(arm_dir / "run.py"), "--seed", "43", "--target", "abs", "--models", "MLP",
                   "--out-dir", str(run_dir), "--set", f"paths.data_dir={data_dir.as_posix()}",
                   "--set", "training.phase2_frac=1.0", "--set", "features.top_n=5", "--reuse-params"]
    cmd = cs.build_command(arm_dir, run_dir, data_dir, seed=42, target="late", models="MLP,ResNet",
                           phase2_frac=0.1, reuse_params=False, extra_set=[], python="py")
    assert cmd[-2:] == ["--set", "training.phase2_frac=0.1"]
    assert cmd[cmd.index("--target") + 1] == "late"


def test_build_command_int_phase2_frac(tmp_path):
    """PHASE2_FRAC = 1 must give the same key ("1.0") as local runs, or the run repeats and pairs nothing."""
    cmd = cs.build_command(tmp_path, tmp_path, tmp_path, seed=42, target="abs", models="MLP",
                           phase2_frac=1, reuse_params=False, extra_set=[], python="py")
    assert "training.phase2_frac=1.0" in cmd


def test_require_drive(tmp_path):
    with pytest.raises(SystemExit, match="not mounted"):
        cs.require_drive(tmp_path / "drive")
    (tmp_path / "drive" / "data").mkdir(parents=True)
    (tmp_path / "drive" / "data" / "Flight_tab_2020.csv").write_text("a\n")
    cs.require_drive(tmp_path / "drive")


def test_copy_side_files_keeps_previous_session(tmp_path, monkeypatch):
    """A fresh clone after a disconnect lacks the entries an earlier session wrote to Drive."""
    abl = tmp_path / "ablations"
    abl.mkdir()
    (abl / "test_hashes.json").write_text('{"abs": {"test_hash": "a"}}')
    arm_dir, run_dir = abl / "baseline/07_random_subset", tmp_path / "run"
    arm_dir.mkdir(parents=True)
    run_dir.mkdir()
    (arm_dir / "subsets.json").write_text('{"random_k5_s0": {"cat": ["A"]}}')
    (run_dir / "subsets.json").write_text('{"random_k5_s3": {"cat": ["B"]}}')
    (run_dir / "test_hashes.json").write_text('{"3class": {"test_hash": "c"}}')
    monkeypatch.setattr(cs, "ABLATIONS_DIR", abl)

    cs.copy_side_files(arm_dir, run_dir)

    assert set(json.loads((run_dir / "subsets.json").read_text())) == {"random_k5_s0", "random_k5_s3"}
    assert json.loads((run_dir / "test_hashes.json").read_text()) == {"3class": {"test_hash": "c"},
                                                                      "abs": {"test_hash": "a"}}


def test_copy_data_skips_same_size(tmp_path):
    drive, local = tmp_path / "drive", tmp_path / "local"
    drive.mkdir()
    local.mkdir()
    (drive / "Flight_tab_2020.csv").write_text("abc")
    (drive / "data_info_2020.yaml").write_text("drive-yaml")
    (local / "Flight_tab_2020.csv").write_text("xyz")          # same size: kept
    (local / "data_info_2020.yaml").write_text("old")          # other size: replaced
    assert cs.copy_data(drive, local) == local
    assert (local / "Flight_tab_2020.csv").read_text() == "xyz"
    assert (local / "data_info_2020.yaml").read_text() == "drive-yaml"


def test_copy_data_missing_raises(tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    (drive / "data_info_2020.yaml").write_text("y")
    with pytest.raises(FileNotFoundError, match="Flight_tab_2020.csv"):
        cs.copy_data(drive, tmp_path / "local")


def test_copy_side_files(tmp_path, monkeypatch):
    abl = tmp_path / "ablations"
    (abl / "_ytest").mkdir(parents=True)
    (abl / "test_hashes.json").write_text('{"k": 1}')
    np.save(abl / "_ytest" / "abs__h.npy", np.zeros(2, dtype=np.int8))
    arm_dir, run_dir = abl / "baseline/07_random_subset", tmp_path / "run"
    arm_dir.mkdir(parents=True)
    run_dir.mkdir()
    (arm_dir / "subsets.json").write_text('{"random_k5_s0": {}}')
    monkeypatch.setattr(cs, "ABLATIONS_DIR", abl)

    cs.copy_side_files(arm_dir, run_dir)

    assert json.loads((run_dir / "test_hashes.json").read_text()) == {"k": 1}
    assert (run_dir / "_ytest" / "abs__h.npy").exists()
    assert json.loads((run_dir / "subsets.json").read_text()) == {"random_k5_s0": {}}

    (abl / "test_hashes.json").write_text('{"k": 1, "k2": 2}')  # registry grew during the session
    cs.copy_side_files(arm_dir, run_dir)
    assert json.loads((run_dir / "test_hashes.json").read_text()) == {"k": 1, "k2": 2}


def test_copy_side_files_without_subsets(tmp_path, monkeypatch):
    abl = tmp_path / "ablations"
    abl.mkdir()
    (abl / "test_hashes.json").write_text("{}")
    arm_dir, run_dir = abl / "03", tmp_path / "run"
    arm_dir.mkdir()
    run_dir.mkdir()
    monkeypatch.setattr(cs, "ABLATIONS_DIR", abl)
    cs.copy_side_files(arm_dir, run_dir)
    assert not (run_dir / "subsets.json").exists()


def test_run_streamed(capsys):
    code = cs.run_streamed([sys.executable, "-c", "print('one'); print('two'); raise SystemExit(3)"])
    assert code == 3
    assert capsys.readouterr().out.splitlines() == ["one", "two"]


def test_run_streamed_keeps_carriage_returns(capsys):
    """Progress bars redraw with \\r; turning each redraw into a new line floods the Colab output."""
    cs.run_streamed([sys.executable, "-c", "import sys; sys.stdout.write('10%\\r20%\\r30%\\n')"])
    assert "10%\r20%\r30%" in capsys.readouterr().out


def test_run_streamed_child_unbuffered(capsys):
    """Output must arrive as it is printed, not in 8 KB bursts (GBDT runs have no flushing bars)."""
    cs.run_streamed([sys.executable, "-c", "import os; print(os.environ.get('PYTHONUNBUFFERED'))"])
    assert capsys.readouterr().out.strip() == "1"


def test_run_streamed_non_ascii_with_narrow_console(tmp_path):
    """Smoke run 3: the runner printed a character the console encoding (cp1254) could not
    represent and the passthrough crashed the run. Non-ASCII output must never stop a run."""
    child, parent = tmp_path / "child.py", tmp_path / "parent.py"
    child.write_text('print("\\u00e9\\u2588 done")\n', encoding="utf-8")
    parent.write_text("import sys\nsys.path.insert(0, sys.argv[1])\nimport colab_session as cs\n"
                      "sys.exit(cs.run_streamed([sys.executable, sys.argv[2]]))\n", encoding="utf-8")
    proc = subprocess.run([sys.executable, str(parent), str(COLAB_DIR), str(child)], capture_output=True,
                          env={**os.environ, "PYTHONIOENCODING": "ascii"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert b"done" in proc.stdout


@pytest.fixture(scope="module")
def locked_venv(tmp_path_factory):
    proj = write_locked_project(tmp_path_factory.mktemp("proj"))
    return proj, cs.install_env(proj)


def test_install_env_builds_venv_from_lock(locked_venv):
    proj, py = locked_venv
    assert Path(py).is_file()
    assert proj / ".venv" in Path(py).parents
    assert cs.venv_info(py)["python"].startswith("3.12.")  # from .python-version


def test_install_env_stale_lock_stops_with_uv_error(tmp_path, capsys):
    proj = write_locked_project(tmp_path / "proj")
    make_lock_stale(proj)
    with pytest.raises(SystemExit, match="uv sync failed"):
        cs.install_env(proj)
    assert "lockfile" in capsys.readouterr().out.lower()  # uv's reason is shown, not swallowed


def test_uv_command(monkeypatch):
    monkeypatch.setattr(cs.shutil, "which", lambda name: "/opt/bin/uv")
    assert cs.uv_command() == ["/opt/bin/uv"]
    calls = []
    monkeypatch.setattr(cs.shutil, "which", lambda name: None)
    monkeypatch.setattr(cs.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    assert cs.uv_command() == [sys.executable, "-m", "uv"]
    assert calls == [[sys.executable, "-m", "pip", "install", "-q", "uv"]]


def test_run_streamed_child_ignores_kernel_env(monkeypatch, capsys):
    """Colab's kernel sets MPLBACKEND to its inline backend, which the runner's venv lacks
    (matplotlib raised ValueError on import, the runner died), and PYTHONPATH to its own packages."""
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    monkeypatch.setenv("PYTHONPATH", "/env/python")
    code = "import os, matplotlib; print('ok', os.environ.get('PYTHONPATH'))"
    assert cs.run_streamed([sys.executable, "-c", code]) == 0
    assert "ok None" in capsys.readouterr().out


def test_venv_info_ignores_kernel_pythonpath(locked_venv, tmp_path, monkeypatch):
    (tmp_path / "pandas-9.9.dist-info").mkdir()
    (tmp_path / "pandas-9.9.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: pandas\nVersion: 9.9\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))  # kernel-side packages must not count as the venv's
    assert cs.venv_info(locked_venv[1])["versions"]["pandas"] is None


def test_venv_info_reads_the_given_python(locked_venv):
    _, py = locked_venv
    info = cs.venv_info(py)
    assert info["versions"]["pandas"] is None  # this kernel has pandas; the empty venv has not
    assert info["gpu"] == "unknown"           # no torch there
    assert cs.venv_info(sys.executable)["versions"]["pandas"] == pd.__version__


def test_env_record_keys(tmp_path):
    rec = cs.env_record(REPO_DIR, [sys.executable, "run.py"], 0)
    assert set(rec) == {"timestamp", "python", "gpu", "commit", "cmd", "returncode", "versions"}
    assert set(rec["versions"]) == {"torch", "numpy", "pandas", "mambular", "pretab", "lightning", "scikit-learn"}
    assert rec["versions"]["pandas"] == pd.__version__
    assert rec["python"] == platform.python_version()
    assert re.fullmatch(r"[0-9a-f]{40}", rec["commit"])
    assert (rec["cmd"], rec["returncode"]) == ([sys.executable, "run.py"], 0)
    bad = cs.env_record(tmp_path, [str(tmp_path / "no_python")], 1)
    assert (bad["commit"], bad["gpu"], bad["python"]) == ("unknown", "unknown", None)
    assert set(bad["versions"]) == set(rec["versions"])


def test_append_jsonl(tmp_path):
    path = tmp_path / "colab_env.jsonl"
    cs.append_jsonl(path, {"a": 1})
    cs.append_jsonl(path, {"b": [2]})
    assert [json.loads(ln) for ln in path.read_text().splitlines()] == [{"a": 1}, {"b": [2]}]


def test_rows_since(tmp_path):
    path = tmp_path / "results.csv"
    pd.DataFrame([
        {"model": "MLP", "seed": 42, "target": "abs", "phase2_frac": 0.1, "extraction": "x", "auc": 0.6,
         "timestamp": "2026-12-13 09:00:00"},
        {"model": "MLP", "seed": 43, "target": "abs", "phase2_frac": 0.1, "extraction": "x", "auc": 0.7,
         "timestamp": "2026-12-13 11:00:00"},
    ]).to_csv(path, index=False)
    rows = cs.rows_since(path, "2026-12-13 10:00:00")
    assert list(rows.columns) == ["model", "seed", "target", "phase2_frac", "extraction", "auc"]
    assert rows["seed"].tolist() == [43]
    assert cs.rows_since(tmp_path / "missing.csv", "2026-12-13 10:00:00").empty


def test_no_torch_on_import():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import colab_session; "
            "assert 'torch' not in sys.modules, 'torch imported'")
    proc = subprocess.run([sys.executable, "-c", code, str(COLAB_DIR)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
