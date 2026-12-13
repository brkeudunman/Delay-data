"""
colab_session.py — what a Colab notebook (colab/notebooks/<arm>.ipynb) does after cloning
the repo: build the locked Python environment, copy the data from Drive, prepare the arm's
Drive run folder, run the shared runner per seed, and record the environment. Kept here, not
in the notebook cells, so it is tested locally (colab/tests/test_colab_session.py).

Runs in Colab's own kernel and never imports torch: the runner and its libraries live in the
venv that install_env builds, so everything about them is read through that venv's python.
"""
from __future__ import annotations

import codecs
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from naming import ABLATIONS_DIR

DATA_FILES = ("Flight_tab_2020.csv", "data_info_2020.yaml")
VERSIONED = ("torch", "numpy", "pandas", "mambular", "pretab", "lightning", "scikit-learn")
SUMMARY_COLUMNS = ["model", "seed", "target", "phase2_frac", "extraction", "auc"]
# Set by Colab's kernel for itself; the venv's python must not inherit them. MPLBACKEND names the
# kernel's inline backend, missing in the venv (matplotlib raised ValueError on import and the
# runner died); PYTHONPATH points at the kernel's packages (a different Python).
KERNEL_ONLY_ENV = ("MPLBACKEND", "PYTHONPATH")
# Run by the venv's python: its Python version, GPU as torch sees it, library versions.
VENV_INFO = """import importlib.metadata as m, json, platform, sys
def version(pkg):
    try:
        return m.version(pkg)
    except m.PackageNotFoundError:
        return None
try:
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
except ImportError:
    gpu = "unknown"
print(json.dumps({"python": platform.python_version(), "gpu": gpu,
                  "versions": {p: version(p) for p in sys.argv[1:]}}))"""


def _child_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in KERNEL_ONLY_ENV}
    env.update(extra)
    return env


def uv_command() -> list[str]:
    """How to call uv: Colab's own if it is on PATH, else pip-install it into this kernel."""
    found = shutil.which("uv")
    if found:
        return [found]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    return [sys.executable, "-m", "uv"]


def install_env(repo_dir: Path) -> str:
    """Build repo_dir/.venv from the repo's uv.lock with the Python in .python-version (3.12),
    so the runner gets exactly the library versions of local runs; return the venv's python.
    Colab's own Python cannot be used: on 3.13, pip refuses mambular (Requires-Python <=3.13)
    and its numpy<=1.26.4 has no 3.13 wheels. uv's output is shown, so a failure says why."""
    rc = run_streamed([*uv_command(), "sync", "--locked", "--directory", str(repo_dir)])
    if rc != 0:
        raise SystemExit(f"uv sync failed (exit {rc}): see uv's message above.")
    return str(repo_dir / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))


def venv_info(python: str) -> dict:
    """Python version, GPU (as torch sees it) and VERSIONED library versions of `python`."""
    try:
        proc = subprocess.run([python, "-c", VENV_INFO, *VERSIONED], capture_output=True, text=True,
                              env=_child_env())
        return json.loads(proc.stdout)
    except (OSError, ValueError):  # no such python, or it crashed
        return {"python": None, "gpu": "unknown", "versions": {p: None for p in VERSIONED}}


def copy_data(drive_data_dir: Path, local_dir: Path) -> Path:
    """Copy the data files from Drive to the VM's disk (skipped when the same size is there)."""
    local_dir.mkdir(parents=True, exist_ok=True)
    for name in DATA_FILES:
        src, dst = drive_data_dir / name, local_dir / name
        if not src.exists():
            raise FileNotFoundError(f"{src} not found: upload {name} to {drive_data_dir} first")
        if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
            shutil.copy2(src, dst)
    return local_dir


def prepare_run_folder(run_dir: Path, arm_dir: Path) -> list[str]:
    """Create the Drive run folder. On first use, start it from the repo's results.csv and
    best_params.json (finished rows are skipped, --reuse-params works); never overwrite
    them later. Delete markers and locks left by a previous, disconnected session."""
    actions = []
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in ("results.csv", "best_params.json"):
        if not (run_dir / name).exists() and (arm_dir / name).exists():
            shutil.copy2(arm_dir / name, run_dir / name)
            actions.append(f"copied repo {name}")
    for stale in [*run_dir.glob(".running__*"), *run_dir.glob("*.lock")]:
        stale.unlink()
        actions.append(f"removed stale {stale.name}")
    return actions


def build_command(arm_dir: Path, run_dir: Path, data_dir: Path, seed: int, target: str, models: str,
                  phase2_frac: float, reuse_params: bool, extra_set: list[str],
                  python: str = sys.executable) -> list[str]:
    # float(): PHASE2_FRAC = 1 must give key "1.0" like local runs (an int "1" would rerun and pair nothing)
    cmd = [python, str(arm_dir / "run.py"), "--seed", str(seed), "--target", target, "--models", models,
           "--out-dir", str(run_dir), "--set", f"paths.data_dir={data_dir.as_posix()}",
           "--set", f"training.phase2_frac={float(phase2_frac)}"]
    for kv in extra_set:
        cmd += ["--set", kv]
    if reuse_params:
        cmd.append("--reuse-params")
    return cmd


def run_streamed(cmd: list[str]) -> int:
    """Run cmd, passing its output through as it arrives; return the exit code.
    Raw passthrough keeps progress-bar carriage returns, so Colab redraws one line instead of
    printing every update; PYTHONUNBUFFERED makes the child's output arrive when printed.
    The child does not inherit the kernel's KERNEL_ONLY_ENV.
    The child writes UTF-8 whatever the locale; characters this console cannot show are
    replaced, never allowed to stop the run (a cp1254 Windows console crashed one)."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    env = _child_env(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    out_enc = getattr(sys.stdout, "encoding", None) or "utf-8"

    def _write(text: str) -> None:
        sys.stdout.write(text.encode(out_enc, errors="replace").decode(out_enc))
        sys.stdout.flush()

    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env) as proc:
        while chunk := proc.stdout.read1(8192):
            _write(decoder.decode(chunk))
        _write(decoder.decode(b"", final=True))
    return proc.returncode


def require_drive(drive_root: Path) -> None:
    """Stop before a run if Drive is not mounted (e.g. after the flush cell): the runner would
    otherwise create the run folder on the VM's disk and lose it when the session ends."""
    if not (drive_root / "data" / DATA_FILES[0]).exists():
        raise SystemExit(f"Google Drive is not mounted, or DRIVE_ROOT is wrong ({drive_root}): "
                         "run all cells from the top (Runtime > Run all).")


def _add_new_keys(src: Path, dst: Path) -> None:
    """Add src's JSON entries to dst. Entries already in dst (an earlier session) are kept."""
    merged = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {}
    for k, v in json.loads(src.read_text(encoding="utf-8")).items():
        merged.setdefault(k, v)
    dst.write_text(json.dumps(merged, indent=2), encoding="utf-8")


def copy_side_files(arm_dir: Path, run_dir: Path) -> list[str]:
    """Copy what the runner writes into the clone rather than --out-dir, so it reaches Drive.
    A fresh clone lacks what earlier sessions logged, so JSON files are merged, not replaced:
    test_hashes.json, subsets.json (arm 07); _ytest/*.npy are copied if missing."""
    actions = []
    if (ABLATIONS_DIR / "test_hashes.json").exists():
        _add_new_keys(ABLATIONS_DIR / "test_hashes.json", run_dir / "test_hashes.json")
        actions.append("updated test_hashes.json")
    ytest = ABLATIONS_DIR / "_ytest"
    for f in sorted(ytest.glob("*.npy")) if ytest.is_dir() else []:
        if not (run_dir / "_ytest" / f.name).exists():
            (run_dir / "_ytest").mkdir(exist_ok=True)
            shutil.copy2(f, run_dir / "_ytest" / f.name)
            actions.append(f"copied _ytest/{f.name}")
    if (arm_dir / "subsets.json").exists():
        _add_new_keys(arm_dir / "subsets.json", run_dir / "subsets.json")
        actions.append("updated subsets.json")
    return actions


def env_record(repo_dir: Path, cmd: list[str], returncode: int) -> dict:
    """Which hardware, Python, library versions and commit produced a run (-> colab_env.jsonl).
    Read from the python that ran the runner (cmd[0]), not from this kernel."""
    git = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True)
    commit = git.stdout.strip() if git.returncode == 0 else "unknown"
    return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **venv_info(cmd[0]), "commit": commit,
            "cmd": list(cmd), "returncode": returncode}


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def rows_since(results_csv: Path, since: str) -> pd.DataFrame:
    """Rows written at or after `since` (runner timestamp format %Y-%m-%d %H:%M:%S)."""
    if not results_csv.exists():
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    df = pd.read_csv(results_csv)
    return df.loc[df["timestamp"].astype(str) >= since, SUMMARY_COLUMNS].reset_index(drop=True)
