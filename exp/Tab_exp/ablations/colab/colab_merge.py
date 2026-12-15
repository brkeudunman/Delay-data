"""
colab_merge.py — merge Colab run folders (Google Drive) back into the repo's arm folders.

Each run folder <RUNS_DIR>/<run folder>/ was written by a Colab notebook (runner --out-dir).
Per arm this adds, never overwrites:
  results.csv        rows whose (model, seed, target, phase2_frac, extraction) is new
  best_params.json   new entries
  predictions/*.npy  files the repo does not have
  subsets.json       new entries (arm 07)
  colab_env.jsonl -> <arm>/colab_runs.jsonl   lines not yet there
and, for the whole ablations dir, new test_hashes.json keys and missing _ytest/*.npy files.
A row or entry with the same key but different content is a conflict: the repo copy is
kept and the conflict is reported. A test_hash that differs from the repo's is an error and
stops the merge before anything is written.

Run (dry run by default; nothing is written without --apply):
    uv run python exp/Tab_exp/ablations/colab/colab_merge.py "G:/My Drive/aeolus/runs"
    uv run python exp/Tab_exp/ablations/colab/colab_merge.py "G:/My Drive/aeolus/runs" --apply
                 [--arm huim/03_shap_plus_huim]
Merge only after the Colab session has finished and Drive for desktop has synced.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

from naming import ABLATIONS_DIR, arm_rel_from_folder, run_folder_name

# Same key the runner uses to skip finished runs (common/runner.py SKIP_KEY).
SKIP_KEY = ["model", "seed", "target", "phase2_frac", "extraction"]
# A row with a known key whose values differ from the repo's is a conflict. Metrics are
# compared as numbers: the runner rewrites results.csv through pandas' default float parser,
# which can change the last digit (0.9151419189285961 -> 0.915141918928596).
METRICS = ["auc", "accuracy", "f1_macro"]
LOCKED_FILES = ("results.csv", "best_params.json", "subsets.json")  # the runner writes these under a lock
LOCK_TIMEOUT = 60.0  # seconds to wait for a lock held by a local run before skipping the arm


@contextlib.contextmanager
def _lock(path: Path):
    """The runner's lock protocol (common/runner.py _file_lock): an O_EXCL <file>.lock."""
    lock = Path(str(path) + ".lock")
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.time() - t0 > LOCK_TIMEOUT:
                raise TimeoutError(f"{lock.name} is held (a local run writing?): merge again later, "
                                   "or delete it if no run is active")
            time.sleep(0.2)
    try:
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def _differs(old: pd.Series, new: pd.Series) -> bool:
    if str(old.get("test_hash", "")) != str(new.get("test_hash", "")):
        return True
    for c in METRICS:
        a, b = str(old.get(c, "")), str(new.get(c, ""))
        if a == b:
            continue
        try:
            if not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0):
                return True
        except ValueError:
            return True
    return False


def _read_csv(path: Path) -> pd.DataFrame:
    # All values as text: rows are compared and written back exactly as the runner wrote them.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def merge_results(repo_df: pd.DataFrame, colab_df: pd.DataFrame) -> tuple[pd.DataFrame, int, list[dict]]:
    """Append colab rows with a new SKIP_KEY. Returns (merged, rows added, conflicts)."""
    repo_rows = {tuple(r[SKIP_KEY]): r for _, r in repo_df.iterrows()} if len(repo_df) else {}
    new, conflicts = [], []
    for _, r in colab_df.iterrows():
        key = tuple(r[SKIP_KEY])
        old = repo_rows.get(key)
        if old is None:
            new.append(r)
            repo_rows[key] = r
        elif _differs(old, r):
            conflicts.append(dict(zip(SKIP_KEY, key)))
    columns = list(repo_df.columns) + [c for c in colab_df.columns if c not in repo_df.columns]
    merged = pd.concat([repo_df, pd.DataFrame(new, columns=colab_df.columns)], ignore_index=True) if new else repo_df
    return merged.reindex(columns=columns).fillna(""), len(new), conflicts


def merge_json(repo: dict, colab: dict) -> tuple[dict, list[str], list[str]]:
    """Add colab entries with new keys. Returns (merged, added keys, conflicting keys)."""
    merged, added, conflicts = dict(repo), [], []
    for k, v in colab.items():
        if k not in repo:
            merged[k] = v
            added.append(k)
        elif repo[k] != v:
            conflicts.append(k)
    return merged, added, conflicts


def _copy_missing(src_dir: Path, dst_dir: Path, pattern: str, apply: bool) -> int:
    files = [f for f in sorted(src_dir.glob(pattern)) if not (dst_dir / f.name).exists()] if src_dir.is_dir() else []
    if apply and files:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dst_dir / f.name)
    return len(files)


def merge_arm(run_dir: Path, arm_dir: Path, ablations_dir: Path, apply: bool) -> dict:
    summary = {"arm": run_dir.name, "rows_added": 0, "conflicts": [], "params_added": 0,
               "params_conflicts": [], "files_copied": 0, "skipped_reason": ""}
    # Drive files first, outside the locks (Drive for desktop can be slow to read).
    colab_df = _read_csv(run_dir / "results.csv") if (run_dir / "results.csv").exists() else None
    colab_json = {n: _read_json(run_dir / n) for n in ("best_params.json", "subsets.json") if (run_dir / n).exists()}
    try:
        with contextlib.ExitStack() as locks:  # a local run cannot write these while we read-merge-write
            for name in LOCKED_FILES:
                locks.enter_context(_lock(arm_dir / name))
            if colab_df is not None:
                repo_csv = arm_dir / "results.csv"
                repo_df = _read_csv(repo_csv) if repo_csv.exists() else pd.DataFrame()
                merged, added, conflicts = merge_results(repo_df, colab_df)
                summary["rows_added"], summary["conflicts"] = added, conflicts
                if apply and added:
                    merged.to_csv(repo_csv, index=False)
            for name, colab in colab_json.items():
                merged, added, conflicts = merge_json(_read_json(arm_dir / name), colab)
                if name == "best_params.json":
                    summary["params_added"], summary["params_conflicts"] = len(added), conflicts
                if apply and added:
                    _write_json(arm_dir / name, merged)
    except TimeoutError as e:
        summary["skipped_reason"] = str(e)
        return summary

    summary["files_copied"] = (_copy_missing(run_dir / "predictions", arm_dir / "predictions", "*.npy", apply)
                               + _copy_missing(run_dir / "_ytest", ablations_dir / "_ytest", "*.npy", apply))

    env = run_dir / "colab_env.jsonl"
    if env.exists():
        log = arm_dir / "colab_runs.jsonl"
        have = set(log.read_text(encoding="utf-8").splitlines()) if log.exists() else set()
        lines = [ln for ln in env.read_text(encoding="utf-8").splitlines() if ln.strip() and ln not in have]
        if apply and lines:
            with log.open("a", encoding="utf-8") as f:
                f.writelines(ln + "\n" for ln in lines)
    return summary


def _merge_test_hashes(run_dirs: list[Path], ablations_dir: Path, apply: bool) -> bool:
    """Add new test_hash keys; False (and nothing written) if any hash disagrees."""
    registry_file = ablations_dir / "test_hashes.json"
    registry = _read_json(registry_file)
    added, ok = [], True
    for run_dir in run_dirs:
        for key, entry in _read_json(run_dir / "test_hashes.json").items():
            if key not in registry:
                registry[key] = entry
                added.append(key)
            elif registry[key]["test_hash"] != entry["test_hash"]:
                ok = False
                print(f"ERROR {run_dir.name}: test_hash {entry['test_hash']} for {key!r} differs from the "
                      f"repo's {registry[key]['test_hash']}: the Colab data is not the local data. Nothing merged.")
    if ok and added:
        print(f"test_hashes.json: +{len(added)} key(s)")
        if apply:
            _write_json(registry_file, registry)
    return ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Merge Colab run folders into the repo (dry run unless --apply).")
    p.add_argument("runs_dir", help="Drive folder holding one run folder per arm, e.g. 'G:/My Drive/aeolus/runs'")
    p.add_argument("--arm", help="only this arm (path relative to exp/Tab_exp/ablations, e.g. followups/09_encoding_swap)")
    p.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    p.add_argument("--ablations-dir", default=str(ABLATIONS_DIR), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    runs_dir, ablations_dir = Path(a.runs_dir), Path(a.ablations_dir)

    run_dirs = sorted(d for d in runs_dir.iterdir() if d.is_dir())
    if a.arm:
        run_dirs = [d for d in run_dirs if d.name == run_folder_name(a.arm)]
        if not run_dirs:
            print(f"no run folder {run_folder_name(a.arm)!r} in {runs_dir}")
            return 1
    print(("APPLY" if a.apply else "DRY RUN (nothing written; add --apply)") + f": {runs_dir}")

    known, unknown = [], []
    for d in run_dirs:
        arm_dir = ablations_dir / arm_rel_from_folder(d.name)
        (known if arm_dir.is_dir() else unknown).append((d, arm_dir))
    if not _merge_test_hashes([d for d, _ in known], ablations_dir, a.apply):
        return 1

    incomplete = bool(unknown)
    for d, arm_dir in unknown:
        print(f"{d.name}: unknown arm (no {arm_dir}); skipped")
    for d, arm_dir in known:
        if any(d.glob(".running__*")):
            print(f"{d.name}: WARNING .running__ marker on Drive: is a Colab session still running?")
        if any(arm_dir.glob(".running__*")):
            print(f"{d.name}: note: a local run is active on this arm; merging under its lock files")
        s = merge_arm(d, arm_dir, ablations_dir, a.apply)
        if s["skipped_reason"]:
            print(f"{d.name}: skipped, {s['skipped_reason']}")
            incomplete = True
            continue
        print(f"{d.name}: +{s['rows_added']} rows, +{s['params_added']} params, +{s['files_copied']} files, "
              f"{len(s['conflicts'])} row conflicts, {len(s['params_conflicts'])} params conflicts")
        for c in s["conflicts"]:
            print(f"    row conflict (repo row kept): {c}")
        for k in s["params_conflicts"]:
            print(f"    best_params conflict (repo entry kept): {k}")
    return 1 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
