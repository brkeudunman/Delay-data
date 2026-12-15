import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

import colab_merge
from colab_merge import main, merge_arm, merge_json, merge_results
from naming import run_folder_name

RUNNER = Path(__file__).resolve().parents[2] / "common" / "runner.py"
ARM = "huim/03_shap_plus_huim"
HASH_KEY = "Flight_tab_2020.csv|target=abs|thr=15.0|train<=9|val<=12"
# Header written by common/runner.py (RESULT_COLUMNS).
COLUMNS = ["arm", "model", "seed", "target", "phase2_frac", "n_train", "n_val", "n_test",
           "test_pos_rate", "test_hash", "auc", "accuracy", "f1_macro", "average_precision",
           "auc_hard", "extraction", "n_features", "best_params", "phase1_sig", "timestamp"]


# ── fixtures (test utilities) ─────────────────────────────────────────────────
def row(model="MLP", seed=42, auc=0.6123456789012345, phase2_frac=0.1, **extra):
    r = {"arm": "shap_plus_huim", "model": model, "seed": seed, "target": "abs",
         "phase2_frac": phase2_frac, "n_train": 125818, "n_val": 42468, "n_test": 2547088,
         "test_pos_rate": 0.4237215204186114, "test_hash": "7cab2c005e188b58", "auc": auc,
         "accuracy": 0.59, "f1_macro": 0.53, "average_precision": 0.49, "auc_hard": 0.55,
         "extraction": "02_2020_train", "n_features": 30,
         "best_params": json.dumps({"n_layers": 10, "lr": 0.001, "d_model": 64}),
         "phase1_sig": "9a93dd8946b8", "timestamp": "2026-12-13 10:00:00"}
    r.update(extra)
    return r


def write_csv(path: Path, rows, columns=COLUMNS):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def make_tree(tmp_path: Path, repo_rows, colab_rows):
    """ablations/<ARM>/ (repo side) and runs/<run folder of ARM>/ (Drive side)."""
    abl, runs = tmp_path / "ablations", tmp_path / "runs"
    arm_dir, run_dir = abl / ARM, runs / run_folder_name(ARM)
    (arm_dir).mkdir(parents=True)
    (arm_dir / "run.py").write_text("from common.runner import main\n")
    write_csv(arm_dir / "results.csv", repo_rows)
    write_json(arm_dir / "best_params.json", {"MLP|abs|02_2020_train": {"params": {"lr": 0.001}}})
    write_json(abl / "test_hashes.json", {HASH_KEY: {"test_hash": "7cab2c005e188b58", "first_arm": "x"}})
    write_csv(run_dir / "results.csv", colab_rows)
    write_json(run_dir / "best_params.json", {"MLP|abs|02_2020_train": {"params": {"lr": 0.001}}})
    write_json(run_dir / "test_hashes.json", {HASH_KEY: {"test_hash": "7cab2c005e188b58", "first_arm": "x"}})
    return abl, runs, arm_dir, run_dir


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def cli(runs, abl, *extra):
    return main([str(runs), "--ablations-dir", str(abl), *extra])


# ── tests ─────────────────────────────────────────────────────────────────────
def test_skip_key_matches_runner():
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    skip = [ast.literal_eval(n.value) for n in tree.body
            if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "SKIP_KEY" for t in n.targets)]
    assert skip == [colab_merge.SKIP_KEY]


def test_adds_only_new_rows(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row(), row(seed=43)])
    merged, added, conflicts = merge_results(read(arm_dir / "results.csv"), read(run_dir / "results.csv"))
    assert added == 1
    assert conflicts == []
    assert merged["seed"].tolist() == ["42", "43"]


def test_conflict_keeps_repo_row(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row(auc=0.61)], [row(auc=0.62)])
    merged, added, conflicts = merge_results(read(arm_dir / "results.csv"), read(run_dir / "results.csv"))
    assert added == 0
    assert len(conflicts) == 1 and conflicts[0]["model"] == "MLP" and conflicts[0]["seed"] == "42"
    assert merged["auc"].tolist() == ["0.61"]


def test_extra_column_kept(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [])
    write_csv(run_dir / "results.csv", [row(seed=43, gpu="Tesla T4")], COLUMNS + ["gpu"])
    merged, added, _ = merge_results(read(arm_dir / "results.csv"), read(run_dir / "results.csv"))
    assert list(merged.columns) == COLUMNS + ["gpu"]
    assert merged["gpu"].tolist() == ["", "Tesla T4"]


def test_merge_json_added_and_conflicts():
    assert merge_json({"a": 1}, {"a": 2, "b": 3}) == ({"a": 1, "b": 3}, ["b"], ["a"])
    assert merge_json({"a": 1}, {"a": 1}) == ({"a": 1}, [], [])


def test_dry_run_writes_nothing(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row(), row(seed=43)])
    before = (arm_dir / "results.csv").read_bytes()
    summary = merge_arm(run_dir, arm_dir, abl, apply=False)
    assert summary["rows_added"] == 1
    assert (arm_dir / "results.csv").read_bytes() == before


def test_apply_then_idempotent(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row(), row(phase2_frac=1.0)],
                                            [row(), row(phase2_frac=1.0), row(seed=43)])
    write_json(run_dir / "best_params.json", {"MLP|abs|02_2020_train": {"params": {"lr": 0.001}},
                                              "MLP|late|02_2020_train": {"params": {"lr": 0.01}}})
    original_lines = (arm_dir / "results.csv").read_text().splitlines()

    assert cli(runs, abl, "--apply") == 0
    after_first = (arm_dir / "results.csv").read_bytes()
    lines = after_first.decode().splitlines()
    assert lines[:len(original_lines)] == original_lines          # existing rows untouched
    assert len(lines) == len(original_lines) + 1
    assert "MLP|late|02_2020_train" in json.loads((arm_dir / "best_params.json").read_text())

    second = merge_arm(run_dir, arm_dir, abl, apply=True)
    assert (second["rows_added"], second["params_added"], second["files_copied"]) == (0, 0, 0)
    assert (arm_dir / "results.csv").read_bytes() == after_first


def test_copies_side_files(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row()])
    pred = "MLP__s43__abs__p0.1__02_2020_train.npy"
    (run_dir / "predictions").mkdir()
    np.save(run_dir / "predictions" / pred, np.zeros(3, dtype=np.float32))
    (run_dir / "_ytest").mkdir()
    np.save(run_dir / "_ytest" / "abs__x.npy", np.zeros(3, dtype=np.int8))
    (run_dir / "colab_env.jsonl").write_text('{"gpu": "T4", "n": 1}\n{"gpu": "T4", "n": 2}\n')

    assert cli(runs, abl, "--apply") == 0
    assert (arm_dir / "predictions" / pred).exists()
    assert (abl / "_ytest" / "abs__x.npy").exists()
    log = (arm_dir / "colab_runs.jsonl").read_text().splitlines()
    assert log == ['{"gpu": "T4", "n": 1}', '{"gpu": "T4", "n": 2}']

    assert cli(runs, abl, "--apply") == 0
    assert (arm_dir / "colab_runs.jsonl").read_text().splitlines() == log


def test_subsets_merged(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row()])
    write_json(arm_dir / "subsets.json", {"random_k5_s0": {"cat": ["A"]}})
    write_json(run_dir / "subsets.json", {"random_k5_s0": {"cat": ["A"]}, "random_k5_s1": {"cat": ["B"]}})
    assert cli(runs, abl, "--apply") == 0
    assert set(json.loads((arm_dir / "subsets.json").read_text())) == {"random_k5_s0", "random_k5_s1"}


def test_new_test_hash_key_added(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row()])
    key3 = HASH_KEY.replace("abs", "3class")
    write_json(run_dir / "test_hashes.json", {HASH_KEY: {"test_hash": "7cab2c005e188b58", "first_arm": "x"},
                                              key3: {"test_hash": "abc", "first_arm": "y"}})
    assert cli(runs, abl) == 0                                    # dry run: not written
    assert key3 not in json.loads((abl / "test_hashes.json").read_text())
    assert cli(runs, abl, "--apply") == 0
    assert json.loads((abl / "test_hashes.json").read_text())[key3]["test_hash"] == "abc"


def test_test_hash_conflict_is_error(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row(), row(seed=43)])
    write_json(run_dir / "test_hashes.json", {HASH_KEY: {"test_hash": "deadbeef00000000", "first_arm": "x"}})
    before = (arm_dir / "results.csv").read_bytes()
    assert cli(runs, abl, "--apply") == 1
    assert (arm_dir / "results.csv").read_bytes() == before


def test_unknown_arm_reported(tmp_path, capsys):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row(), row(seed=43)])
    write_csv(runs / "nope_arm" / "results.csv", [row(seed=44)])
    assert cli(runs, abl, "--apply") == 1
    assert "nope_arm" in capsys.readouterr().out
    assert read(arm_dir / "results.csv")["seed"].tolist() == ["42", "43"]


def test_followup_folder_maps_to_arm(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row()])
    fu = abl / "followups" / "09_encoding_swap"
    fu.mkdir(parents=True)
    write_csv(fu / "results.csv", [row()])
    write_csv(runs / "followups__09_encoding_swap" / "results.csv", [row(), row(seed=43)])
    assert cli(runs, abl, "--apply") == 0
    assert read(fu / "results.csv")["seed"].tolist() == ["42", "43"]


def test_lock_skips_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(colab_merge, "LOCK_TIMEOUT", 0.2)
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row(), row(seed=43)])
    (arm_dir / "results.csv.lock").write_text("")
    before = (arm_dir / "results.csv").read_bytes()
    summary = merge_arm(run_dir, arm_dir, abl, apply=True)
    assert "lock" in summary["skipped_reason"]
    assert (arm_dir / "results.csv").read_bytes() == before
    assert cli(runs, abl, "--apply") == 1                          # incomplete merge is not success


def test_no_lock_left_behind(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row(), row(seed=43)])
    write_json(run_dir / "best_params.json", {"MLP|late|x": {"params": {}}})
    assert cli(runs, abl, "--apply") == 0
    assert not list(arm_dir.glob("*.lock"))


def test_row_written_by_local_run_during_merge_is_kept(tmp_path, monkeypatch):
    """A local runner appends to the repo results.csv while the merge reads the (slow) Drive file."""
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row()], [row(), row(seed=43)])
    real_read = colab_merge._read_csv

    def read_with_concurrent_write(path):
        if Path(path).parent == run_dir and Path(path).name == "results.csv":
            cur = pd.read_csv(arm_dir / "results.csv")
            pd.concat([cur, pd.DataFrame([row(model="ResNet")])]).to_csv(arm_dir / "results.csv", index=False)
        return real_read(path)

    monkeypatch.setattr(colab_merge, "_read_csv", read_with_concurrent_write)
    merge_arm(run_dir, arm_dir, abl, apply=True)
    merged = read(arm_dir / "results.csv")
    assert sorted(zip(merged["model"], merged["seed"])) == [("MLP", "42"), ("MLP", "43"), ("ResNet", "42")]


def test_runner_rewrite_drift_is_not_conflict(tmp_path):
    """The runner rewrites the Drive CSV through pandas' default float parser, which can change
    the last digit of existing values (0.9151419189285961 -> 0.915141918928596)."""
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [row(accuracy=0.9151419189285961)], [])
    cur = pd.read_csv(arm_dir / "results.csv")                    # runner.py: read, concat, to_csv
    pd.concat([cur, pd.DataFrame([row(seed=43)])], ignore_index=True).to_csv(run_dir / "results.csv", index=False)
    assert "0.915141918928596," in (run_dir / "results.csv").read_text()   # the drift is real
    merged, added, conflicts = merge_results(read(arm_dir / "results.csv"), read(run_dir / "results.csv"))
    assert (added, conflicts) == (1, [])
    assert merged["accuracy"].tolist()[0] == "0.9151419189285961"   # repo text kept


def test_repo_without_results_file(tmp_path):
    abl, runs, arm_dir, run_dir = make_tree(tmp_path, [], [row(seed=43)])
    (arm_dir / "results.csv").unlink()
    assert cli(runs, abl, "--apply") == 0
    assert read(arm_dir / "results.csv")["seed"].tolist() == ["43"]
