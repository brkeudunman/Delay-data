"""
tabpfn_classify.py — TabPFN as the classifier on SHAP top-n feature sets (Part B)
=================================================================================
For each ranked feature CSV (Feature column, best first) and seed:
  features = top --top-n rows, encoded exactly as the runner's llm_only/shap_only arms
             (train-fit label maps + StandardScaler, common.features.build_features)
  context  = stratified sample of <= --context rows of the TRAIN split (FL_DAY <= 9), seed
  test     = the FULL test split (FL_DAY > 12), predicted in batches of --batch-size rows;
             its test_hash must equal the runner's (ablations/test_hashes.json, read only)
  metrics  = common.metrics.evaluate (AUC from probabilities, accuracy, macro-F1, AP)

Not a like-for-like runner row: TabPFN learns from <= 10k context rows, the runner's models
from 10 % (phase2_frac 0.1, ~110k rows) or 100 % of train, with a Phase-1 search.

Writes to --out-dir (default: this arm folder):
  results_tabpfn.csv                                    one row per feature set x seed
  predictions/TabPFN__s<seed>__<target>__ctx<N>__<set>.npy   (n_test, 2) float32, test-row order

    uv run python exp/Tab_exp/ablations/shap/13_tabpfn_shap/tabpfn_classify.py \\
        --features-from exp/Tab_exp/shap_huim_extractions/02_2020_train/csvs/shap_feature_importance.csv \\
                        exp/Tab_exp/ablations/shap/13_tabpfn_shap/tabpfn_shap_ranking.csv \\
        [--top-n 10] [--context 10000] [--batch-size 50000] [--seed 42 43 44] [--out-dir DIR]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import tabpfn_utils as U
from common.metrics import evaluate  # tabpfn_utils put ablations/ on sys.path

HERE = Path(__file__).resolve().parent
DEFAULT_SETS = [U.ABL.parent /"shap_huim_extractions/02_2020_train/csvs/shap_feature_importance.csv",
                HERE / "tabpfn_shap_ranking.csv"]
RESULTS = "results_tabpfn.csv"
KEY = ["feature_set", "seed", "target", "context", "model_version", "n_estimators"]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--features-from", nargs="+", default=[str(s) for s in DEFAULT_SETS],
                   help="ranked Feature CSVs (one feature set each)")
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--context", type=int, default=10_000, help="TabPFN context rows (train split, stratified)")
    p.add_argument("--batch-size", type=int, default=50_000, help="test rows per predict call")
    p.add_argument("--out-dir", default=str(HERE))
    p.add_argument("--seed", type=int, nargs="+", default=[42])
    p.add_argument("--data-dir", help="override paths.data_dir (folder with Flight_tab_2020.csv)")
    p.add_argument("--target", choices=("abs", "late"), help="default: base_config (abs)")
    p.add_argument("--model-version", default="v3", choices=U.VERSIONS)
    p.add_argument("--n-estimators", type=int, default=4, help="TabPFN ensemble size (package default 8; time is linear in it)")
    p.add_argument("--fit-mode", default="fit_with_cache",
                   choices=("fit_with_cache", "fit_preprocessors", "low_memory"))
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def set_name(path: Path, top_n: int) -> str:
    """File stem, like the runner's llm_only extraction name; an extraction's
    csvs/shap_feature_importance.csv is named after the extraction (02_2020_train)."""
    stem = path.stem
    if stem == "shap_feature_importance" and path.parent.name == "csvs":
        stem = path.parent.parent.name
    return f"{stem}_top{top_n}"


class _Progress:
    """predict_proba for common.metrics.evaluate: DataFrame chunk -> TabPFN, with progress."""

    def __init__(self, clf, n_total: int):
        self.clf, self.n_total, self.done, self.t0 = clf, n_total, 0, time.time()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        U.positive_column(self.clf)
        proba = self.clf.predict_proba(U.to_numpy(X))
        self.done += len(X)
        el = time.time() - self.t0
        print(f"    test {self.done:,}/{self.n_total:,}  {el / 60:.1f} min  "
              f"ETA {el / self.done * (self.n_total - self.done) / 60:.1f} min", flush=True)
        return proba


def main(argv=None):
    a = parse(argv)
    U.require_tabpfn_access(a.model_version)
    out_dir = Path(a.out_dir).resolve()
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    res_file = out_dir / RESULTS

    clock = U.Timer()
    cfg = U.load_cfg(a.data_dir, a.target)
    target = cfg["run"]["target"]
    tr, va, te, cat_cols, cont_cols, schema = U.D.load_splits(cfg)
    digest = U.D.test_hash(te)
    key = U.check_test_hash_readonly(cfg, digest)
    print(f"rows train/val/test = {len(tr)}/{len(va)}/{len(te)}  test_hash={digest} (= registry {key!r})"
          f"  [{clock.min():.1f} min]")
    y_tr, y_te = tr[U.D.TARGET_COL], te[U.D.TARGET_COL]

    for path in map(Path, a.features_from):
        path = path.resolve()
        name = set_name(path, a.top_n)
        top = pd.read_csv(path).head(a.top_n)["Feature"].tolist()
        cols = [c for c in cat_cols + cont_cols if c in top]  # schema order, like the runner
        # fresh copies per feature set: build_features encodes the frames in place
        fcfg = {**cfg, "features": {**cfg["features"], "mode": "llm_only", "top_n": a.top_n,
                                     "importance_file": str(path)}}
        Xtr, _, Xte, info = U.build_features(fcfg, HERE, tr[cols].copy(), va[cols].copy(), te[cols].copy(),
                                             cat_cols, cont_cols, schema)
        cidx = U.cat_indices(Xtr.columns, info["cat_features"])
        for seed in a.seed:
            row_key = {"feature_set": name, "seed": seed, "target": target, "context": a.context,
                       "model_version": a.model_version, "n_estimators": a.n_estimators}
            done = pd.read_csv(res_file) if res_file.exists() else pd.DataFrame(columns=KEY)
            if len(done) and (done[KEY].astype(str) == pd.Series(row_key).astype(str)).all(axis=1).any():
                print(f"skip {row_key}: already in {res_file.name}")
                continue
            t = U.Timer()
            ctx = U.stratified_sample(y_tr, a.context, seed)
            print(f"\n== {name} seed {seed}: {len(info['features'])} features {info['features']}, "
                  f"context {len(ctx)} train rows (pos rate {y_tr.loc[ctx].mean():.3f})")
            clf = U.make_classifier(a.model_version, n_estimators=a.n_estimators, device=a.device,
                                    seed=seed, cat_idx=cidx, fit_mode=a.fit_mode)
            clf.fit(U.to_numpy(Xtr.loc[ctx]), y_tr.loc[ctx].to_numpy())
            m = evaluate(_Progress(clf, len(Xte)), Xte, y_te, n_classes=2,
                         chunk=a.batch_size, batch_size=a.batch_size)
            proba = m.pop("proba")
            if len(proba) != len(te):
                raise RuntimeError(f"{len(proba)} predictions for {len(te)} test rows")
            np.save(out_dir / "predictions" / f"TabPFN__s{seed}__{target}__ctx{a.context}__{name}.npy",
                    proba.astype(np.float32))
            row = {"model": "TabPFN", **row_key, "n_features": Xte.shape[1],
                   "features": json.dumps(info["features"]), "fit_mode": a.fit_mode,
                   "n_test": len(Xte), "test_pos_rate": float(y_te.mean()), "test_hash": digest,
                   "auc": m["auc"], "accuracy": m["accuracy"], "macro_f1": m["f1_macro"],
                   "average_precision": m["average_precision"], "auc_hard": m["auc_hard"],
                   "minutes": round(t.min(), 2), "ranking_file": path.name,
                   "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
            print(f"TabPFN {name} s{seed}: AUC {m['auc']:.4f}  ACC {m['accuracy']:.4f}  "
                  f"F1m {m['f1_macro']:.4f}  ({row['minutes']} min)")
            cur = pd.read_csv(res_file) if res_file.exists() else pd.DataFrame()
            pd.concat([cur, pd.DataFrame([row])], ignore_index=True).to_csv(res_file, index=False)
            del clf

    print(f"\n-> {res_file}  [{clock.min():.1f} min total]")
    if res_file.exists():
        print(pd.read_csv(res_file)[["feature_set", "seed", "context", "auc", "accuracy", "macro_f1",
                                     "minutes"]].to_string(index=False))


if __name__ == "__main__":
    main()
