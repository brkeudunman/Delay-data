"""
rank.py — TabPFN-SHAP feature ranking (Part A), with the 02_2020_train day protocol
===================================================================================
02 ranks features by mean |SHAP| of an MLP, followups/10 by CatBoost TreeSHAP. Here the
explained model is TabPFN (a pre-trained tabular foundation model, in-context learning),
with the same leakage-safe days:
  context  = stratified sample of <= --context rows of FL_DAY 1-7 (seed = run.phase1_seed)
  explain  = --n-explain rows of FL_DAY 8-9 (never in the context), P(delay) explained
  encoding = the runner's train-fit encoding of 01b (all 18 features), common.features
Explainer: shap.PermutationExplainer (model-agnostic, antithetic permutations) with an
Independent masker over --bg background rows drawn from the context. Background rows are
sampled, not k-means centres: centres would average label codes into categories that do
not exist. Each explained row costs --n-perm model calls of up to (2*18+1)*bg rows, so
TabPFN's in-context fit is reused (fit_mode fit_with_cache caches the context's keys/values).
Cost ~ n_explain * n_perm * 37 * bg * n_estimators: measured 1.6 s/row (bg 50, 4 estimators,
v2, RTX 5060 Ti), 7.5 s/row at bg 100 / 8 estimators; see README for Colab estimates.

Writes (next to --out):
  tabpfn_shap_ranking.csv    Feature, Mean|SHAP|  (sorted desc; read by this arm's config.yaml)
  tabpfn_shap_values.npz     per-row SHAP values, explained rows, base values, features
  tabpfn_shap_meta.json      settings, AUC of TabPFN on the explained rows, timings, versions

    uv run python exp/Tab_exp/ablations/shap/13_tabpfn_shap/rank.py [--context 10000] [--n-explain 1000]
                 [--bg 50] [--n-perm 1] [--n-estimators 4] [--model-version v3] [--out PATH] [--data-dir DIR]
Needs a TabPFN API key for v2.5/v2.6/v3 (TABPFN_TOKEN, see tabpfn_utils.py / README).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import tabpfn_utils as U

HERE = Path(__file__).resolve().parent
OUT = HERE / "tabpfn_shap_ranking.csv"


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--context", type=int, default=10_000, help="TabPFN context rows (FL_DAY 1-7, stratified)")
    p.add_argument("--n-explain", type=int, default=1000, help="explained rows (FL_DAY 8-9)")
    p.add_argument("--bg", type=int, default=50, help="background rows for the masker (from the context)")
    p.add_argument("--n-perm", type=int, default=1,
                   help="antithetic permutations per row (max_evals = n_perm * (2M+1))")
    p.add_argument("--out", default=str(OUT), help="ranking CSV path (meta/npz written next to it)")
    p.add_argument("--data-dir", help="override paths.data_dir (folder with Flight_tab_2020.csv)")
    p.add_argument("--target", choices=("abs", "late"), help="default: base_config (abs)")
    p.add_argument("--model-version", default="v3", choices=U.VERSIONS)
    p.add_argument("--n-estimators", type=int, default=4,
                   help="TabPFN ensemble size (package default 8; SHAP cost is linear in it)")
    p.add_argument("--fit-mode", default="fit_with_cache",
                   choices=("fit_with_cache", "fit_preprocessors", "low_memory"))
    p.add_argument("--device", default="auto")
    p.add_argument("--predict-batch", type=int, default=20_000, help="rows per TabPFN predict call")
    p.add_argument("--chunk", type=int, default=50, help="explained rows per progress line")
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    U.require_tabpfn_access(a.model_version)  # before minutes of data loading
    import shap
    from sklearn.metrics import roc_auc_score

    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    clock = U.Timer()
    cfg = U.load_cfg(a.data_dir, a.target)
    seed = cfg["run"]["phase1_seed"]
    tr, va, te, cat_cols, cont_cols, schema = U.D.load_splits(cfg)
    day = tr["FL_DAY"].copy()
    X, _, _, info = U.build_features(cfg, U.REF_ARM, tr, va, te, cat_cols, cont_cols, schema)
    y = tr[U.D.TARGET_COL].copy()
    del tr, va, te
    print(f"data + encoding: {clock.min():.1f} min")

    fit_idx, late_idx = X.index[day <= 7], X.index[(day > 7)]
    ctx = U.stratified_sample(y.loc[fit_idx], a.context, seed)
    Xe = X.loc[late_idx].sample(n=min(a.n_explain, len(late_idx)), random_state=seed)
    Xb = X.loc[ctx].sample(n=min(a.bg, len(ctx)), random_state=seed)
    feats = list(X.columns)
    M = len(feats)
    cidx = U.cat_indices(feats, info["cat_features"])
    print(f"context {len(ctx)} rows (days 1-7, pos rate {y.loc[ctx].mean():.3f}), explain {len(Xe)} "
          f"(days 8-9), background {len(Xb)}; {M} features, categorical idx {cidx}")

    clf = U.make_classifier(a.model_version, n_estimators=a.n_estimators, device=a.device,
                            seed=seed, cat_idx=cidx, fit_mode=a.fit_mode)
    t0 = time.time()
    clf.fit(U.to_numpy(X.loc[ctx]), y.loc[ctx].to_numpy())
    fit_s = time.time() - t0

    def f(A):
        return U.predict_pos(clf, np.asarray(A, dtype=np.float64), a.predict_batch)

    Ae, ye = U.to_numpy(Xe), y.loc[Xe.index].to_numpy()
    t0 = time.time()
    p_e = f(Ae)
    pred_s = time.time() - t0
    auc = float(roc_auc_score(ye, p_e)) if len(np.unique(ye)) == 2 else float("nan")
    print(f"TabPFN {a.model_version} fit {fit_s:.1f}s, predict {len(Ae)} rows {pred_s:.1f}s; "
          f"AUC on the explained rows (days 8-9) = {auc:.4f}")

    masker = shap.maskers.Independent(U.to_numpy(Xb), max_samples=len(Xb))
    explainer = shap.PermutationExplainer(f, masker, seed=seed)
    max_evals = a.n_perm * (2 * M + 1)
    vals, base = [], []
    t0 = time.time()
    for i in range(0, len(Ae), a.chunk):
        ex = explainer(Ae[i:i + a.chunk], max_evals=max_evals, silent=True)
        vals.append(np.asarray(ex.values))
        base.append(np.asarray(ex.base_values).reshape(-1))
        done = i + len(vals[-1])
        el = time.time() - t0
        print(f"  SHAP {done}/{len(Ae)} rows  {el / 60:.1f} min  ETA {el / done * (len(Ae) - done) / 60:.1f} min",
              flush=True)
    sv, base = np.concatenate(vals), np.concatenate(base)
    shap_s = time.time() - t0

    imp = (pd.DataFrame({"Feature": feats, "Mean|SHAP|": np.abs(sv).mean(axis=0)})
           .sort_values("Mean|SHAP|", ascending=False, kind="stable"))
    imp.to_csv(out, index=False)
    np.savez_compressed(out.with_name("tabpfn_shap_values.npz"), shap_values=sv.astype(np.float32),
                        base_values=base.astype(np.float32), X_explained=Ae.astype(np.float32),
                        y_explained=ye.astype(np.int8), p_explained=p_e.astype(np.float32),
                        row_index=np.asarray(Xe.index, dtype=np.int64), features=np.array(feats))
    # efficiency check: base + sum(SHAP) should reproduce P(delay) (exact for permutation SHAP)
    eff = float(np.max(np.abs(base + sv.sum(axis=1) - p_e)))
    meta = {"model": "TabPFN", "model_version": a.model_version, "n_estimators": a.n_estimators,
            "fit_mode": a.fit_mode, "target": cfg["run"]["target"], "seed": seed,
            "context": int(len(ctx)), "context_days": "1-7", "n_explain": int(len(Xe)),
            "explain_days": "8-9", "bg": int(len(Xb)), "n_perm": a.n_perm, "max_evals": max_evals,
            "explainer": "shap.PermutationExplainer + maskers.Independent", "output": "P(delay)",
            "auc_explained_rows": auc, "efficiency_max_abs_err": eff, "features": feats,
            "categorical_idx": cidx, "fit_s": fit_s, "predict_explained_s": pred_s,
            "shap_min": shap_s / 60, "total_min": clock.min(), "versions": U.versions(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    out.with_name("tabpfn_shap_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"SHAP {shap_s / 60:.1f} min; efficiency max |base + sum(SHAP) - p| = {eff:.2e}")
    print(f"-> {out}\n{imp.head(15).to_string(index=False)}")


if __name__ == "__main__":
    main()
