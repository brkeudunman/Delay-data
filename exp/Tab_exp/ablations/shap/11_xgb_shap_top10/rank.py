"""
rank.py — XGBoost's own SHAP ranking, mirroring the 02_2020_train extraction
============================================================================
02_2020_train ranks features by mean |SHAP| of an MLP. Here the explained model is
XGBoost, with the same day protocol and no leakage (as shap/10_catboost_check/rank.py):
  fit on a 10% sample of FL_DAY 1-7 (phase1_seed), early stopping on 10% of FL_DAY 8-9,
  mean |SHAP| (XGBoost exact TreeSHAP, pred_contribs) over ALL remaining FL_DAY 8-9 rows.
Params = 01b's Phase-1 XGBoost winner on all features (lr 0.03, depth 10, mcw 10, colsample 0.7).
Explains the margin (log-odds of P(delayed)); 02 explains hard labels.

Writes xgboost_shap_ranking.csv (Feature, Mean|SHAP|), read by this arm's config.yaml.

    uv run python exp/Tab_exp/ablations/shap/11_xgb_shap_top10/rank.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ABL = HERE.parents[1]
sys.path.insert(0, str(ABL))

from common import data as D  # noqa: E402
from common import gbdt  # noqa: E402
from common.features import build_features  # noqa: E402
from common.runner import load_config, parse_args  # noqa: E402

PARAMS = {"min_child_weight": 10, "max_depth": 10, "learning_rate": 0.03, "colsample_bytree": 0.7}
CHUNK = 100_000  # rows per pred_contribs call (bounds RAM; TreeSHAP is exact per row)
OUT = HERE / "xgboost_shap_ranking.csv"


def tree_shap(booster, X: pd.DataFrame, n_trees: int) -> np.ndarray:
    """Exact TreeSHAP of the margin over the first n_trees rounds, bias column dropped."""
    import xgboost as xgb
    parts, t0 = [], time.time()
    for i in range(0, len(X), CHUNK):
        dm = xgb.DMatrix(X.iloc[i:i + CHUNK])
        parts.append(booster.predict(dm, pred_contribs=True, iteration_range=(0, n_trees))[:, :-1])
        print(f"  TreeSHAP {min(i + CHUNK, len(X))}/{len(X)} rows, {time.time() - t0:.0f}s", flush=True)
    return np.vstack(parts)


def main():
    cfg = load_config(ABL / "baseline/01b_baseline_matched_training", parse_args([]))
    seed = cfg["run"]["phase1_seed"]
    tr, va, te, cat_cols, cont_cols, schema = D.load_splits(cfg)
    day = tr["FL_DAY"].copy()
    X, _, _, info = build_features(cfg, ABL / "baseline/01b_baseline_matched_training", tr, va, te,
                                   cat_cols, cont_cols, schema)
    y = tr[D.TARGET_COL]
    fit_idx = X.index[day <= 7]
    late_idx = X.index[day > 7]
    Xf = X.loc[fit_idx].sample(frac=0.1, random_state=seed)
    Xs = X.loc[late_idx].sample(frac=0.1, random_state=seed)
    Xe = X.loc[late_idx.difference(Xs.index)]
    print(f"fit {len(Xf)} rows (days 1-7), early-stop {len(Xs)}, explain {len(Xe)} (days 8-9, all)",
          flush=True)

    m = gbdt.XGBoostClassifier(cat_features=info["cat_features"], **PARAMS)
    t0 = time.time()
    m.fit(Xf, y.loc[Xf.index], X_val=Xs, y_val=y.loc[Xs.index], random_state=seed)
    print(f"fit {time.time() - t0:.0f}s, best iteration {m.best_iteration_}", flush=True)
    sv = tree_shap(m.model.get_booster(), Xe, m.best_iteration_ + 1)
    imp = pd.DataFrame({"Feature": Xe.columns, "Mean|SHAP|": np.abs(sv).mean(axis=0)})
    imp = imp.sort_values("Mean|SHAP|", ascending=False)
    imp.to_csv(OUT, index=False)
    print(f"best iteration {m.best_iteration_}; -> {OUT.name}\n{imp.head(15).to_string(index=False)}")


if __name__ == "__main__":
    main()
