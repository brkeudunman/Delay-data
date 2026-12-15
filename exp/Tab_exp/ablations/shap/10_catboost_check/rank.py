"""
rank.py — CatBoost's own SHAP ranking (T3), mirroring the 02_2020_train extraction
==================================================================================
02_2020_train ranks features by mean |SHAP| of an MLP. Here the explained model is
CatBoost, with the same day protocol and no leakage:
  fit on a 10% sample of FL_DAY 1-7 (phase1_seed), early stopping on 10% of FL_DAY 8-9,
  mean |SHAP| (CatBoost TreeSHAP) over 20,000 rows of FL_DAY 8-9.
Params = 01b's Phase-1 CatBoost winner on all features (lr 0.03, depth 6, l2 1, rsm 0.7).

Writes catboost_shap_ranking.csv (Feature, Mean|SHAP|), read by this arm's config.yaml.

    uv run python exp/Tab_exp/ablations/shap/10_catboost_check/rank.py
"""
import sys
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

PARAMS = {"rsm": 0.7, "learning_rate": 0.03, "l2_leaf_reg": 1, "depth": 6}
N_EXPLAIN = 20_000
OUT = HERE / "catboost_shap_ranking.csv"


def main():
    from catboost import Pool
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
    Xe = X.loc[late_idx.difference(Xs.index)].sample(n=N_EXPLAIN, random_state=seed)
    print(f"fit {len(Xf)} rows (days 1-7), early-stop {len(Xs)}, explain {len(Xe)} (days 8-9)")

    m = gbdt.CatBoostClassifier(cat_features=info["cat_features"], **PARAMS)
    m.fit(Xf, y.loc[Xf.index], X_val=Xs, y_val=y.loc[Xs.index], random_state=seed)
    cats = [c for c in info["cat_features"] if c in Xe.columns]
    sv = m.model.get_feature_importance(Pool(Xe, cat_features=cats), type="ShapValues")[:, :-1]
    imp = pd.DataFrame({"Feature": Xe.columns, "Mean|SHAP|": np.abs(sv).mean(axis=0)})
    imp = imp.sort_values("Mean|SHAP|", ascending=False)
    imp.to_csv(OUT, index=False)
    print(f"best iteration {m.best_iteration_}; -> {OUT.name}\n{imp.head(15).to_string(index=False)}")


if __name__ == "__main__":
    main()
