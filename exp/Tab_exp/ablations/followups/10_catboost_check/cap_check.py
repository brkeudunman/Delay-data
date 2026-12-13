"""
cap_check.py — does the GBDT iteration cap (common/gbdt.MAX_ROUNDS) bind at phase2_frac 1.0?
============================================================================================
Refits one GBDT on all features (01b, its Phase-1 params, seed 42, phase2_frac 1.0) with a
chosen cap and prints AUC and the best iteration. best_iteration ~= cap - 1 means early
stopping never fired: the model was cut off, not converged.

    uv run python exp/Tab_exp/ablations/followups/10_catboost_check/cap_check.py LightGBM 2000
    uv run python exp/Tab_exp/ablations/followups/10_catboost_check/cap_check.py CatBoost 10000

Results 2026-12-06 are in README.md.
"""
import json
import sys
import time
from pathlib import Path

ABL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ABL))
from common import data as D, gbdt  # noqa: E402
from common.features import build_features  # noqa: E402
from common.metrics import evaluate  # noqa: E402
from common.runner import load_config, parse_args  # noqa: E402


def main(name: str, cap: int):
    gbdt.MAX_ROUNDS = cap
    arm = ABL / "01b_baseline_matched_training"
    cfg = load_config(arm, parse_args(["--seed", "42", "--set", "training.phase2_frac=1.0"]))
    t = cfg["training"]
    tr, va, te, cc, cn, sc = D.load_splits(cfg)
    X, Xv, Xt, info = build_features(cfg, arm, tr, va, te, cc, cn, sc)
    y, yv, yt = (d[D.TARGET_COL] for d in (tr, va, te))
    Xv2 = Xv.sample(frac=t["val_frac"], random_state=42)  # = runner Phase-2 val sample
    p = json.loads((arm / "best_params.json").read_text())[f"{name}|abs|-"]["params"]
    t0 = time.time()
    m = gbdt.MODELS[name](cat_features=info["cat_features"], **p)
    m.fit(X, y, X_val=Xv2, y_val=yv.loc[Xv2.index], random_state=42)
    r = evaluate(m, Xt, yt, 2, chunk=t["predict_chunk"], batch_size=t["batch_size"])
    print(f"{name} {p} cap {cap}: auc {r['auc']:.4f} best_iter {m.best_iteration_} "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else gbdt.MAX_ROUNDS)
