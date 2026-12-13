"""
find_degenerate.py — list training runs that collapsed to a constant prediction
=========================================================================
A deep model sometimes never leaves the prior: its training loss stays at the entropy of
the base rate and every test row gets (almost) the same probability, so AUC ≈ 0.5. Seen
for FT-Transformer in arm 03 (10 layers, lr 1e-3, d_model 128): one `abs` run and three
`late` runs. Such a run measures a failed optimisation, not the feature set, so it is
excluded from means, deltas and paired tests (aggregate.py, paired_test.py) and listed
in ABLATIONS.md.

Criterion: std of the saved test probabilities < STD_TOL. Healthy runs in this study have
std >= 0.014; the collapsed ones <= 1e-4. Re-running only the collapsed seeds would
re-roll the failures until they pass, so they are not replaced.

Scans <arm>/predictions/*.npy (gitignored) and writes the committed registry
aggregate/degenerate_runs.csv, which aggregate.py / paired_test.py read.

    uv run python exp/Tab_exp/ablations/aggregate/find_degenerate.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ABLATIONS = HERE.parent
sys.path.insert(0, str(ABLATIONS))
from paired_test import FNAME  # noqa: E402

STD_TOL = 1e-3
REGISTRY = HERE / "degenerate_runs.csv"
COLS = ["source", "model", "seed", "target", "phase2_frac", "extraction", "pred_std"]


def main():
    rows, n = [], 0
    for f in sorted(ABLATIONS.glob("*/predictions/*.npy")) + sorted(ABLATIONS.glob("followups/*/predictions/*.npy")):
        mt = FNAME.match(f.name)
        if not mt:
            continue
        p = np.load(f).astype(np.float64)
        p = p[:, -1] if p.ndim == 2 else p
        n += 1
        sd = float(p.std())
        if sd < STD_TOL:
            rows.append({"source": f.parent.parent.relative_to(ABLATIONS).as_posix(), "model": mt["model"], "seed": int(mt["seed"]),
                         "target": mt["target"], "phase2_frac": float(mt["p2"]), "extraction": mt["ext"],
                         "pred_std": sd})
    out = pd.DataFrame(rows, columns=COLS).sort_values(COLS[:6]) if rows else pd.DataFrame(columns=COLS)
    out.to_csv(REGISTRY, index=False)
    print(f"scanned {n} prediction files; {len(out)} degenerate (std < {STD_TOL}) -> {REGISTRY.name}")
    if len(out):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
