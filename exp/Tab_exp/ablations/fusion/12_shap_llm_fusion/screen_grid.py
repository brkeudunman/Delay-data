"""
screen_grid.py — pick a SHAP x LLM grid cell WITHOUT touching the test set.

For every top-10 of grid/cells.csv (fused cells, the pure SHAP / LLM rankings, all features):
fit one GBDT (default XGBoost) with 01b's Phase-1 parameters
(baseline/01b_baseline_matched_training/best_params.json, key "<model>|<target>|-") on a stratified
`--frac` (10 %) sample of the train days (FL_DAY <= 9), early-stop on a `val_frac` (10 %) sample of
the validation days (FL_DAY 10-12), and score ROC-AUC on the REMAINING 90 % of the validation
days (disjoint from the early-stopping rows). The test days (FL_DAY > 12) are split off by
common.data.load_splits and dropped right away: never scored, never used for selection.

Data handling is the runner's: common.data.load_splits (same rows, dropna, temporal split) and
common.features.build_features in mode "all" (train-fitted label maps + StandardScaler). Every
fitted transform is per column, so one encoded frame serves all feature sets: a subset's
columns are exactly what the runner builds for that subset (same column order, too).

Writes:
  grid/screening_val_auc.csv     one row per (cell, seed)
  grid/screening_summary.csv     one row per cell: mean / std over seeds, Δ vs all features
  grid/SCREENING.md              ranking, best cell(s), commands to run the full ablation
  figures/screening_val_auc.png  rows = SHAP model (+ "LLM only"), cols = LLM (+ "SHAP only")

    uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/screen_grid.py [--seeds 42,43,44]
        [--model XGBoost|LightGBM|CatBoost] [--frac 0.1] [--data-dir DIR] [--target abs]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rankers as R  # noqa: E402
import build_grid as G  # noqa: E402
from plots import DIV, TwoSlopeNorm, heatmap  # noqa: E402

sys.path.insert(0, str(R.ABL))
from common import data as D  # noqa: E402
from common import gbdt  # noqa: E402
from common.features import build_features  # noqa: E402

PARAMS_FILE = R.ABL / "baseline/01b_baseline_matched_training/best_params.json"
ALL_LABEL, SHAP_ONLY, LLM_ONLY = "all features", "SHAP only", "LLM only"


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_cfg(target: str, data_dir: str | None) -> dict:
    """base_config <- arm config.yaml, as common.runner.load_config merges them (no torch import)."""
    cfg = _merge(R.base_config(), yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8")))
    cfg["run"]["target"] = target
    if data_dir:
        cfg["paths"]["data_dir"] = data_dir
    return cfg


def encoded_frames(cfg: dict):
    """Train / val features of ALL columns, encoded exactly as the runner does; test dropped."""
    df_train, df_val, df_test, cat_cols, cont_cols, schema = D.load_splits(cfg)
    n_test = len(df_test)
    del df_test  # never used: screening must not see the test days
    cfg_all = copy.deepcopy(cfg)
    cfg_all["features"] = {**cfg["features"], "mode": "all"}
    dummy = df_val.iloc[:1].copy()  # build_features encodes a third split; a 1-row stand-in, unused
    X_tr, X_va, _, info = build_features(cfg_all, HERE, df_train, df_val, dummy, cat_cols, cont_cols, schema)
    return (X_tr, df_train[D.TARGET_COL].to_numpy(), X_va, df_val[D.TARGET_COL].to_numpy(),
            info["cat_features"], n_test)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Screen the arm-12 grid on the validation days (no test).")
    ap.add_argument("--seeds", default="42", help="comma-separated, e.g. 42,43,44")
    ap.add_argument("--model", default="XGBoost", choices=list(gbdt.MODELS))
    ap.add_argument("--frac", type=float, default=0.1, help="share of the train days to fit on (stratified)")
    ap.add_argument("--target", default="abs", choices=D.TARGETS[:2])
    ap.add_argument("--data-dir", help="folder with Flight_tab_2020.csv + data_info_2020.yaml")
    ap.add_argument("--llm-dir", default=str(R.LLM_DIR))
    ap.add_argument("--report-only", action="store_true",
                    help="no fitting: rebuild summary, heatmap and SCREENING.md from grid/screening_val_auc.csv")
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",")]
    gdir, fdir = HERE / "grid", HERE / "figures"

    print("== grid (build_grid.py)")
    cells = G.build(llm_dir=Path(a.llm_dir), verbose=False)
    params = json.loads(PARAMS_FILE.read_text())[f"{a.model}|{a.target}|-"]["params"]
    print(f"   {len(cells)} cells, {cells['same_set_as'].eq('').sum()} distinct top-10 sets; "
          f"{a.model} params from 01b: {params}")

    cfg = load_cfg(a.target, a.data_dir)
    val_frac = cfg["training"]["val_frac"]
    t0 = time.time()
    if a.report_only:
        long = pd.read_csv(gdir / "screening_val_auc.csv", keep_default_na=False)
        seeds = sorted(long["seed"].unique().tolist())
        a.model, a.frac = long["model"].iloc[0], float(long["frac"].iloc[0])
        params = json.loads(PARAMS_FILE.read_text())[f"{a.model}|{a.target}|-"]["params"]
    else:
        long = screen(a, cfg, cells, params, seeds, val_frac, t0)
        long.to_csv(gdir / "screening_val_auc.csv", index=False, float_format="%.6f")
    return report(a, long, cells, params, seeds, val_frac, gdir, fdir, t0)


def screen(a, cfg, cells, params, seeds, val_frac, t0) -> pd.DataFrame:
    print(f"== loading {cfg['data']['file']} from {cfg['paths']['data_dir']} ...", flush=True)
    X_tr, y_tr, X_va, y_va, cat_features, n_test = encoded_frames(cfg)
    print(f"   train {len(X_tr)} / val {len(X_va)} rows ({time.time() - t0:.0f}s); "
          f"{n_test} test rows dropped unused", flush=True)

    rows = []
    for seed in seeds:
        tr_idx, _ = train_test_split(np.arange(len(X_tr)), train_size=a.frac, stratify=y_tr, random_state=seed)
        es = X_va.sample(frac=val_frac, random_state=seed).index   # early stopping, like the runner
        sc_mask = ~X_va.index.isin(es)                               # scoring: the other val rows
        es_mask = ~sc_mask
        print(f"== seed {seed}: fit {len(tr_idx)}, early-stop {es_mask.sum()}, score {sc_mask.sum()} val rows")
        done = {}
        for _, c in cells.iterrows():
            feats = c["top10"].split(";")
            key = frozenset(feats)
            if key in done:
                auc, best_it, secs = done[key]
            else:
                cols = [col for col in X_tr.columns if col in key]   # runner order: cat then cont
                ts = time.time()
                m = gbdt.MODELS[a.model](cat_features=[f for f in cat_features if f in key], **params)
                m.fit(X_tr.iloc[tr_idx][cols], y_tr[tr_idx], X_val=X_va.loc[es_mask, cols],
                      y_val=y_va[es_mask], random_state=seed)
                auc = float(roc_auc_score(y_va[sc_mask], m.predict_proba(X_va.loc[sc_mask, cols])[:, 1]))
                best_it, secs = m.best_iteration_, time.time() - ts
                done[key] = (auc, best_it, secs)
                print(f"   {c['cell']:<45} val AUC {auc:.4f}  (best it {best_it}, {secs:.0f}s)", flush=True)
            rows.append({"cell": c["cell"], "kind": c["kind"], "shap": c["shap"], "llm": c["llm"],
                         "shap_label": c["shap_label"], "llm_label": c["llm_label"], "seed": seed,
                         "model": a.model, "frac": a.frac, "n_features": len(feats), "val_auc": auc,
                         "best_iteration": best_it, "same_set_as": c["same_set_as"]})
    return pd.DataFrame(rows)


def report(a, long, cells, params, seeds, val_frac, gdir, fdir, t0) -> int:
    g = long.groupby("cell", sort=False)
    summ = g[["kind", "shap", "llm", "shap_label", "llm_label", "same_set_as", "top10"]
             if "top10" in long else ["kind", "shap", "llm", "shap_label", "llm_label", "same_set_as"]].first()
    summ["val_auc"] = g["val_auc"].mean()
    summ["val_auc_std"] = g["val_auc"].std()
    summ["n_seeds"] = g["seed"].nunique()
    ref = summ.loc[G.ALL, "val_auc"]
    summ["delta_vs_all"] = summ["val_auc"] - ref
    summ["top10"] = cells.set_index("cell").loc[summ.index, "top10"]
    summ = summ.reset_index()
    summ.to_csv(gdir / "screening_summary.csv", index=False, float_format="%.6f")

    # heatmap: rows SHAP model + "LLM only", columns LLM + "SHAP only"; corner = all features
    s_keys = list(dict.fromkeys(summ.loc[summ["kind"] == "fusion", "shap"]))
    l_keys = list(dict.fromkeys(summ.loc[summ["kind"] == "fusion", "llm"]))
    lab = dict(zip(summ["shap"], summ["shap_label"])) | dict(zip(summ["llm"], summ["llm_label"]))
    idx = [lab[s] for s in s_keys] + [LLM_ONLY]
    col = [lab[l] for l in l_keys] + [SHAP_ONLY]
    val = pd.DataFrame(np.nan, index=idx, columns=col)
    by = summ.set_index("cell")
    for s in s_keys:
        for l in l_keys:
            val.loc[lab[s], lab[l]] = by.loc[R.cell_name(s, l), "val_auc"]
        val.loc[lab[s], SHAP_ONLY] = by.loc[R.cell_name(s, None), "val_auc"]
    for l in l_keys:
        val.loc[LLM_ONLY, lab[l]] = by.loc[R.cell_name(None, l), "val_auc"]
    val.loc[LLM_ONLY, SHAP_ONLY] = ref
    delta = val - ref
    annot = val.map(lambda v: "—" if pd.isna(v) else f"{v:.4f}")
    annot.loc[LLM_ONLY, SHAP_ONLY] = f"{ref:.4f}\n(all features)"
    lim = max(0.005, float(np.nanmax(np.abs(delta.to_numpy()))))
    seeds_txt = ",".join(map(str, seeds))
    heatmap(delta, fdir / "screening_val_auc.png",
            f"Screening: validation-day AUC of each top-10 ({a.model}, {a.frac:g} of train, "
            f"{'seeds' if len(seeds) > 1 else 'seed'} {seeds_txt})",
            DIV, TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim), "val AUC − all features",
            annot=annot, subtitle="rows: model SHAP explains; columns: LLM ranker; cell: RRF (k=60) fusion of the two.\n"
            "Last row / column: the pure rankings. Validation days only; test days never used.",
            cell_w=1.45, cell_h=0.55)
    val.to_csv(gdir / "screening_matrix.csv", float_format="%.6f")

    # markdown
    fus = summ[summ["kind"] == "fusion"].sort_values("val_auc", ascending=False)
    best = fus.iloc[0]
    pure_s = by.loc[R.cell_name(best["shap"], None), "val_auc"]
    pure_l = by.loc[R.cell_name(None, best["llm"]), "val_auc"]
    noise = (long[long["same_set_as"] == ""].groupby("cell")["val_auc"].std().mean()
             if len(seeds) > 1 else None)
    rank = summ.sort_values("val_auc", ascending=False)[["cell", "kind", "val_auc", "val_auc_std", "delta_vs_all",
                                                         "same_set_as", "top10"]].copy()
    rank["val_auc"] = rank["val_auc"].map("{:.4f}".format)
    rank["val_auc_std"] = rank["val_auc_std"].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    rank["delta_vs_all"] = rank["delta_vs_all"].map("{:+.4f}".format)
    rank["top10"] = rank["top10"].str.replace(";", ", ")
    cmd = "uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/run.py"
    md = [f"# Arm 12 — grid screening on the validation days (generated by `screen_grid.py`)\n",
          f"{a.model} with 01b's Phase-1 params `{params}`, fit on a stratified {a.frac:g} of the "
          f"train days, early stopping on {val_frac:g} of the validation days (FL_DAY 10–12), "
          f"AUC on the other {1 - val_frac:g} of the validation days. Seeds: {seeds_txt}. "
          "The test days are never scored or used. Heatmap: `../figures/screening_val_auc.png`.\n",
          "## Best fused cell\n",
          f"**`{best['cell']}`** ({best['shap_label']} × {best['llm_label']}): val AUC "
          f"{best['val_auc']:.4f} vs its inputs alone {pure_s:.4f} (SHAP only) / {pure_l:.4f} "
          f"(LLM only) and all features {ref:.4f}.\n",
          f"Top-10: {best['top10'].replace(';', ', ')}.\n",
          (f"Seed noise: mean std over seeds of a cell = {noise:.4f}; treat gaps below ~2x that as ties. "
           if noise is not None else
           "One seed: differences below ~0.002 AUC are within typical seed noise (0.001–0.010 on "
           "test, T-noise); rerun with `--seeds 42,43,44` before relying on a small margin. ") +
          f"The screen uses one model ({a.model}); SHAP rankings are model-specific (T3), so a cell "
          "chosen for XGBoost may not be the best for the deep models.\n",
          "## All cells (sorted by val AUC)\n", G.md_table(rank), "",
          "## Run the full ablation on a chosen cell\n",
          "Results are keyed by the file stem (`extraction` = cell name), so cells never collide in "
          "`results.csv`, `best_params.json` or `predictions/`.\n", "```bash",
          f'M="--models MLP,AutoInt,ResNet,FTTransformer,LightGBM,XGBoost,CatBoost"',
          f"{cmd} $M --seed 42 --set features.importance_file=fused/{best['cell']}.csv",
          f"{cmd} $M --seed 43 --reuse-params --set features.importance_file=fused/{best['cell']}.csv   # and 44",
          f"{cmd} $M --seed 42 --reuse-params --set features.importance_file=fused/{best['cell']}.csv "
          "--set training.phase2_frac=1.0", "```",
          "Pure rows / columns already have arms: MLP-SHAP only = 02, CatBoost-SHAP only = "
          "followups/10, XGBoost-SHAP only = 11, TabPFN-SHAP only = 13, qwen2.5:7b only = 06; a pure "
          "ranking of a new LLM can be run here with `--set features.importance_file=llm_rankings/<model>_<variant>.csv`."]
    (gdir / "SCREENING.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + val.round(4).to_string())
    print(f"\nbest fused cell: {best['cell']} val AUC {best['val_auc']:.4f} "
          f"(SHAP only {pure_s:.4f}, LLM only {pure_l:.4f}, all {ref:.4f})")
    print(f"wrote grid/screening_val_auc.csv, grid/screening_summary.csv, grid/screening_matrix.csv, "
          f"grid/SCREENING.md, figures/screening_val_auc.png ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
