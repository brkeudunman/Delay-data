"""
build_grid.py — the SHAP-model x LLM grid of fused feature rankings (arm 12).

Rows    = the model SHAP explains: MLP-SHAP 2020, CatBoost-SHAP, and XGBoost-SHAP (arm 11) /
          TabPFN-SHAP (arm 13) when their ranking files exist.
Columns = the LLM that ranks the features (LLM-Select / LLM-Score): qwen2.5:7b from arm 05
          (data-free, data-informed) plus every llm_rankings/<model_slug>_<variant>.csv from
          llm_rank.py.
Cell    = Reciprocal Rank Fusion of that SHAP ranking and that LLM ranking, equal weights,
          k = 60:  score(f) = 1/(k + rank_shap(f)) + 1/(k + rank_llm(f)).
Reference row / column: the pure rankings ("SHAP only" = that SHAP model's own top-10,
"LLM only" = that LLM's top-10), and all features.

Writes (re-running overwrites; deterministic):
  fused/<shap>__<llm>.csv     Feature, RRF_Score, rank_<shap>, rank_<llm>: the arm's input, e.g.
                              run.py --set features.importance_file=fused/<shap>__<llm>.csv
  grid/cells.csv              one row per cell incl. pure rankings: top-10, #cat/#cont, Jaccard
                              to its row's SHAP top-10 and its column's LLM top-10, duplicates
  grid/fused_top10.md         each cell's top-10 + the Jaccard-to-neighbours summary

    uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/build_grid.py [--k 60] [--top-n 10]
        [--llm-dir llm_rankings] [--data-info PATH/data_info_2020.yaml]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rankers as R  # noqa: E402

GRID_DIR = HERE / "grid"
ALL = "all_features"


def note(msg: str) -> None:
    print(f"  note: {msg}")


def jac(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else float("nan")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |"
              for r in df.itertuples(index=False, name=None)]
    return "\n".join(lines)


def build(k: float = R.RRF_K, top_n: int = 10, llm_dir: Path = R.LLM_DIR, data_info: str | None = None,
          out: Path = HERE, verbose: bool = True) -> pd.DataFrame:
    shap = {key: v for key, v in R.shap_rankers(note=note).items() if key in R.GRID_SHAP}
    llm = R.llm_rankers(llm_dir)
    labels = {key: lab for key, (lab, _) in {**shap, **llm}.items()}
    raw = {key: R.read_ranking(p) for key, (_, p) in {**shap, **llm}.items()}
    universe, uni_src = R.feature_universe(data_info, raw, note=note)
    ranked, report = R.restrict(raw, universe, labels)
    for r in report:
        note(r)
    cats = R.categorical_features(data_info)
    print(f"grid: {len(shap)} SHAP rows {list(shap)} x {len(llm)} LLM columns {list(llm)}; "
          f"RRF k={k:g}, top-{top_n}; universe {len(universe)} ({uni_src})")

    fdir, gdir = out / "fused", out / "grid"
    fdir.mkdir(parents=True, exist_ok=True)
    gdir.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(cell, kind, s, l, feats, file=""):
        top = list(feats) if kind == "all" else feats[:top_n]   # "all": the whole universe
        rows.append({"cell": cell, "kind": kind, "shap": s or "", "llm": l or "",
                     "shap_label": labels.get(s, "SHAP only" if kind == "llm_only" else "—"),
                     "llm_label": labels.get(l, "LLM only" if kind == "shap_only" else "—"),
                     "top10": ";".join(top),
                     "n_cat": sum(f in cats for f in top) if cats else None,
                     "n_cont": sum(f not in cats for f in top) if cats else None,
                     "jaccard_shap_only": round(jac(top, ranked[s][:top_n]), 4) if s else None,
                     "jaccard_llm_only": round(jac(top, ranked[l][:top_n]), 4) if l else None,
                     "importance_file": file})

    written = []
    for s in shap:
        for l in llm:
            fused = R.rrf(ranked, universe, {s: 1.0, l: 1.0}, k)
            name = R.cell_name(s, l)
            path = fdir / f"{name}.csv"
            fused.to_csv(path, index=False, float_format="%.8f")
            written.append(path.name)
            add(name, "fusion", s, l, fused["Feature"].tolist(), f"fused/{path.name}")
    for s in shap:
        add(R.cell_name(s, None), "shap_only", s, None, ranked[s], R.show(shap[s][1]))
    for l in llm:
        add(R.cell_name(None, l), "llm_only", None, l, ranked[l], R.show(llm[l][1]))
    add(ALL, "all", None, None, list(universe))
    cells = pd.DataFrame(rows)
    # identical top-10 sets are trained/screened once; record which cell each one duplicates
    first = {}
    cells["same_set_as"] = ""
    for i, r in cells.iterrows():
        key = frozenset(r["top10"].split(";"))
        if key in first:
            cells.at[i, "same_set_as"] = first[key]
        else:
            first[key] = r["cell"]
    # neighbours: other fusion cells in the same row (same SHAP) / column (same LLM)
    fus = cells[cells["kind"] == "fusion"]
    for i, r in fus.iterrows():
        mine = r["top10"].split(";")
        row_n = fus[(fus["shap"] == r["shap"]) & (fus.index != i)]["top10"]
        col_n = fus[(fus["llm"] == r["llm"]) & (fus.index != i)]["top10"]
        cells.at[i, "mean_jaccard_row_neighbours"] = (round(row_n.map(lambda t: jac(mine, t.split(";"))).mean(), 4)
                                                      if len(row_n) else None)
        cells.at[i, "mean_jaccard_col_neighbours"] = (round(col_n.map(lambda t: jac(mine, t.split(";"))).mean(), 4)
                                                      if len(col_n) else None)
    cells.to_csv(gdir / "cells.csv", index=False)
    # fused/ mirrors the current grid exactly: a cell whose ranker no longer exists (file removed or
    # replaced) is deleted, never left behind to be trained by mistake. Rebuilding restores it.
    stale = sorted(p for p in fdir.glob("*__*.csv") if p.name not in written)
    for p in stale:
        p.unlink()
    if stale:
        note(f"removed stale fused cells (ranker missing now): {[p.name for p in stale]}")

    # markdown
    md = ["# Arm 12 — SHAP x LLM fusion grid (generated by `build_grid.py`)\n",
          f"Cell = RRF (k = {k:g}, equal weights) of the row's SHAP ranking and the column's LLM "
          f"ranking; top-{top_n} shown. Feature universe ({len(universe)}): {uni_src}. "
          "Pure rankings are the reference row/column. Pick a cell with `screen_grid.py` "
          "(validation days only), then train it: `run.py --set features.importance_file=fused/<cell>.csv`.\n"]
    md += [f"- {x}" for x in report] + [""]
    md.append(f"## Top-{top_n} per cell\n")
    for s in list(shap) + [None]:
        for l in list(llm) + [None]:
            sub = cells[(cells["shap"] == (s or "")) & (cells["llm"] == (l or ""))]
            if sub.empty or (s is None and l is None):
                continue
            r = sub.iloc[0]
            head = (f"{labels[s]} × {labels[l]}" if s and l else
                    f"{labels[s]} only" if s else f"{labels[l]} only")
            mix = f" ({r['n_cat']} cat + {r['n_cont']} cont)" if pd.notna(r["n_cat"]) else ""
            dup = f" — same set as `{r['same_set_as']}`" if r["same_set_as"] else ""
            md.append(f"- **{head}** `{r['cell']}`{mix}{dup}: {', '.join(r['top10'].split(';'))}")
    md += ["", "## Jaccard to neighbours (top-10 sets)\n",
           "`vs SHAP only` / `vs LLM only`: overlap with the two inputs' own top-10. Row / column "
           "neighbours: mean overlap with the other fused cells of the same SHAP row / LLM column "
           "(high = the cell is driven by that shared input).\n"]
    t = cells[cells["kind"] == "fusion"][["cell", "jaccard_shap_only", "jaccard_llm_only",
                                         "mean_jaccard_row_neighbours", "mean_jaccard_col_neighbours", "same_set_as"]]
    md.append(md_table(t.rename(columns={"jaccard_shap_only": "vs SHAP only", "jaccard_llm_only": "vs LLM only",
                                         "mean_jaccard_row_neighbours": "row neighbours",
                                         "mean_jaccard_col_neighbours": "col neighbours",
                                         "same_set_as": "same set as"})))
    (gdir / "fused_top10.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if verbose:
        show = cells[["cell", "kind", "n_cat", "n_cont", "jaccard_shap_only", "jaccard_llm_only", "same_set_as"]]
        print(show.to_string(index=False))
        print(f"wrote {len(written)} fused/*.csv, grid/cells.csv, grid/fused_top10.md")
    return cells


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SHAP-model x LLM grid of fused rankings (arm 12).")
    ap.add_argument("--k", type=float, default=R.RRF_K)
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--llm-dir", default=str(R.LLM_DIR), help="folder with llm_rank.py outputs")
    ap.add_argument("--data-info", help="path to data_info_2020.yaml (default: as build_matrices.py)")
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args(argv)
    build(a.k, a.top_n, Path(a.llm_dir), a.data_info, Path(a.out_dir).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
