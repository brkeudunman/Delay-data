"""
build_matrices.py — SHAP vs LLM ranking matrices, the model x feature-set AUC matrix, and one
configurable SHAP + LLM fusion (fusion.yaml) shown next to its inputs. No training, no data CSV:
only the ranking CSVs, data_info_2020.yaml (feature universe) and the arms' results.csv files.
The full SHAP-model x LLM grid of fused rankings is build_grid.py.

Writes (re-running overwrites them; deterministic):
  matrices/fusion_ranking.csv          RRF ranking of fusion.yaml (Feature, RRF_Score, rank_<ranker>...)
  matrices/rank_matrix.csv             feature x ranker: rank position (1 = most important)
  matrices/spearman_matrix.csv         ranker x ranker Spearman rho (features ranked by both)
  matrices/jaccard_top10_matrix.csv    ranker x ranker top-10 overlap |A n B| / |A u B|
  matrices/jaccard_top5_matrix.csv     same at top-5
  matrices/auc_matrix_p0.1.csv         feature-set arm x model: mean test AUC over seeds 42/43/44
  matrices/auc_matrix_p1.0.csv         (target abs; collapsed runs excluded)
  matrices/auc_long.csv                same cells with std and n_seeds
  matrices/MATRICES.md                 all of the above as markdown (+ † for capped GBDTs, T6)
  figures/*.png                        one heatmap per matrix

    uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/build_matrices.py
        [--fusion fusion.yaml] [--data-info PATH/data_info_2020.yaml] [--llm-dir DIR] [--out-dir DIR]

Rankers: every SHAP ranker and every LLM ranker of rankers.py (qwen2.5:7b from arm 05 plus
llm_rankings/*.csv from llm_rank.py). Optional rankers (XGBoost-SHAP from arm 11, TabPFN-SHAP from
arm 13) and AUC rows (arms 11, 12 = one row per fused cell trained, 13) are used only when their
files exist; missing ones are skipped with a note.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rankers as R  # noqa: E402
from plots import DIV, SEQ, TwoSlopeNorm, heatmap, plt  # noqa: E402

ABL = R.ABL
sys.path.insert(0, str(ABL))
import aggregate as agg  # noqa: E402  (module level is constants + defs only; main() is guarded)

FUSED_FILE = "fusion_ranking.csv"   # in matrices/
TARGET = "abs"
SEEDS = (42, 43, 44)
P2_FRACS = (0.1, 1.0)

FUSED_KEY, FUSED_LABEL = "rrf_fusion", "RRF fusion.yaml"

# AUC matrix rows: (label, arm folder or glob under ABL, extraction or None = the only one, required)
AUC_ROWS = [
    ("01b all features", "baseline/01b_baseline_matched_training", None, True),
    ("02 MLP-SHAP top-10", "shap/02_shap_only", "02_2020_train", True),
    ("02b MLP-SHAP top-5", "shap/02b_shap_top5", "02_2020_train", True),
    ("06 LLM top-10", "llm/06_llm_top10", None, True),
    ("06.1 LLM top-5 data-free", "llm/06_1_llm_top5_datafree", None, True),
    ("06.2 LLM top-5 data-informed", "llm/06_2_llm_top5_datainformed", None, True),
    ("10 CatBoost-SHAP top-10", "shap/10_catboost_check", None, True),
    ("11 XGBoost-SHAP top-10", "11_*", None, False),
    ("12 fusion", "fusion/12_shap_llm_fusion", "*", False),   # "*": one row per extraction (= grid cell)
    ("13 TabPFN-SHAP top-10", "13_*", None, False),
]
REF_ROW = "01b all features"

def note(msg: str) -> None:
    print(f"  note: {msg}")


# ── rankers ──────────────────────────────────────────────────────────────────
def load_rankings(llm_dir: Path = R.LLM_DIR) -> tuple[dict[str, list[str]], dict[str, str], list[str]]:
    """All SHAP and LLM rankers: key -> features in file order; key -> label; skipped labels."""
    out, labels, skipped = {}, {}, []
    shap = R.shap_rankers(note=lambda m: (note(m), skipped.append(m)))
    for key, (label, p) in {**shap, **R.llm_rankers(llm_dir)}.items():
        df = pd.read_csv(p)
        score_col = next((c for c in df.columns if c != "Feature"), None)
        if score_col is not None and pd.api.types.is_numeric_dtype(df[score_col]):
            if not df[score_col].is_monotonic_decreasing:
                note(f"{label}: {score_col} is not sorted descending; using file order (as the runner does)")
        out[key], labels[key] = df["Feature"].astype(str).tolist(), label
        print(f"  ranker {label:26s} {R.show(p)} ({len(df)} rows)")
    return out, labels, skipped


def rank_matrix(ranked: dict[str, list[str]], universe: list[str], labels: dict[str, str]) -> pd.DataFrame:
    m = pd.DataFrame(index=universe, columns=[labels[k] for k in ranked], dtype=float)
    for k, feats in ranked.items():
        for i, f in enumerate(feats, start=1):
            m.loc[f, labels[k]] = i
    m.index.name = "Feature"
    first = m.columns[0]
    return m.sort_values([first] + list(m.columns[1:]), na_position="last")


# ── fusion ───────────────────────────────────────────────────────────────────
def load_fusion(path: Path, available: dict) -> dict:
    f = yaml.safe_load(path.read_text(encoding="utf-8"))["fusion"]
    f["k"] = float(f.get("k", R.RRF_K))
    f["top_n"] = int(f.get("top_n", 10))
    for r in f["rankers"]:
        r["name"] = R.ALIASES.get(r["name"], r["name"])
        if r["name"] not in available:
            raise SystemExit(f"fusion ranker {r['name']!r} not available; choose from {list(available)}")
        r["weight"] = float(r.get("weight", 1.0))
    return f


# ── ranking comparisons ──────────────────────────────────────────────────────
def spearman_matrix(rm: pd.DataFrame) -> pd.DataFrame:
    cols = list(rm.columns)
    out = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            ok = rm[a].notna() & rm[b].notna()
            out.loc[a, b] = (float(spearmanr(rm.loc[ok, a], rm.loc[ok, b]).statistic)
                             if ok.sum() > 2 else np.nan)
    return out


def jaccard_matrix(rm: pd.DataFrame, k: int) -> pd.DataFrame:
    tops = {c: set(rm.index[rm[c] <= k]) for c in rm.columns}
    out = pd.DataFrame(index=rm.columns, columns=rm.columns, dtype=float)
    for a in rm.columns:
        for b in rm.columns:
            u = tops[a] | tops[b]
            out.loc[a, b] = len(tops[a] & tops[b]) / len(u) if u else np.nan
    return out


# ── AUC matrix ───────────────────────────────────────────────────────────────
def resolve_arm(pattern: str) -> Path | None:
    hits = sorted(p.parent for p in ABL.glob(f"{pattern}/results.csv"))
    hits += sorted(p.parent for p in ABL.glob(f"followups/{pattern}/results.csv")) if "*" in pattern else []
    return hits[0] if hits else None


def load_auc() -> tuple[pd.DataFrame, list[str]]:
    """Seed-level AUC rows of the AUC_ROWS arms, target abs, collapsed runs removed via
    aggregate.drop_degenerate (aggregate/degenerate_runs.csv)."""
    frames, notes = [], []
    for label, pattern, ext, required in AUC_ROWS:
        arm_dir = resolve_arm(pattern)
        if arm_dir is None:
            msg = f"AUC row {label!r} skipped: no {pattern}/results.csv yet"
            if required:
                raise SystemExit(msg)
            note(msg)
            notes.append(msg)
            continue
        df = pd.read_csv(arm_dir / "results.csv")
        df["source"] = arm_dir.relative_to(ABL).as_posix()
        df = df[(df["target"] == TARGET) & df["seed"].isin(SEEDS)]
        exts = sorted(df["extraction"].astype(str).unique())
        if ext == "*":  # one row per extraction (arm 12: one per fused grid cell)
            for e in exts:
                frames.append(df[df["extraction"].astype(str) == e].assign(row=f"{label} {e}"))
            continue
        if ext is None and len(exts) > 1:
            ext = df["extraction"].astype(str).value_counts().idxmax()
            msg = f"AUC row {label!r}: several extractions {exts}, using {ext!r}"
            note(msg)
            notes.append(msg)
        if ext is not None:
            df = df[df["extraction"].astype(str) == ext]
        if df.empty:
            msg = f"AUC row {label!r} skipped: no target={TARGET} rows in {df.get('source', pattern)}"
            note(msg)
            notes.append(msg)
            continue
        frames.append(df.assign(row=label))
    df = pd.concat(frames, ignore_index=True)
    if df["test_hash"].nunique() != 1:
        raise SystemExit(f"rows are not on one test set: test_hash {df['test_hash'].unique()}")
    n0 = len(df)
    df = agg.drop_degenerate(df)
    if len(df) < n0:
        notes.append(f"{n0 - len(df)} collapsed run(s) excluded (aggregate/degenerate_runs.csv)")
    return df, notes


def auc_tables(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["row", "phase2_frac", "model"])
    long = g["auc"].agg(["mean", "std"]).join(g["seed"].nunique().rename("n_seeds")).reset_index()
    order = {lab: i for i, (lab, *_rest) in enumerate(AUC_ROWS)}
    for r in long["row"].unique():  # expanded rows ("12 fusion <cell>") sort with their arm
        order.setdefault(r, next((i for lab, i in order.items() if r.startswith(lab + " ")), 99))
    mord = {m: i for i, m in enumerate(agg.MODELS)}
    long["_r"], long["_m"] = long["row"].map(order), long["model"].map(mord).fillna(99)
    return long.sort_values(["phase2_frac", "_r", "row", "_m"]).drop(columns=["_r", "_m"]).reset_index(drop=True)


def auc_pivot(long: pd.DataFrame, p2: float, value: str = "mean") -> pd.DataFrame:
    sub = long[np.isclose(long["phase2_frac"], p2)]
    rows = list(dict.fromkeys(sub["row"]))  # already in AUC_ROWS order (auc_tables)
    cols = [m for m in agg.MODELS if m in set(sub["model"])]
    return sub.pivot(index="row", columns="model", values=value).reindex(index=rows, columns=cols)


def auc_cell_text(m, s, n, model, p2) -> str:
    if pd.isna(m):
        return "—"
    txt = f"{m:.4f}" if n < 2 or pd.isna(s) else f"{m:.4f} ± {s:.4f}"
    if n < agg.MIN_SEEDS:
        txt += f" (n={int(n)})"
    return agg.cap(txt, model, p2)


# ── main ─────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fusion", default=str(HERE / "fusion.yaml"), help="fusion settings (default: ./fusion.yaml)")
    ap.add_argument("--data-info", help="path to data_info_2020.yaml (default: base_config paths.data_dir, "
                                        "then Datasets/Aeolus/Flight_Tab/Tab/)")
    ap.add_argument("--llm-dir", default=str(R.LLM_DIR), help="folder with llm_rank.py outputs")
    ap.add_argument("--out-dir", default=str(HERE), help="where to write (default: this arm folder)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir).resolve()
    mdir, fdir = out / "matrices", out / "figures"
    mdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    print("== rankers")
    raw, labels, skipped = load_rankings(Path(a.llm_dir))
    universe, uni_src = R.feature_universe(a.data_info, raw, note=note)
    print(f"== feature universe ({len(universe)}): {uni_src}")
    ranked, uni_report = R.restrict(raw, universe, labels)
    for r in uni_report:
        note(r)

    print("== fusion")
    fusion = load_fusion(Path(a.fusion), ranked)
    fused = R.rrf(ranked, universe, {r["name"]: r["weight"] for r in fusion["rankers"]}, fusion["k"])
    fused.to_csv(mdir / FUSED_FILE, index=False, float_format="%.8f")
    ranked_all = {**ranked, FUSED_KEY: fused["Feature"].tolist()}
    labels_all = {**labels, FUSED_KEY: FUSED_LABEL}
    n = fusion["top_n"]
    fusion_desc = " + ".join(f"{w['weight']:g} x {labels[w['name']]}" for w in fusion["rankers"])
    print(f"  RRF k={fusion['k']:g}: {fusion_desc}")

    # contribution table: fused top-n vs each input's top-n
    inputs = [r["name"] for r in fusion["rankers"]]
    top_sets = {k: set(ranked[k][:n]) for k in inputs}
    contrib = []
    for i, f in enumerate(fused["Feature"].head(n), start=1):
        from_ = [labels[k] for k in inputs if f in top_sets[k]]
        contrib.append({"#": i, "Feature": f, "RRF_Score": round(fused.loc[i - 1, "RRF_Score"], 6),
                        **{f"rank {labels[k]}": fused.loc[i - 1, f"rank_{k}"] for k in inputs},
                        f"in top-{n} of": ", ".join(from_) if from_ else "neither (fusion only)"})
    contrib = pd.DataFrame(contrib)
    side = pd.DataFrame({"#": range(1, n + 1),
                         **{labels[k]: ranked[k][:n] for k in inputs},
                         FUSED_LABEL: fused["Feature"].head(n).tolist()})
    fused_set = set(fused["Feature"].head(n))
    dropped = {labels[k]: [f for f in ranked[k][:n] if f not in fused_set] for k in inputs}
    print(f"\n  fused top-{n} vs inputs:\n" + side.to_string(index=False))
    print("\n" + contrib.to_string(index=False))
    for lab, d in dropped.items():
        print(f"  {lab} top-{n} features NOT in the fused top-{n}: {d}")

    print("\n== ranking matrices")
    rm = rank_matrix(ranked_all, universe, labels_all)
    rm.astype("Int64").to_csv(mdir / "rank_matrix.csv")
    sp = spearman_matrix(rm)
    sp.round(4).to_csv(mdir / "spearman_matrix.csv")
    jac = {k: jaccard_matrix(rm, k) for k in (10, 5)}
    for k, j in jac.items():
        j.round(4).to_csv(mdir / f"jaccard_top{k}_matrix.csv")
    print(sp.round(2).to_string())

    print("\n== AUC matrix")
    seed_df, auc_notes = load_auc()
    long = auc_tables(seed_df)
    long.to_csv(mdir / "auc_long.csv", index=False, float_format="%.6f")
    auc_md = []
    for p2 in P2_FRACS:
        piv = auc_pivot(long, p2)
        piv.round(6).to_csv(mdir / f"auc_matrix_p{p2}.csv")
        sd, nn = auc_pivot(long, p2, "std"), auc_pivot(long, p2, "n_seeds")
        txt = pd.DataFrame([[auc_cell_text(piv.iat[i, j], sd.iat[i, j], nn.iat[i, j], piv.columns[j], p2)
                             for j in range(piv.shape[1])] for i in range(piv.shape[0])],
                           index=piv.index, columns=piv.columns)
        auc_md.append((p2, txt))
        delta = piv - piv.loc[REF_ROW] if REF_ROW in piv.index else piv * np.nan
        short = pd.DataFrame([[("—" if pd.isna(piv.iat[i, j]) else
                                agg.cap(f"{piv.iat[i, j]:.4f}", piv.columns[j], p2))
                               for j in range(piv.shape[1])] for i in range(piv.shape[0])],
                             index=piv.index, columns=piv.columns)
        lim = max(0.01, float(np.nanmax(np.abs(delta.to_numpy()))))
        heatmap(delta, fdir / f"auc_matrix_p{p2}.png",
                f"Test AUC by feature set and model — phase2_frac {p2}, target {TARGET}",
                DIV, TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim), "AUC − all features (01b), same model",
                annot=short, subtitle="cell text: mean AUC over seeds 42/43/44; color: difference to the 01b row"
                + ("; † = LightGBM/CatBoost tree-cap lower bound (T6)" if np.isclose(p2, 1.0) else ""),
                cell_w=1.1, cell_h=0.45)
        print(f"-- phase2_frac {p2}\n" + piv.round(4).to_string())

    print("\n== figures")
    nf = len(universe)
    heatmap(rm, fdir / "rank_matrix.png", "Feature rank by ranker (1 = most important)",
            SEQ.reversed(), plt.Normalize(1, nf), "rank (dark = important)", fmt="{:.0f}",
            subtitle=f"{nf} selectable features; rows sorted by the first column; empty = feature absent from ranker",
            cell_w=0.95, cell_h=0.36)
    heatmap(sp, fdir / "spearman_matrix.png", "Spearman ρ between feature rankings",
            DIV, TwoSlopeNorm(vcenter=0.0, vmin=-1, vmax=1), "Spearman ρ",
            subtitle=f"over the {nf} selectable features; RRF row/column is derived from its inputs")
    for k, j in jac.items():
        heatmap(j, fdir / f"jaccard_top{k}_matrix.png", f"Top-{k} overlap between rankings (Jaccard)",
                SEQ, plt.Normalize(0, 1), f"|top-{k} ∩| / |top-{k} ∪|",
                subtitle=f"1 = same top-{k} set; RRF row/column is derived from its inputs")
    for p in sorted(fdir.glob("*.png")):
        print(f"  {p.relative_to(out).as_posix()}")

    # ── markdown ──
    md = ["# Arm 12 — SHAP / LLM ranking matrices (generated)\n",
          "Written by `build_matrices.py`; do not edit by hand. Interpretation: `README.md`.\n",
          f"Feature universe ({len(universe)}): {uni_src}.\n",
          f"Rankers: {', '.join(labels.values())}. Rank = row position in the ranker's CSV after "
          "restricting it to the universe (the order the runner's `head(top_n)` uses).\n"]
    md += [f"- {r}" for r in uni_report] + [""]
    if skipped:
        md += [f"- skipped: {x}" for x in skipped] + [""]
    md += [f"## Fused ranking (RRF, k = {fusion['k']:g}: {fusion_desc})\n", agg.md_table(side), "",
           agg.md_table(contrib.astype(str)), ""]
    md += [f"- {lab} top-{n} features not in the fused top-{n}: {', '.join(d) or '—'}" for lab, d in dropped.items()]
    md += ["", "## Rank matrix\n", agg.md_table(rm.astype("Int64").reset_index()), "",
           "## Spearman ρ\n", agg.md_table(sp.round(3).reset_index(names="")), ""]
    for k, j in jac.items():
        md += [f"## Top-{k} Jaccard\n", agg.md_table(j.round(3).reset_index(names="")), ""]
    for p2, txt in auc_md:
        md += [f"## Test AUC, phase2_frac {p2}, target {TARGET} (mean ± std over seeds)\n",
               agg.md_table(txt.reset_index(names="feature set")), ""]
    md += [agg.CAP_NOTE, ""] + [f"- {x}" for x in auc_notes]
    (mdir / "MATRICES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nwrote {mdir}/ (csv + MATRICES.md, {FUSED_FILE}), {fdir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
