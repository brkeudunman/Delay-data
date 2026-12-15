"""
aggregate.py — one command for the whole ablation table
=========================================================================
Collects every <arm>/results.csv written by common/runner.py (results_legacy.csv is
ignored) and writes, under ablations/aggregate/:

  ablation_table.csv / .md   arm x model x extraction x target x phase2_frac:
                             mean ± std of auc / accuracy / f1_macro over seeds
  deltas.csv / .md           per extraction and model (seed-matched where possible):
                             Δ SHAP selection = 02 − 01b, Δ HUIM = 03 − 02,
                             Δ total = 03 − 01b, plus 04 − 01b
  (both .md files are concatenated into ABLATIONS.md)
  <arm>/RESULTS.md           per-arm results + Phase-1 selections (linked from each arm README)

Checks: all rows of a target share one test_hash (else it aborts).

    uv run python exp/Tab_exp/ablations/aggregate.py [--target abs] [--phase2-frac 0.1]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common.layout import glob_arms

HERE = Path(__file__).resolve().parent
OUT = HERE / "aggregate"

# display order + short labels (experiment.name -> label)
ARMS = {
    "baseline_matched_training": "01b all features (ref)",
    "shap_only": "02 SHAP top-10",
    "shap_top5": "02b SHAP top-5",
    "shap_plus_huim": "03 SHAP + HUIM",
    "huim_only": "04 HUIM only",
    "llm_top10": "06 LLM top-10",
    "llm_top5_datafree": "06.1 LLM top-5 (data-free)",
    "llm_top5_datainformed": "06.2 LLM top-5 (data-informed)",
    "baseline_all_features": "01 all features (legacy cfg)",
    "random_subset": "07 random subset",
    "all_plus_huim": "08 all features + HUIM",
    "encoding_swap": "09 encoding swap",
    "catboost_shap": "10 CatBoost SHAP top-10",
    "xgb_shap_top10": "11 XGBoost SHAP top-10",
    "shap_llm_fusion": "12 SHAP+LLM fusion top-10",
    "tabpfn_shap": "13 TabPFN SHAP top-10",
}
# Follow-up analyses: not feature-set ablations but checks that explain results of the arms
# above (followups/09, shap/10). Each one is a *different* feature set, never a
# corrected version of an arm, so it is shown as extra columns next to the arm it relates
# to (follow-up AUC + seed-matched Δ follow-up − arm), never in place of the arm's numbers.
FOLLOWUP_FOLDERS = "`followups/09_encoding_swap/`, `shap/10_catboost_check/`"
FOLLOWUP_ARMS = {"encoding_swap", "catboost_shap"}
# (arm, arm extraction or None, follow-up arm, follow-up extraction or None, column label, note)
FOLLOWUP_COLS = [
    ("llm_top10", None, "encoding_swap", "llm10_plus_coords", "09: + coordinates",
     "09 = this arm's LLM top-10 + O/D latitude and longitude (14 features). In 2020 each "
     "airport index maps to one coordinate pair, so this adds no information, only the "
     "continuous encoding (T4). CatBoost at 1.0: the two runs were tuned to different "
     "learning rates and one hit the 2000-tree cap; with equal params Δ ≈ +0.001 (T3). "
     "See `followups/09_encoding_swap/README.md`."),
    ("shap_top5", "02_2020_train", "encoding_swap", "shap5_index", "09: ORIGIN_INDEX for coords",
     "09 = this arm's SHAP top-5 with O_LATITUDE + O_LONGITUDE replaced by ORIGIN_INDEX "
     "(4 features): same information, categorical encoding (T4). See "
     "`followups/09_encoding_swap/README.md`."),
    ("shap_only", "02_2020_train", "catboost_shap", None, "10: CatBoost-SHAP top-10",
     "10 = top-10 by CatBoost TreeSHAP instead of this arm's MLP-SHAP ranking (GBDTs only, "
     "T3). At 1.0 LightGBM / CatBoost hit the 2000-tree cap (T6), so 1.0 deltas for them "
     "are not clean. See `shap/10_catboost_check/README.md`."),
]
PRIMARY_TARGET = "abs"
# Feature-set arms compared across targets, and the extraction each target's 02-04 use.
COMPARE_ARMS = ["baseline_matched_training", "shap_only", "shap_plus_huim", "huim_only", "all_plus_huim"]
TARGET_EXT = {"abs": "02_2020_train", "late": "03_2020_train_late"}
RANDOM_ARM = "random_subset"   # extraction = random_k{k}_s{subset_seed}
# fixed feature sets placed within the random-subset distribution of the same size k
RANDOM_REFS = {10: [("shap_only", "02_2020_train", "02 SHAP top-10"),
                    ("llm_top10", "llm_feature_importance_datafree", "06 LLM top-10")],
               5: [("shap_top5", "02_2020_train", "02b SHAP top-5"),
                   ("llm_top5_datafree", "llm_feature_importance_datafree", "06.1 LLM top-5 (data-free)"),
                   ("llm_top5_datainformed", "llm_feature_importance_datainformed",
                    "06.2 LLM top-5 (data-informed)")]}
MODELS = ["MLP", "AutoInt", "ResNet", "FTTransformer", "LightGBM", "XGBoost", "CatBoost"]

# Where the SHAP ranking / HUIM patterns of arms 02-04 come from. The primary
# extraction is shown in the main tables; the other-year one gets its own section.
PRIMARY_EXT = "02_2020_train"
OTHER_YEAR_EXT = "01_2024_sorted"
# Same 2024 mining, but the pattern CSVs were string-sorted ("99388" > "540144"), so 03/04
# runs on it used drivers ranked 54-73 and protectors ranked 8024-8040 (of 69,061) by
# utility instead of the top 20s. Kept as a baseline for the 2024 section ("lower-ranked
# patterns"): top-ranked vs lower-ranked patterns from the same mining.
LEGACY_EXT = "01_2024_baseline"
LEGACY_LABEL = " — 2024 lower-ranked patterns (baseline)"
OTHER_YEAR_NOTE = (
    "**What this table is.** Arms 02, 03 and 04 need a SHAP feature ranking and HUIM "
    "patterns. In the main tables these are mined from the 2020 training days — the same "
    "year the models are trained and tested on. The rows below repeat 02, 03 and 04 with "
    "the ranking and patterns mined from **2024** instead (the method's original source); "
    "the models are still trained and tested on 2020. The question is whether patterns "
    "found in another year still help in 2020. The all-features reference (01b) is "
    "repeated for comparison. Patterns are the top-N by numeric utility "
    f"(`{OTHER_YEAR_EXT}`); arm 02 uses only the SHAP ranking, which is byte-identical to "
    f"`{LEGACY_EXT}`'s, so its rows were run under that name and are reused here.")
LEGACY_NOTE = (
    f"**Baseline rows** (\"lower-ranked patterns\"): arms 03/04 run on `{LEGACY_EXT}` before "
    "the pattern-ranking fix. Its CSVs were sorted by utility as *text*, so instead of the "
    "top 20 they used the drivers ranked 54–73 (of 9,565) and the protectors ranked "
    "8,024–8,040 (of 69,061). Same mining, same SHAP features (03), same training: the "
    "difference to the 2024 rows isolates the effect of picking the top-utility patterns.")
METRICS = ["auc", "accuracy", "f1_macro", "average_precision"]
# AP's chance level is the positive rate, so tables show test_pos_rate ("base rate") next to it.
# Cells averaged over fewer seeds are blanked in the pivot / delta tables (shown as
# "n<3" in the markdown, NaN in deltas.csv); ablation_table.csv keeps them with n_seeds.
MIN_SEEDS = 3
LOW_N = f"n<{MIN_SEEDS}"
# T6, decided 2026-12-13: report, not rerun. common/gbdt.MAX_ROUNDS = 2000 stops LightGBM /
# CatBoost on the full training split (phase2_frac 1.0) before early stopping, so those cells
# are lower bounds and carry CAP_MARK. results.csv does not log the trees used, so every such
# cell is marked. XGBoost early-stops before the cap; 0.1 fits and deep models are unaffected.
CAPPED_MODELS = {"LightGBM", "CatBoost"}
CAP_MARK = "†"
CAP_NOTE = (f"{CAP_MARK} LightGBM / CatBoost at phase2_frac 1.0 are **lower bounds**: training "
            "stops at the 2000-tree cap (`common/gbdt.MAX_ROUNDS`) before early stopping. With a "
            "10,000 cap (all features, seed 42): LightGBM 0.6682 → 0.6763, CatBoost 0.6776 → "
            "0.6817 (`shap/10_catboost_check/cap_check.py`). Their arm-to-arm differences at "
            "1.0 mix feature effects with how far each fit got; compare GBDTs at 1.0 with XGBoost "
            "(not capped) or at 0.1 (T6: reported, not rerun).")


def cap(cell: str, model, p2) -> str:
    """Append CAP_MARK to a reported value of a capped model at phase2_frac 1.0."""
    if cell and cell != LOW_N and model in CAPPED_MODELS and np.isclose(float(p2), 1.0):
        return f"{cell} {CAP_MARK}"
    return cell


def result_files() -> list[Path]:
    """Arm folders ablations/<group>/<arm>/ (groups: common/layout.py), follow-ups included."""
    return glob_arms("results.csv", HERE)


def load() -> pd.DataFrame:
    frames = []
    for f in result_files():
        df = pd.read_csv(f)
        if "test_hash" not in df.columns:  # not a runner file
            continue
        df["source"] = f.parent.relative_to(HERE).as_posix()  # e.g. shap/02_shap_only, followups/09_...
        frames.append(df)
    if not frames:
        raise SystemExit("no results.csv from the runner found")
    df = pd.concat(frames, ignore_index=True)
    for tgt, g in df.groupby("target"):
        if g["test_hash"].nunique() != 1:
            raise SystemExit(f"target={tgt}: multiple test_hash values {g['test_hash'].unique()} — "
                             "results are not on the same test set")
    # Arm 02 depends only on shap_feature_importance.csv, identical in both 2024 folders:
    # its LEGACY_EXT rows are valid OTHER_YEAR_EXT rows (pattern order never mattered).
    reuse = (df["arm"] == "shap_only") & (df["extraction"] == LEGACY_EXT)
    df.loc[reuse, "extraction"] = OTHER_YEAR_EXT
    return drop_degenerate(df)


DEGENERATE = OUT / "degenerate_runs.csv"   # written by aggregate/find_degenerate.py
DEG_KEYS = ["source", "model", "seed", "target", "phase2_frac", "extraction"]
EXCLUDED: pd.DataFrame = pd.DataFrame()   # filled by drop_degenerate, listed in ABLATIONS.md


def drop_degenerate(df: pd.DataFrame) -> pd.DataFrame:
    """Remove runs that collapsed to a constant prediction (failed optimisation, AUC ≈ 0.5)."""
    global EXCLUDED
    if not DEGENERATE.exists():
        return df
    deg = pd.read_csv(DEGENERATE)
    if deg.empty:
        return df
    key = lambda d: list(zip(d["source"], d["model"], d["seed"].astype(int), d["target"],
                             d["phase2_frac"].astype(float).round(6), d["extraction"].astype(str)))
    bad = set(key(deg))
    mask = pd.Series([k in bad for k in key(df)], index=df.index)
    EXCLUDED = df.loc[mask, DEG_KEYS + ["auc"]].merge(deg[DEG_KEYS + ["pred_std"]].assign(
        seed=deg["seed"].astype(int)), on=DEG_KEYS, how="left")
    return df[~mask].copy()


def excluded_section() -> list:
    if EXCLUDED.empty:
        return []
    t = EXCLUDED.assign(auc=EXCLUDED["auc"].map("{:.4f}".format),
                        pred_std=EXCLUDED["pred_std"].map("{:.1e}".format))
    return ["## Excluded runs (collapsed training)\n",
            "These fits never left the prior: every test row gets the same probability "
            "(std of test predictions < 1e-3, healthy runs ≥ 0.014), so AUC ≈ 0.5. They measure a "
            "failed optimisation, not the feature set, and are left out of every mean, delta and "
            "paired test above. They are not re-run (re-rolling only failed seeds would bias the "
            "arm upward); cells that drop below 3 seeds show `n<3`. Registry: "
            "`degenerate_runs.csv` (`find_degenerate.py`).\n",
            md_table(t.sort_values(DEG_KEYS)), ""]


def fmt(m, s, n):
    if pd.isna(m):  # e.g. average_precision for 3class, or not logged/backfilled yet
        return ""
    return f"{m:.4f}" if n < 2 or pd.isna(s) else f"{m:.4f} ± {s:.4f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |"
              for r in df.itertuples(index=False, name=None)]
    return "\n".join(lines)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["arm", "model", "extraction", "target", "phase2_frac"]
    g = df.groupby(keys, dropna=False)
    out = g[METRICS].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["test_pos_rate"] = g["test_pos_rate"].mean()  # identical across seeds (same test set)
    out["n_seeds"] = g["seed"].nunique()
    out["seeds"] = g["seed"].apply(lambda s: ",".join(map(str, sorted(s.unique()))))
    out = out.reset_index()
    out["arm_order"] = out["arm"].map({a: i for i, a in enumerate(ARMS)}).fillna(99)
    out["model_order"] = out["model"].map({m: i for i, m in enumerate(MODELS)}).fillna(99)
    return out.sort_values(["target", "phase2_frac", "arm_order", "extraction", "model_order"]).drop(
        columns=["arm_order", "model_order"])


# Arms with several feature-set variants in the main tables (extraction = variant name).
VARIANT_LABEL = {
    "llm10_plus_coords": " — LLM top-10 + coordinates",
    "shap5_index": " — SHAP top-5, ORIGIN_INDEX for coordinates",
}


def pivot(s: pd.DataFrame) -> pd.DataFrame:
    """Rows: feature set (arm + extraction); columns: models; cells: AUC mean ± std, best in bold."""
    rows = []
    multi = s["target"].nunique() > 1 or s["phase2_frac"].nunique() > 1
    for (tgt, p2, arm, ext), g in s.groupby(["target", "phase2_frac", "arm", "extraction"], sort=False):
        name = ARMS.get(arm, arm)
        if ext == OTHER_YEAR_EXT:
            name += " — 2024 patterns"
        elif ext == LEGACY_EXT:
            name += LEGACY_LABEL
        elif ext in VARIANT_LABEL:
            name += VARIANT_LABEL[ext]
        r = {"feature set": name}
        if multi:
            r["target/p2"] = f"{tgt}/{p2}"
        ok = g[g.n_seeds >= MIN_SEEDS]
        best = ok.loc[ok["auc_mean"].idxmax(), "model"] if len(ok) else None
        for m in MODELS:
            x = g[g.model == m]
            if not len(x):
                cell = ""
            elif x.n_seeds.iloc[0] < MIN_SEEDS:
                cell = LOW_N
            else:
                cell = cap(fmt(x.auc_mean.iloc[0], x.auc_std.iloc[0], x.n_seeds.iloc[0]), m, p2)
            r[m] = f"**{cell}**" if cell and m == best else cell
        rows.append(r)
    return pd.DataFrame(rows)


def deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Seed-matched AUC differences. 01b has no extraction; it is the reference for all."""
    rows = []
    exts = sorted(e for e in df["extraction"].dropna().unique()
                  if e != "-" and not str(e).startswith("llm_"))
    for (tgt, p2), d in df.groupby(["target", "phase2_frac"]):
        ref = d[d.arm == "baseline_matched_training"].set_index(["model", "seed"])["auc"]
        for ext in exts:
            arm_auc = {a: d[(d.arm == a) & (d.extraction == ext)].set_index(["model", "seed"])["auc"]
                       for a in ("shap_only", "shap_plus_huim", "huim_only")}
            for model in MODELS:
                def pair(a, b):
                    """mean/std of a-b over seeds present in both, and n."""
                    if a is None or b is None:
                        return np.nan, np.nan, 0
                    sa = a[a.index.get_level_values(0) == model].droplevel(0)
                    sb = b[b.index.get_level_values(0) == model].droplevel(0)
                    common = sa.index.intersection(sb.index)
                    if len(common) == 0:
                        return np.nan, np.nan, 0
                    diff = sa[common] - sb[common]
                    return diff.mean(), diff.std() if len(diff) > 1 else np.nan, len(common)

                s02, s03, s04 = arm_auc["shap_only"], arm_auc["shap_plus_huim"], arm_auc["huim_only"]
                r = {"target": tgt, "phase2_frac": p2, "extraction": ext, "model": model}
                for name, (a, b) in {"Δ SHAP sel (02−01b)": (s02, ref), "Δ HUIM (03−02)": (s03, s02),
                                     "Δ total (03−01b)": (s03, ref), "Δ HUIM-only (04−01b)": (s04, ref)}.items():
                    m, s, n = pair(a, b)
                    r[name] = np.nan if n < MIN_SEEDS else round(m, 4)
                    r[name + " std"] = np.nan if n < MIN_SEEDS else s
                    r[name + " n"] = n
                for a, col in ((ref, "AUC 01b"), (s02, "AUC 02"), (s03, "AUC 03"), (s04, "AUC 04")):
                    v = a[a.index.get_level_values(0) == model]
                    r[col] = round(v.mean(), 4) if len(v) >= MIN_SEEDS else np.nan
                    r[col + " n"] = len(v)
                if any(r[c + " n"] for c in ("AUC 02", "AUC 03", "AUC 04")):
                    rows.append(r)
    return pd.DataFrame(rows)


def delta_display(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Markdown view of deltas: cells that exist but rest on < MIN_SEEDS seeds -> "n<3"."""
    out = d[cols].copy().astype(object)
    for c in cols:
        if c + " n" in d.columns:
            out.loc[d[c + " n"].between(1, MIN_SEEDS - 1), c] = LOW_N
    return out


def target_comparison(s: pd.DataFrame, d: pd.DataFrame) -> list[str]:
    """abs vs the other targets: AUC and PR-AUC (with base rates) side by side per feature
    set x model and phase2_frac, plus Δ SHAP selection / Δ HUIM per target. Each target's
    arms 02-04 use that target's own extraction (TARGET_EXT)."""
    others = [t for t in s["target"].unique() if t != PRIMARY_TARGET and t in TARGET_EXT]
    if not others:
        return []
    targets = [PRIMARY_TARGET] + sorted(others)

    def rows_for(tgt):
        x = s[(s.target == tgt) & s.arm.isin(COMPARE_ARMS)]
        return x[(x.arm == "baseline_matched_training") | (x.extraction == TARGET_EXT[tgt])]

    sub = {t: rows_for(t).set_index(["phase2_frac", "arm", "model"]) for t in targets}
    keys = sorted(set().union(*[set(v.index) for v in sub.values()]),
                  key=lambda k: (k[0], COMPARE_ARMS.index(k[1]), MODELS.index(k[2]) if k[2] in MODELS else 99))

    def cell(t, k, m):
        if k not in sub[t].index:
            return ""
        r = sub[t].loc[k]
        if r.n_seeds < MIN_SEEDS:
            return LOW_N
        return fmt(r[f"{m}_mean"], r[f"{m}_std"], r.n_seeds)

    out = ["## Target comparison: abs vs late\n",
           "Same arms and training, different label: `abs` = |ARR_DELAY| > 15 (primary; ~80% "
           "of its positives are early arrivals, see `target_breakdown.md`), `late` = "
           "ARR_DELAY > 15. Arms 02–04 use each target's own extraction "
           f"({', '.join(f'{t}: `{TARGET_EXT[t]}`' for t in targets)}). AP = PR-AUC; its "
           "chance level is the base rate.\n"]
    for p2 in sorted({k[0] for k in keys}):
        rows = []
        for k in [k for k in keys if k[0] == p2]:
            r = {"feature set": ARMS.get(k[1], k[1]), "model": k[2]}
            for t in targets:
                r[f"AUC {t}"] = cell(t, k, "auc")
            for t in targets:
                r[f"AP {t}"] = cell(t, k, "average_precision")
                base = sub[t].loc[k, "test_pos_rate"] if k in sub[t].index else np.nan
                r[f"base {t}"] = "" if pd.isna(base) else f"{base:.3f}"
            rows.append(r)
        out += [f"### phase2_frac {p2}\n", md_table(pd.DataFrame(rows)), ""]

    if len(d):
        dd = {t: d[(d.target == t) & (d.extraction == TARGET_EXT[t])].set_index(["phase2_frac", "model"])
              for t in targets}
        dkeys = sorted(set().union(*[set(v.index) for v in dd.values()]),
                       key=lambda k: (k[0], MODELS.index(k[1]) if k[1] in MODELS else 99))
        rows = []
        for k in dkeys:
            r = {"phase2_frac": k[0], "model": k[1]}
            for name, col in (("Δ SHAP sel", "Δ SHAP sel (02−01b)"), ("Δ HUIM", "Δ HUIM (03−02)")):
                for t in targets:
                    if k not in dd[t].index:
                        v = ""
                    elif 0 < dd[t].loc[k, col + " n"] < MIN_SEEDS:
                        v = LOW_N
                    else:
                        v = dd[t].loc[k, col]
                        v = "" if pd.isna(v) else f"{v:+.4f}"
                    r[f"{name} {t}"] = v
            rows.append(r)
        if rows:
            out += ["### Seed-matched AUC deltas per target\n",
                    "Δ SHAP sel = 02 − 01b, Δ HUIM = 03 − 02, each within its own target.\n",
                    md_table(pd.DataFrame(rows)), ""]
    return out


def random_subset_section(s: pd.DataFrame) -> list[str]:
    """Distribution of AUC over random k-feature subsets (one search per subset) and where
    the fixed SHAP / LLM feature sets of the same size fall in it."""
    r = s[(s.arm == RANDOM_ARM) & (s.target == PRIMARY_TARGET)].copy()
    if r.empty:
        return []
    parsed = r["extraction"].str.extract(r"random_k(?P<k>\d+)_s(?P<subset>\d+)")
    r["k"] = parsed["k"].astype(int)
    ref_all = s[s.target == PRIMARY_TARGET]
    rows = []
    for (k, p2, model), g in r.groupby(["k", "phase2_frac", "model"]):
        vals = g["auc_mean"].to_numpy()
        row = {"k": k, "p2_frac": p2, "model": model, "subsets": len(vals),
               "mean": f"{vals.mean():.4f}", "std": f"{vals.std(ddof=1):.4f}" if len(vals) > 1 else "",
               "min": f"{vals.min():.4f}", "max": f"{vals.max():.4f}"}
        for arm, ext, label in RANDOM_REFS.get(k, []):
            x = ref_all[(ref_all.arm == arm) & (ref_all.extraction == ext) &
                        (ref_all.model == model) & np.isclose(ref_all.phase2_frac, p2)]
            if len(x) and x.n_seeds.iloc[0] >= MIN_SEEDS:
                v = x.auc_mean.iloc[0]
                pct = 100 * ((vals < v).sum() + 0.5 * (vals == v).sum()) / len(vals)
                row[label] = f"{v:.4f} (p{pct:.0f})"
            else:
                row[label] = ""
        rows.append(row)
    rows.sort(key=lambda x: (-x["k"], x["p2_frac"], MODELS.index(x["model"]) if x["model"] in MODELS else 99))
    by_k = {}
    for x in rows:
        by_k.setdefault(x["k"], []).append(x)
    out = ["## Random-subset baseline\n",
           "AUC of models trained on random k-feature subsets of the 18 features (training "
           "seed 42, one Phase-1 search per subset), summarised over subsets. Fixed feature sets "
           "of the same size are shown as `AUC (pNN)`: their mean AUC over 3 seeds and its "
           "percentile rank among the random subsets. The spread includes search variance, "
           "since every subset gets its own hyperparameter search.\n"]
    for k in sorted(by_k, reverse=True):
        out += [f"### k = {k}\n", md_table(pd.DataFrame(by_k[k]).drop(columns="k")), ""]
    return out


def _seed_auc(df, arm, ext, model, tgt, p2) -> pd.Series:
    x = df[(df.arm == arm) & (df.model == model) & (df.target == tgt) & np.isclose(df.phase2_frac, p2)]
    if ext:
        x = x[x.extraction == ext]
    return x.groupby("seed")["auc"].mean()


def followup_cells(df, spec, model, tgt, p2) -> tuple[str, str]:
    """(follow-up AUC mean ± std, seed-matched Δ follow-up − arm). "(mixed)" marks a Δ whose
    per-seed signs disagree. Empty strings when the follow-up has no run for this cell."""
    arm, ext, f_arm, f_ext = spec[:4]
    a, f = _seed_auc(df, arm, ext, model, tgt, p2), _seed_auc(df, f_arm, f_ext, model, tgt, p2)
    if f.empty:
        return "", ""
    auc = LOW_N if len(f) < MIN_SEEDS else fmt(f.mean(), f.std(), len(f))
    common = a.index.intersection(f.index)
    auc = cap(auc, model, p2)
    if len(common) < MIN_SEEDS:
        return auc, LOW_N if len(common) else ""
    diff = f[common] - a[common]
    mixed = not (np.sign(diff) == np.sign(diff.mean())).all()
    return auc, cap(f"{diff.mean():+.4f}" + (" (mixed)" if mixed else ""), model, p2)


def followups_for(arm, ext) -> list:
    return [c for c in FOLLOWUP_COLS if c[0] == arm and (c[1] is None or c[1] == ext)]


def followup_section(s: pd.DataFrame, df: pd.DataFrame) -> list[str]:
    """Follow-up results as columns next to the arm they relate to (primary target)."""
    out = []
    for spec in FOLLOWUP_COLS:
        arm, ext, f_arm, f_ext, label, note = spec
        p2s = sorted(df[(df.arm == f_arm) & (df.target == PRIMARY_TARGET)].phase2_frac.unique())
        if not p2s:
            continue
        sa = s[(s.arm == arm) & (s.target == PRIMARY_TARGET)]
        if ext:
            sa = sa[sa.extraction == ext]
        rows = []
        for model in MODELS:
            r = {"model": model}
            for p2 in p2s:
                x = sa[(sa.model == model) & np.isclose(sa.phase2_frac, p2)]
                r[f"{ARMS[arm]} @{p2}"] = ("" if x.empty else LOW_N if x.n_seeds.iloc[0] < MIN_SEEDS
                                           else cap(fmt(x.auc_mean.iloc[0], x.auc_std.iloc[0],
                                                        x.n_seeds.iloc[0]), model, p2))
                r[f"{label} @{p2}"], r[f"Δ @{p2}"] = followup_cells(df, spec, model, PRIMARY_TARGET, p2)
            if any(r[f"{label} @{p}"] for p in p2s):
                rows.append(r)
        out += [f"### {ARMS[arm]} → {label}\n", note + "\n", md_table(pd.DataFrame(rows)), ""]
    if not out:
        return []
    return ["## Follow-up comparisons (columns next to their arm)\n",
            "Follow-up analyses are not ablations and not corrected arm results: each is a "
            "different feature set built to explain an arm's result. Columns: the arm's AUC, "
            "the follow-up's AUC and Δ = follow-up − arm (seed-matched mean over seeds 42/43/44; "
            "\"(mixed)\" = per-seed signs disagree). Target `abs`. The same columns appear in "
            f"each arm's `RESULTS.md`. Folders: {FOLLOWUP_FOLDERS}.\n", CAP_NOTE + "\n"] + out


def write_arm_results(s: pd.DataFrame, df: pd.DataFrame) -> list[Path]:
    """<arm>/RESULTS.md: this arm's rows (all targets / phase2_frac / extractions) and
    the Phase-1 parameters stored in its best_params.json."""
    import json
    written = []
    src_of = df.groupby("arm")["source"].first().to_dict()
    for arm, g in s.groupby("arm", sort=False):
        d = HERE / src_of[arm]
        up = "../" * len(Path(src_of[arm]).parts)
        lines = [f"# Results — {ARMS.get(arm, arm)}\n",
                 f"Generated by `{up}aggregate.py` from `results.csv` (do not edit by hand). "
                 "Test set: all 2,547,088 test-day rows of 2020. Mean ± std over seeds; "
                 "AUC from predicted probabilities. `phase2_frac` = share of the training "
                 "split used for the final fit (0.1 or 1.0).\n"]
        notes = []  # follow-up notes, written once below the tables that carry their columns
        has_cap = []  # set by table() when a cell carries CAP_MARK; CAP_NOTE goes after the tables

        def table(h, followups=()):
            auc = [cap(fmt(x, y, n), m, p) for x, y, n, m, p in
                   zip(h.auc_mean, h.auc_std, h.n_seeds, h.model, h.phase2_frac)]
            if any(CAP_MARK in c for c in auc):
                has_cap.append(True)
            cols = {"model": h["model"], "AUC": auc}
            for spec in followups:  # follow-up AUC + Δ right after this arm's AUC
                cells = [followup_cells(df, spec, m, t, p) for m, t, p in
                         zip(h["model"], h["target"], h["phase2_frac"])]
                if any(c[0] for c in cells):
                    cols[f"{spec[4]} (follow-up)"] = [c[0] for c in cells]
                    cols[f"Δ ({spec[4].split(':')[0]} − this arm)"] = [c[1] for c in cells]
                    if spec[5] not in notes:
                        notes.append(spec[5])
            cols.update({
                "accuracy": [fmt(x, y, n) for x, y, n in zip(h.accuracy_mean, h.accuracy_std, h.n_seeds)],
                "macro-F1": [fmt(x, y, n) for x, y, n in zip(h.f1_macro_mean, h.f1_macro_std, h.n_seeds)],
                "AP": [fmt(x, y, n) for x, y, n in
                       zip(h.average_precision_mean, h.average_precision_std, h.n_seeds)],
                "base rate": [f"{v:.4f}" for v in h["test_pos_rate"]],
                "seeds": h["seeds"]})
            return md_table(pd.DataFrame(cols))

        legacy = g[g.extraction == LEGACY_EXT]
        main = g[~g.extraction.isin([OTHER_YEAR_EXT, LEGACY_EXT])]
        other = g[g.extraction == OTHER_YEAR_EXT]
        if len(other):
            lines.append("SHAP ranking / HUIM patterns mined on the **2020 training days** "
                         "(primary). Results with patterns mined on 2024 are in the last section.\n")
        n_ext = main.groupby(["target", "phase2_frac"])["extraction"].nunique()
        for (tgt, p2, ext), h in main.groupby(["target", "phase2_frac", "extraction"]):
            head = f"## target `{tgt}`, phase2_frac {p2}"
            if n_ext[(tgt, p2)] > 1:
                head += f" — variant `{ext}`"
            lines += [head + "\n", table(h, followups_for(arm, ext)), ""]
        if notes:
            lines += ["**Follow-up columns** — a follow-up analysis, *not* a corrected result of "
                      "this arm: a different feature set built to explain it. Δ = follow-up − "
                      "this arm, seed-matched; \"(mixed)\" = per-seed signs disagree.\n"]
            lines += [f"- {n}" for n in notes] + [""]
        if len(other):
            lines += ["## Patterns mined on another year (2024)\n",
                      "Same arm, but the SHAP ranking / HUIM patterns come from **2024** "
                      "(the method's original source) instead of the 2020 training days. The "
                      "models are still trained and tested on 2020; this checks whether "
                      "patterns from another year still help.\n"]
            for (tgt, p2), h in other.groupby(["target", "phase2_frac"]):
                lines += [f"### target `{tgt}`, phase2_frac {p2}\n", table(h), ""]
        if len(legacy):
            lines += ["## 2024 patterns, lower-ranked (baseline)\n", LEGACY_NOTE + "\n"]
            for (tgt, p2), h in legacy.groupby(["target", "phase2_frac"]):
                lines += [f"### target `{tgt}`, phase2_frac {p2}\n", table(h), ""]
        if has_cap:
            lines += [CAP_NOTE + "\n"]
        bp = d / "best_params.json"
        if bp.exists():
            lines.append("## Phase-1 selection (shared by all seeds and phase2_frac values)\n")
            rows = []
            for key, e in json.loads(bp.read_text()).items():
                model, tgt, ext = key.split("|")
                best = max(e.get("search", []), key=lambda r: r.get(f"mean_{e.get('scoring', 'roc_auc')}", -1),
                           default={})
                ext = {PRIMARY_EXT: "2020 train", OTHER_YEAR_EXT: "2024",
                       LEGACY_EXT: "2024 (lower-ranked baseline)"}.get(ext, ext)
                rows.append({"model": model, "target": tgt, "patterns from": ext,
                             "params": json.dumps(e["params"]),
                             "CV AUC": round(best.get("mean_roc_auc", float("nan")), 4)})
            lines += [md_table(pd.DataFrame(rows)), ""]
        if (d / "results_legacy.csv").exists():
            lines.append("`results_legacy.csv` holds this arm's results from before the shared runner "
                         "(hard-label AUC, one seed, no effective search); they are not comparable.\n")
        (d / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(d / "RESULTS.md")
    return written


def main():
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp125x (no "Δ", "±")
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--target")
    ap.add_argument("--phase2-frac", type=float)
    a = ap.parse_args()
    df = load()
    if a.target:
        df = df[df.target == a.target]
    if a.phase2_frac is not None:
        df = df[np.isclose(df.phase2_frac, a.phase2_frac)]
    OUT.mkdir(exist_ok=True)

    s = summary(df)
    s.to_csv(OUT / "ablation_table.csv", index=False)
    disp = pd.DataFrame({
        "arm": s["arm"].map(ARMS).fillna(s["arm"]), "extraction": s["extraction"],
        "model": s["model"], "target": s["target"], "p2_frac": s["phase2_frac"],
        **{{"auc": "AUC", "average_precision": "AP"}.get(m, m):
           [cap(fmt(x, y, n), mo, p) if m == "auc" else fmt(x, y, n) for x, y, n, mo, p in
            zip(s[f"{m}_mean"], s[f"{m}_std"], s["n_seeds"], s["model"], s["phase2_frac"])]
           for m in METRICS},
        "base rate": [f"{v:.4f}" for v in s["test_pos_rate"]],
        "seeds": s["seeds"],
    })
    d = deltas(df)
    d.to_csv(OUT / "deltas.csv", index=False)

    # Every section below the header and up to the bake-off is about the primary target
    # (abs) only; other targets get their own comparison section, random subsets theirs.
    is_abs = s["target"] == PRIMARY_TARGET
    is_random = s["arm"] == RANDOM_ARM
    is_other = is_abs & (s["extraction"] == OTHER_YEAR_EXT)
    is_legacy = is_abs & (s["extraction"] == LEGACY_EXT)
    is_ref = is_abs & (s["arm"] == "baseline_matched_training")
    is_followup = s["arm"].isin(FOLLOWUP_ARMS)
    is_main = (is_abs & ~is_random & ~is_followup
               & ~(s["extraction"].isin([OTHER_YEAR_EXT, LEGACY_EXT])))
    d_abs = d[d["target"] == PRIMARY_TARGET] if len(d) else d
    dcols = ["target", "phase2_frac", "model", "AUC 01b", "AUC 02", "AUC 03", "AUC 04",
             "Δ SHAP sel (02−01b)", "Δ HUIM (03−02)", "Δ total (03−01b)", "Δ HUIM-only (04−01b)"]
    df_abs = df[df["target"] == PRIMARY_TARGET]
    n_rest = len(df) - len(df_abs)
    rest = (f" (+ {n_rest} runs on other targets: target comparison section)" if n_rest else "")
    src = df_abs["source"].drop_duplicates()
    n_fu = int(df_abs.loc[df_abs["arm"].isin(FOLLOWUP_ARMS), "source"].nunique())
    md = ["# Ablation results\n",
          f"Generated by `aggregate.py` from {len(src) - n_fu} arm and {n_fu} follow-up result files, "
          f"{len(df_abs)} runs{rest}. Test set hash(es): {sorted(df_abs['test_hash'].unique())}. "
          "Values are mean ± std over seeds (std omitted for a single seed). "
          "AUC is computed from predicted probabilities. AP = average precision (PR-AUC) of "
          "the positive class; its chance level is the base rate (test positive rate), shown "
          "next to it. Models are always trained and "
          "tested on 2020; arms 02–04 use SHAP rankings / HUIM patterns mined on the 2020 "
          "training days. Results with patterns mined on 2024 are in a separate section "
          "at the end. Follow-up analyses (09, 10) are not ablations; their results are shown as "
          "extra columns next to the arm they relate to (last section, and each arm's RESULTS.md). "
          f"{CAP_MARK} marks LightGBM / CatBoost at phase2_frac 1.0: lower bounds (2000-tree cap, "
          "T6); this applies to their 1.0 rows in every table, marked or not.\n",
          "## Side by side: AUC per feature set (rows) and model (columns)\n",
          f"mean ± std over seeds; **bold** = best model for that feature set; `{LOW_N}`: "
          f"fewer than {MIN_SEEDS} seeds, not reported (see the all-metrics table).\n",
          md_table(pivot(s[is_main])), "", CAP_NOTE + "\n",
          "## Arm × model (all metrics)\n",
          md_table(disp[is_main.to_numpy()].drop(columns="extraction")), ""]
    if len(d):
        md += ["## Where does the gain come from? (seed-matched AUC deltas)\n",
               "Δ SHAP sel isolates feature selection; Δ HUIM isolates adding the HUIM pattern "
               "columns on top of the same SHAP features. Empty cells: that arm has not run yet; "
               f"`{LOW_N}`: fewer than {MIN_SEEDS} seeds, not reported.\n",
               md_table(delta_display(d_abs[d_abs.extraction == PRIMARY_EXT], dcols)), ""]
    if is_other.any():
        sec = is_other | is_legacy | is_ref
        md += ["## Patterns mined on another year (2024)\n", OTHER_YEAR_NOTE + "\n",
               LEGACY_NOTE + "\n",
               "### AUC per feature set and model\n",
               md_table(pivot(s[sec])), "",
               "### All metrics\n",
               md_table(disp[sec.to_numpy()].drop(columns="extraction")), ""]
        if len(d):
            md += ["### Seed-matched AUC deltas with 2024 patterns\n",
                   md_table(delta_display(d_abs[d_abs.extraction == OTHER_YEAR_EXT], dcols)), ""]
    md += target_comparison(s, d)
    md += random_subset_section(s)
    md += followup_section(s, df)
    md += excluded_section()
    bake = HERE / "representation" / "bakeoff" / "RESULTS_GBDT.md"
    if bake.exists():
        body = bake.read_text(encoding="utf-8").split("\n", 1)[1]
        md += ["## Representation bake-off (50k sample, all years) incl. TabFM head\n", body]
    (OUT / "ABLATIONS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if a.target is None and a.phase2_frac is None:  # per-arm files only from the full set
        write_arm_results(s, df)
    print("\n".join(md))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
