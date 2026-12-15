"""
rankers.py — the feature rankings arm 12 combines, the feature universe, and Reciprocal Rank
Fusion. Shared by build_matrices.py, build_grid.py and screen_grid.py. No heavy imports.

A ranking is the row order of a `Feature,<score>...` CSV: that is what the runner's
features.mode llm_only / shap_only select with head(top_n).

SHAP rankers  — the model whose predictions SHAP explains (grid rows).
LLM rankers   — LLM-Select (LLM-Score) per Ollama model and prompt variant (grid columns):
                qwen2.5:7b from arm 05 (read in place), the others from llm_rank.py in
                ./llm_rankings/<model_slug>_<variant>.csv (+ .json sidecar with the model tag).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent          # .../ablations/fusion/12_shap_llm_fusion
ABL = HERE.parents[1]                               # .../exp/Tab_exp/ablations
TAB = ABL.parent                                # .../exp/Tab_exp
REPO = TAB.parents[1]
LLM_DIR = HERE / "llm_rankings"
FUSED_DIR = HERE / "fused"
VARIANTS = ("data_free", "data_informed")
RRF_K = 60

# key: (label, path, required). Optional ones (arms 11 / 13, built in parallel) are used when present.
SHAP_RANKERS = {
    "mlp_shap_2020": ("MLP-SHAP 2020", TAB / "shap_huim_extractions/02_2020_train/csvs/shap_feature_importance.csv", True),
    "mlp_shap_2024": ("MLP-SHAP 2024", TAB / "shap_huim_extractions/01_2024_baseline/csvs/shap_feature_importance.csv", True),
    "catboost_shap": ("CatBoost-SHAP", ABL / "shap/10_catboost_check/catboost_shap_ranking.csv", True),
    "xgboost_shap": ("XGBoost-SHAP", ABL / "shap/11_xgb_shap_top10/xgboost_shap_ranking.csv", False),
    "tabpfn_shap": ("TabPFN-SHAP", ABL / "shap/13_tabpfn_shap/tabpfn_shap_ranking.csv", False),
}
# Grid rows: 2020 rankings only (MLP-SHAP 2024 is the cross-year check, kept in the matrices).
GRID_SHAP = ["mlp_shap_2020", "catboost_shap", "xgboost_shap", "tabpfn_shap"]
QWEN = "qwen2.5:7b"
QWEN_05 = {"data_free": ABL / "llm/05_baseline_100_data/output/llm_feature_importance_datafree.csv",
           "data_informed": ABL / "llm/05_baseline_100_data/output/llm_feature_importance_datainformed.csv"}
# old keys (first version of fusion.yaml) -> current keys
ALIASES = {"llm_datafree": "qwen2-5-7b_data_free", "llm_datainformed": "qwen2-5-7b_data_informed"}


def model_slug(model: str) -> str:
    """Ollama tag -> file-name part: 'llama3.1:8b' -> 'llama3-1-8b' (no dots: the runner's
    extraction key is Path(importance_file).stem)."""
    return re.sub(r"[^A-Za-z0-9]+", "-", model).strip("-").lower()


def llm_key(model: str, variant: str) -> str:
    return f"{model_slug(model)}_{variant}"


def _variant_label(v: str) -> str:
    return v.replace("_", "-")


def llm_rankers(llm_dir: Path = LLM_DIR) -> dict[str, tuple[str, Path]]:
    """key -> (label, csv). qwen2.5:7b from arm 05 first, then llm_rankings/*.csv sorted."""
    out = {}
    for v, p in QWEN_05.items():
        if p.is_file():
            out[llm_key(QWEN, v)] = (f"{QWEN} {_variant_label(v)}", p)
    for p in sorted(Path(llm_dir).glob("*.csv")) if Path(llm_dir).is_dir() else []:
        key = p.stem
        if key in out:
            continue
        meta = p.with_suffix(".json")
        if meta.is_file():
            m = json.loads(meta.read_text(encoding="utf-8"))
            label = f"{m['model']} {_variant_label(m['variant'])}"
        else:
            label = key
        out[key] = (label, p)
    return out


def shap_rankers(note=print) -> dict[str, tuple[str, Path]]:
    out = {}
    for key, (label, path, required) in SHAP_RANKERS.items():
        if path.is_file():
            out[key] = (label, path)
        elif required:
            raise SystemExit(f"required ranker {label} missing: {path}")
        else:
            note(f"ranker {label} skipped: {show(path)} does not exist (yet)")
    return out


def read_ranking(path: Path) -> list[str]:
    return pd.read_csv(path)["Feature"].astype(str).tolist()


def show(p: Path) -> str:
    """Repo-relative path when inside the repo, so outputs do not depend on the checkout location."""
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return Path(p).as_posix()


# ── feature universe ─────────────────────────────────────────────────────────
def base_config() -> dict:
    return yaml.safe_load((ABL / "common/base_config.yaml").read_text(encoding="utf-8"))


def data_info_candidates(override: str | None) -> list[Path]:
    cfg = base_config()
    name = cfg["data"]["yaml_info"]
    cands = [Path(override)] if override else []
    return cands + [Path(cfg["paths"]["data_dir"]) / name, REPO / "Datasets/Aeolus/Flight_Tab/Tab" / name]


def feature_universe(override: str | None, rankings: dict[str, list[str]], note=print) -> tuple[list[str], str]:
    """Features the ablations can select: data_info categorical + continuous minus exclude_cols
    (same rule as common/data.load_splits). Without data_info (e.g. Colab, data not cloned):
    the union of the rankers' features minus exclude_cols."""
    exclude = set(base_config()["features"]["exclude_cols"])
    for p in data_info_candidates(override):
        if p.is_file():
            info = yaml.safe_load(p.read_text(encoding="utf-8"))["columns_info"]
            feats = [c for c in info["Categorical Features"] + info["Continuous Features"] if c not in exclude]
            return feats, f"{show(p)} minus {sorted(exclude)}"
    if override:
        raise SystemExit(f"--data-info {override} not found")
    union = sorted({f for r in rankings.values() for f in r} - exclude)
    note(f"data_info not found: feature universe = union of the rankers' features minus "
         f"{sorted(exclude)} ({len(union)} features)")
    return union, f"union of ranker features minus {sorted(exclude)} (data_info not found)"


def categorical_features(override: str | None = None) -> set[str] | None:
    """data_info's categorical columns (label-encoded by the runner), or None without data_info."""
    for p in data_info_candidates(override):
        if p.is_file():
            return set(yaml.safe_load(p.read_text(encoding="utf-8"))["columns_info"]["Categorical Features"])
    return None


def restrict(rankings: dict[str, list[str]], universe: list[str], labels: dict[str, str]):
    """Keep universe features in file order; report extra and missing ones."""
    report, uni, out = [], set(universe), {}
    for key, feats in rankings.items():
        extra = [f for f in feats if f not in uni]
        missing = [f for f in universe if f not in feats]
        out[key] = [f for f in feats if f in uni]
        if extra:
            report.append(f"{labels[key]}: dropped (not selectable) {extra}")
        if missing:
            report.append(f"{labels[key]}: MISSING {missing} (rank left empty; adds 0 to a fusion score)")
    return out, report


# ── fusion ───────────────────────────────────────────────────────────────────
def rrf(ranked: dict[str, list[str]], universe: list[str], weights: dict[str, float],
        k: float = RRF_K) -> pd.DataFrame:
    """score(f) = sum_r w_r / (k + rank_r(f)); a feature missing from a ranker adds 0.
    Ties -> better rank in the first ranker of `weights`, then feature name."""
    names = list(weights)
    absent = [n for n in names if n not in ranked]
    if absent:
        raise SystemExit(f"fusion rankers not available: {absent}")
    rows = []
    for f in universe:
        row = {"Feature": f, "RRF_Score": 0.0}
        for n in names:
            rk = ranked[n].index(f) + 1 if f in ranked[n] else np.nan
            row[f"rank_{n}"] = rk
            if not np.isnan(rk):
                row["RRF_Score"] += weights[n] / (k + rk)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["_tie"] = df[f"rank_{names[0]}"].fillna(len(universe) + 1)
    df = df.sort_values(["RRF_Score", "_tie", "Feature"], ascending=[False, True, True]).drop(columns="_tie")
    for c in df.columns:
        if c.startswith("rank_"):
            df[c] = df[c].astype("Int64")
    return df.reset_index(drop=True)


def cell_name(shap_key: str | None, llm_k: str | None) -> str:
    """fused/<shap>__<llm>.csv for a fusion cell; pure rankings: <shap>__only / only__<llm>."""
    return f"{shap_key or 'only'}__{llm_k or 'only'}"
