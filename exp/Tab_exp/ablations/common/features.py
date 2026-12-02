"""Feature-set construction. Every fitted transform (label maps, scaler,
discretizer, variance filter) is fit on the TRAIN split only.

Modes
-----
all             all raw categorical + continuous columns
shap_only       top_shap_n features of <extraction_dir>/shap_feature_importance.csv
llm_only        top_n features of `importance_file` (same Feature-ranked CSV shape)
shap_plus_huim  top_shap_n SHAP features + top driver/protector HUIM patterns
huim_only       HUIM patterns only
all_plus_huim   all raw features + top driver/protector HUIM patterns (vs `all`: do the
                patterns add information beyond the raw features?)
random_only     top_n features drawn at random (features.subset_seed) from all features;
                extraction = random_k{top_n}_s{subset_seed}, logged to <arm>/subsets.json

HUIM columns are float 0/1 in both modes (so 03 vs 04 differ only by the SHAP
features). Patterns that never fire in TRAIN are dropped: they carry no
information and a zero-variance float column becomes NaN in mambular's scaler.
Patterns are matched against the raw schema, so a pattern may reference a column
that is excluded as a feature (e.g. FL_DAY).
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

SHAP_FILE = "shap_feature_importance.csv"
DRIVERS_FILE = "huim_delay_drivers.csv"
PROTECTORS_FILE = "huim_delay_protectors.csv"
BIN_LABELS = {"VeryLow": 0, "Low": 1, "Mid": 2, "High": 3, "VeryHigh": 4}
UNSEEN = -1  # code for categories absent from train; mambular maps unknowns to its reserved 0


def _resolve(arm_dir: Path, p: str) -> Path:
    p = Path(p)
    return (p if p.is_absolute() else arm_dir / p).resolve()


def extraction_dir(fcfg: dict, arm_dir: Path) -> Path | None:
    return _resolve(arm_dir, fcfg["extraction_dir"]) if fcfg.get("extraction_dir") else None


def _top_ranked(path: Path, n: int, cat_cols, cont_cols):
    top = pd.read_csv(path).head(n)["Feature"].tolist()
    missing = [f for f in top if f not in cat_cols + cont_cols]
    if missing:
        print(f"  !! ranked features not in schema (ignored): {missing}")
    kept_cat = [c for c in cat_cols if c in top]
    kept_cont = [c for c in cont_cols if c in top]
    print(f"  ranking {path.name}: top {n} -> {len(kept_cat)} cat + {len(kept_cont)} cont")
    return kept_cat, kept_cont


def _top_patterns(path: Path, n: int) -> list[str]:
    """Top-n patterns by NUMERIC utility, independent of file order (01_2024_baseline
    wrote its CSVs sorted lexicographically on string utilities). Stable sort: ties
    keep file order."""
    df = (pd.read_csv(path)
          .assign(Utility=lambda d: pd.to_numeric(d["Utility"]))
          .sort_values("Utility", ascending=False, kind="stable"))
    return df.head(n)["Pattern"].tolist()


def _load_patterns(ext: Path, fcfg: dict) -> list[str]:
    d = _top_patterns(ext / DRIVERS_FILE, fcfg["top_drivers_n"])
    p = _top_patterns(ext / PROTECTORS_FILE, fcfg["top_protectors_n"])
    print(f"  HUIM: {len(d)} drivers + {len(p)} protectors from {ext}")
    # A pattern can be both a top driver and a top protector (e.g. delay-cost utilities,
    # where very frequent items dominate both classes): one column per pattern, otherwise
    # duplicate column names break the frame. No-op for the SHAP extractions (no overlap).
    both = [x for x in p if x in set(d)]
    if both:
        print(f"  HUIM: {len(both)} patterns are both drivers and protectors, kept once: {both}")
    return list(dict.fromkeys(d + p))


def huim_col(pattern: str) -> str:
    return "HUIM_" + pattern.replace(" + ", "_").replace("=", "_")


def _parse(pattern: str) -> list[tuple[str, str]]:
    return [tuple(c.strip().split("=", 1)) for c in pattern.split(" + ")]


def _add_huim(splits, patterns, schema, n_bins):
    """Float 0/1 match columns; matching uses RAW values (before encoding).
    The discretizer is fit on TRAIN, exact quantiles (subsample=None) so bins are
    deterministic, only on the continuous columns the patterns reference."""
    conds = {p: _parse(p) for p in patterns}
    for p, cs in conds.items():
        for col, _ in cs:
            if col not in schema["cat"] and col not in schema["cont"]:
                raise ValueError(f"HUIM pattern {p!r} references column {col!r} not in the data schema")
    cont_used = sorted({c for cs in conds.values() for c, _ in cs if c in schema["cont"]})
    disc = None
    if cont_used:
        disc = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                quantile_method="linear", subsample=None)
        disc.fit(splits[0][cont_used])
    for df in splits:
        binned = disc.transform(df[cont_used]) if disc is not None else None
        for pat, cs in conds.items():
            m = np.ones(len(df), dtype=bool)
            for col, val in cs:
                if col in schema["cont"]:
                    m &= binned[:, cont_used.index(col)] == BIN_LABELS[val]
                else:
                    try:
                        m &= (pd.to_numeric(df[col], errors="coerce") == float(val)).fillna(False).to_numpy()
                    except ValueError:
                        m &= (df[col].astype(str) == val).to_numpy()
            df[huim_col(pat)] = m.astype(float)
    return [huim_col(p) for p in patterns]


def _encode(splits, cat_cols, cont_cols):
    """Train-fitted label maps (unseen -> -1) and StandardScaler."""
    tr = splits[0]
    for col in cat_cols:
        mapping = {v: i for i, v in enumerate(sorted(tr[col].astype(str).unique()))}
        for df in splits:
            df[col] = df[col].astype(str).map(mapping).fillna(UNSEEN).astype(np.int64)
    if cont_cols:
        scaler = StandardScaler().fit(tr[cont_cols])
        for df in splits:
            df[cont_cols] = scaler.transform(df[cont_cols])


def random_subset(cat_cols, cont_cols, top_n: int, subset_seed: int):
    """top_n features drawn from sorted(cat + cont) with default_rng(subset_seed); the
    cat / cont split and column order of the schema are kept."""
    pool = sorted(cat_cols + cont_cols)
    if not 0 < top_n <= len(pool):
        raise ValueError(f"top_n={top_n} must be in 1..{len(pool)}")
    chosen = set(np.random.default_rng(subset_seed).choice(pool, top_n, replace=False).tolist())
    return [c for c in cat_cols if c in chosen], [c for c in cont_cols if c in chosen]


def _log_subset(arm_dir: Path, name: str, kcat, kcont):
    """Record the drawn features in <arm>/subsets.json (read-modify-write under an
    O_EXCL lock file: GPU and CPU queue lanes may run this arm at the same time)."""
    path, lock = arm_dir / "subsets.json", arm_dir / "subsets.json.lock"
    t0 = time.time()
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            if time.time() - t0 > 60:  # stale lock from a killed process
                lock.unlink(missing_ok=True)
            time.sleep(0.2)
    try:
        cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        entry = {"cat": list(kcat), "cont": list(kcont)}
        if cur.get(name) != entry:
            cur[name] = entry
            path.write_text(json.dumps(dict(sorted(cur.items())), indent=2), encoding="utf-8")
    finally:
        lock.unlink(missing_ok=True)


def build_features(cfg: dict, arm_dir: Path, df_train, df_val, df_test, cat_cols, cont_cols, schema):
    """Mutates the split frames in place; returns X_train, X_val, X_test, info."""
    fcfg = cfg["features"]
    mode = fcfg["mode"]
    splits = [df_train, df_val, df_test]
    ext = extraction_dir(fcfg, arm_dir)
    info = {"mode": mode, "extraction": ext.parent.name if ext and ext.name == "csvs" else (ext.name if ext else "-")}

    if mode == "all":
        kcat, kcont, huim = cat_cols, cont_cols, []
    elif mode == "shap_only":
        kcat, kcont = _top_ranked(ext / SHAP_FILE, fcfg["top_shap_n"], cat_cols, cont_cols)
        huim = []
    elif mode == "llm_only":
        kcat, kcont = _top_ranked(_resolve(arm_dir, fcfg["importance_file"]), fcfg["top_n"], cat_cols, cont_cols)
        huim = []
        info["extraction"] = Path(fcfg["importance_file"]).stem
    elif mode == "random_only":
        k, sseed = int(fcfg["top_n"]), int(fcfg["subset_seed"])
        kcat, kcont = random_subset(cat_cols, cont_cols, k, sseed)
        huim = []
        # REQUIRED: one name per subset -> own skip key, best_params entry, predictions file
        info["extraction"] = f"random_k{k}_s{sseed}"
        _log_subset(arm_dir, info["extraction"], kcat, kcont)
        print(f"  random subset {info['extraction']}: {len(kcat)} cat + {len(kcont)} cont")
    elif mode in ("shap_plus_huim", "huim_only", "all_plus_huim"):
        huim = _add_huim(splits, _load_patterns(ext, fcfg), schema, fcfg["n_bins"])
        var = df_train[huim].var()
        dropped = [c for c in huim if var[c] <= 1e-8]
        huim = [c for c in huim if c not in dropped]
        info["huim_dropped"] = dropped
        print(f"  HUIM: {len(huim)} kept, {len(dropped)} dropped (constant in train: never or "
              f"always fire): {dropped}")
        if mode == "shap_plus_huim":
            kcat, kcont = _top_ranked(ext / SHAP_FILE, fcfg["top_shap_n"], cat_cols, cont_cols)
        elif mode == "all_plus_huim":  # every raw feature + the patterns: do they add anything?
            kcat, kcont = cat_cols, cont_cols
        else:
            kcat, kcont = [], []
    else:
        raise ValueError(f"unknown features.mode {mode!r}")

    _encode(splits, kcat, kcont)
    features = kcat + huim + kcont

    print(f"  features ({len(features)}): {features}")
    info["features"] = features
    info["cat_features"] = list(kcat)  # label-encoded categoricals (CatBoost cat_features)
    return df_train[features], df_val[features], df_test[features], info
