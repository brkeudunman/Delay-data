"""
weekend_report.py — aggregate/WEEKEND_REPORT.md from the queue state + aggregate outputs.

Reads queue/state.json + jobs.yaml (what finished / failed and why) and the files that
aggregate.py writes (ABLATIONS.md sections, ablation_table.csv, deltas.csv). Writes:
queue summary, failures with error tails, abs vs late, 2024 cross-year (sorted vs
lower-ranked baseline), 02b vs 06.1 / 06.2, random-subset percentiles, and DRAFT text for
SUM_best_results.md / the READMEs (it never edits those files).

    uv run python exp/Tab_exp/ablations/queue/weekend_report.py
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ABL = HERE.parent
AGG = ABL / "aggregate"
DEEP = ["MLP", "AutoInt", "ResNet", "FTTransformer"]
MODELS = DEEP + ["LightGBM", "XGBoost", "CatBoost"]
LATE_EXT, PRIMARY_EXT = "03_2020_train_late", "02_2020_train"


def section(md: str, heading: str) -> str:
    """The '## heading...' section of ABLATIONS.md (up to the next '## ')."""
    out, on = [], False
    for line in md.splitlines():
        if line.startswith("## "):
            if on:
                break
            on = line.startswith(f"## {heading}")
        if on:
            out.append(line)
    return "\n".join(out[1:]).strip()


def auc(s, arm, ext, model, p2, target="abs"):
    x = s[(s.arm == arm) & (s.extraction == ext) & (s.model == model) &
          np.isclose(s.phase2_frac, p2) & (s.target == target) & (s.n_seeds >= 3)]
    return x.auc_mean.iloc[0] if len(x) else np.nan


def f4(v, sign=False):
    return "–" if pd.isna(v) else (f"{v:+.4f}" if sign else f"{v:.4f}")


def queue_summary(final):
    L = ["## Queue\n"]
    try:
        jobs = yaml.safe_load((HERE / "jobs.yaml").read_text(encoding="utf-8"))["jobs"]
        st = json.loads((HERE / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return L + [f"(queue state not available: {e})", ""]
    rows = {}
    for j in jobs:
        rows.setdefault(j["block"], {"done": 0, "running": 0, "pending": 0, "failed": 0, "blocked": 0})
        rows[j["block"]][st.get(j["id"], {}).get("status", "pending")] += 1
    L += [f"{'Final' if final else 'Interim'} report, {dt.datetime.now():%Y-%m-%d %H:%M}. "
          f"Live view: `queue/queue_status.md`.\n",
          "| block | done | running | pending | failed | blocked |", "|---|---|---|---|---|---|"]
    L += [f"| {b} | " + " | ".join(str(c[k]) for k in ("done", "running", "pending", "failed", "blocked")) + " |"
          for b, c in rows.items()]
    bad = [j for j in jobs if st.get(j["id"], {}).get("status") in ("failed", "blocked")]
    L += ["", f"### Failed / blocked jobs ({len(bad)})\n"]
    for j in bad:
        s = st[j["id"]]
        L += [f"- `{j['id']}` — **{s['status']}**: {s.get('note', '')} (attempts {s.get('attempts')}, "
              f"log `queue/{s.get('log', '')}`)", "", "  ```",
              *["  " + l for l in (s.get("error_tail") or "(no output)").splitlines()[-12:]], "  ```"]
    return L + [""]


def drafts(s, d):
    L = ["## Draft text (for SUM_best_results.md / READMEs — not applied, verify first)\n"]
    # late robustness
    late = s[s.target == "late"]
    if len(late):
        L.append("**Robustness: late target** (ARR_DELAY > 15, 8.4% positives; see "
                 "[target_breakdown.md](aggregate/target_breakdown.md)):\n")
        for p2 in (0.1, 1.0):
            a = {m: auc(s, "baseline_matched_training", "-", m, p2, "abs") for m in MODELS}
            l = {m: auc(s, "baseline_matched_training", "-", m, p2, "late") for m in MODELS}
            ok = [m for m in MODELS if not (pd.isna(a[m]) or pd.isna(l[m]))]
            if len(ok) >= 3:
                rho = pd.Series([a[m] for m in ok]).rank().corr(pd.Series([l[m] for m in ok]).rank())
                L.append(f"- Model ranking on all features, p2={p2}: abs "
                         f"{' > '.join(sorted(ok, key=lambda m: -a[m]))}; late "
                         f"{' > '.join(sorted(ok, key=lambda m: -l[m]))} (Spearman ρ = {rho:.2f}).")
        dl = d[(d.target == "late") & (d.extraction == LATE_EXT)] if len(d) else d
        for p2 in (0.1, 1.0):
            x = dl[np.isclose(dl.phase2_frac, p2)] if len(dl) else dl
            if len(x) and x["Δ HUIM (03−02)"].notna().any():
                h, sel = x["Δ HUIM (03−02)"], x[x.model.isin(DEEP)]["Δ SHAP sel (02−01b)"]
                L.append(f"- p2={p2}: Δ HUIM (03 − 02) on late ranges {h.min():+.4f} … {h.max():+.4f} "
                         f"over models; Δ SHAP top-10 vs all features for the deep models "
                         f"{sel.min():+.4f} … {sel.max():+.4f}.")
        L.append("")
    # random subsets
    r = s[(s.arm == "random_subset") & (s.target == "abs")].copy()
    if len(r):
        r["k"] = r.extraction.str.extract(r"random_k(\d+)_s")[0].astype(int)
        L.append("**Ten SHAP features vs random ten** (abs, training seed 42 per random subset):\n")
        for p2 in (0.1, 1.0):
            parts = []
            for m in MODELS:
                vals = r[(r.k == 10) & (r.model == m) & np.isclose(r.phase2_frac, p2)].auc_mean.to_numpy()
                v = auc(s, "shap_only", PRIMARY_EXT, m, p2)
                if len(vals) >= 3 and not pd.isna(v):
                    pct = 100 * ((vals < v).sum() + 0.5 * (vals == v).sum()) / len(vals)
                    parts.append(f"{m} {v:.4f} vs random {np.median(vals):.4f} median "
                                 f"[{vals.min():.4f}, {vals.max():.4f}], p{pct:.0f} of {len(vals)}")
            if parts:
                L.append(f"- p2={p2}: " + "; ".join(parts) + ".")
        L.append("")
    # 2024 sorted vs lower-ranked baseline
    L.append("**2024 cross-year, top-ranked vs lower-ranked patterns** (Δ AUC = 01_2024_sorted − "
             "01_2024_baseline, same mining):\n")
    for arm, lab in (("shap_plus_huim", "03"), ("huim_only", "04")):
        for p2 in (0.1, 1.0):
            parts = [f"{m} {f4(auc(s, arm, '01_2024_sorted', m, p2) - auc(s, arm, '01_2024_baseline', m, p2), True)}"
                     for m in MODELS]
            L.append(f"- {lab}, p2={p2}: " + ", ".join(parts))
    return L + [""]


def table_02b(s):
    arms = [("shap_top5", PRIMARY_EXT, "02b SHAP top-5"),
            ("llm_top5_datafree", "llm_feature_importance_datafree", "06.1 LLM top-5 data-free"),
            ("llm_top5_datainformed", "llm_feature_importance_datainformed", "06.2 LLM top-5 data-informed")]
    L = ["## 02b SHAP top-5 vs LLM top-5 (abs, AUC mean over 3 seeds)\n"]
    for p2 in (0.1, 1.0):
        L += [f"phase2_frac {p2}\n", "| feature set | " + " | ".join(MODELS) + " |",
              "|---|" + "---|" * len(MODELS)]
        for arm, ext, lab in arms:
            L.append(f"| {lab} | " + " | ".join(f4(auc(s, arm, ext, m, p2)) for m in MODELS) + " |")
        L.append("")
    return L


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    md = (AGG / "ABLATIONS.md").read_text(encoding="utf-8") if (AGG / "ABLATIONS.md").exists() else ""
    s = pd.read_csv(AGG / "ablation_table.csv")
    d = pd.read_csv(AGG / "deltas.csv") if (AGG / "deltas.csv").exists() else pd.DataFrame()

    def sec(title, heading, empty):
        body = section(md, heading)
        return [f"## {title}\n", body if body else empty, ""]

    L = ["# Weekend report\n",
         "Generated by `queue/weekend_report.py` from `queue/state.json` and the outputs of "
         "`aggregate.py` (source of truth: `aggregate/ABLATIONS.md`). Numbers: mean ± std over "
         "seeds 42/43/44 unless noted; cells with fewer than 3 seeds are not reported.\n"]
    L += queue_summary(a.final)
    L += sec("abs vs late (AUC and PR-AUC with base rates)", "Target comparison",
             "No `late` results yet.")
    L += sec("2024 cross-year results (01_2024_sorted, with the lower-ranked baseline)",
             "Patterns mined on another year", "No 2024 results.")
    L += table_02b(s)
    L += sec("Random-subset baseline (percentiles)", "Random-subset baseline", "No random-subset results yet.")
    L += drafts(s, d)
    paired = [p for p in ("paired_tests.md", "paired_tests_late.md") if (AGG / p).exists()]
    if paired:
        L += ["## Paired DeLong tests\n", "See " + ", ".join(f"`aggregate/{p}`" for p in paired) +
              " (per-seed p-values overstate significance; judge against the seed std).", ""]
    (AGG / "WEEKEND_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {AGG / 'WEEKEND_REPORT.md'}")


if __name__ == "__main__":
    main()
