"""
llm_rank.py — LLM-Select (LLM-Score) feature ranking with any Ollama model, for the columns of
arm 12's SHAP x LLM grid. Same method, prompts and settings as arm 05 (whose qwen2.5:7b rankings
are read in place, not rerun): reuses 05's helpers/llm_client.py (system + user prompt, JSON
parsing, retries), helpers/feature_descriptions.yaml, and helpers/config.yaml (n_repeats 3,
temperature 0.5, target description, timeout), all read-only.

Writes, per (model, variant):
  <out-dir>/<model_slug>_<variant>.csv    Feature, LLM_Score, LLM_Score_std, Reasoning (sorted, like
                                          05's llm_feature_importance_*.csv; consumable by llm_only)
  <out-dir>/<model_slug>_<variant>.json   model tag, variant, settings, n replies, timestamp
  <out-dir>/raw/<model_slug>_<variant>/<feature>_rep<k>.json   every reply (audit trail)

Resumable: a (feature, repeat) whose raw reply file exists is not queried again, so a Colab
disconnect loses at most one call. Delete the raw folder to rescore from scratch.

    uv run python exp/Tab_exp/ablations/fusion/12_shap_llm_fusion/llm_rank.py --model llama3.1:8b
        [--variant data_free|data_informed] [--host http://localhost:11434] [--out-dir DIR]
        [--sample-file llm_sample_raw.csv]   # data_informed only (05's 100 train rows; not in git)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rankers as R  # noqa: E402

B05 = R.ABL / "llm/05_baseline_100_data"
HELPERS = B05 / "helpers"
sys.path.insert(0, str(HELPERS))
from llm_client import OllamaScorer  # noqa: E402  (05's client, unchanged)

LS = yaml.safe_load((HELPERS / "config.yaml").read_text(encoding="utf-8"))["llm_select"]


def _run05():
    """05's run.py as a module (for build_data_block); its import only reads helpers/config.yaml."""
    spec = importlib.util.spec_from_file_location("ablation05_run", B05 / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score_all(scorer: OllamaScorer, features: dict, data_block: str | None, n_repeats: int,
              raw_dir: Path, label: str) -> tuple[pd.DataFrame, int, int]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows, n_new, n_reused = [], 0, 0
    for i, (feat, meta) in enumerate(features.items(), 1):
        scores, reasoning = [], ""
        for rep in range(n_repeats):
            f = raw_dir / f"{feat}_rep{rep}.json"
            if f.is_file():
                rec = json.loads(f.read_text(encoding="utf-8"))
                n_reused += 1
            else:
                try:
                    res = scorer.score_feature(feat, meta, data_block=data_block, seed=rep)
                except Exception as exc:  # noqa: BLE001 — keep the long run alive; rerun fills gaps
                    print(f"    ! {feat} rep{rep}: {exc}", flush=True)
                    continue
                rec = {"feature": feat, "rep": rep, "score": res.score, "reasoning": res.reasoning,
                       "raw": res.raw, "model": scorer.model}
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(f)  # atomic: a disconnect never leaves a half-written reply
                n_new += 1
            scores.append(float(rec["score"]))
            reasoning = reasoning or rec.get("reasoning", "")
        mean = float(np.mean(scores)) if scores else float("nan")
        std = float(np.std(scores)) if scores else float("nan")
        rows.append({"Feature": feat, "LLM_Score": mean, "LLM_Score_std": std, "Reasoning": reasoning,
                     "_n": len(scores)})
        print(f"  [{label}] {i:2d}/{len(features)}  {feat:<20} score={mean:.3f} +/- {std:.3f}  "
              f"(n={len(scores)})", flush=True)
    # stable sort: ties keep feature_descriptions.yaml order (deterministic file order)
    df = pd.DataFrame(rows).sort_values("LLM_Score", ascending=False, kind="stable", ignore_index=True)
    return df, n_new, n_reused


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LLM-Score feature ranking with an Ollama model (arm 12 grid).")
    ap.add_argument("--model", required=True, help="Ollama tag, e.g. llama3.1:8b, gemma2:9b, mistral:7b")
    ap.add_argument("--variant", choices=R.VARIANTS, default="data_free")
    ap.add_argument("--host", default=LS["ollama_host"])
    ap.add_argument("--out-dir", default=str(R.LLM_DIR))
    ap.add_argument("--n-repeats", type=int, default=LS["n_repeats"])
    ap.add_argument("--temperature", type=float, default=LS["temperature"])
    ap.add_argument("--timeout", type=float, default=LS.get("request_timeout", 120))
    ap.add_argument("--sample-file", help="data_informed: CSV of raw train rows "
                    "(default: 05's output/llm_sample_raw.csv, made by its export_raw_for_llm.py)")
    a = ap.parse_args(argv)

    if R.model_slug(a.model) == R.model_slug(R.QWEN):
        print(f"note: {R.QWEN} rankings come from arm 05 and are read in place; scoring again anyway "
              f"into {a.out_dir} (they take precedence only if 05's files are missing).")
    features = yaml.safe_load((HELPERS / LS["feature_desc_file"]).read_text(encoding="utf-8"))
    data_block = None
    if a.variant == "data_informed":
        sample = Path(a.sample_file) if a.sample_file else (HELPERS / LS["sample_file"]).resolve()
        if not sample.is_file():
            raise SystemExit(f"data_informed needs the 100 raw train rows: {sample} not found. Create it with "
                             "llm/05_baseline_100_data/helpers/export_raw_for_llm.py (needs the 2020 CSV) and "
                             "pass --sample-file.")
        data_block = _run05().build_data_block(sample, LS.get("max_data_rows", 100))

    key = R.llm_key(a.model, a.variant)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scorer = OllamaScorer(model=a.model, host=a.host, temperature=a.temperature, timeout=a.timeout,
                          target=LS["target_description"])
    print(f"LLM-Score: model {a.model}, variant {a.variant}, {len(features)} features x {a.n_repeats} "
          f"repeats, temperature {a.temperature} -> {out / (key + '.csv')}", flush=True)
    t0 = time.time()
    df, n_new, n_reused = score_all(scorer, features, data_block, a.n_repeats, out / "raw" / key, key)
    incomplete = df.loc[df["_n"] < a.n_repeats, "Feature"].tolist()
    df = df.drop(columns="_n")
    if df["LLM_Score"].isna().any():
        raise SystemExit(f"no score at all for {df.loc[df['LLM_Score'].isna(), 'Feature'].tolist()}: "
                         "rerun (finished replies are kept) or check the Ollama server")
    df.to_csv(out / f"{key}.csv", index=False)
    meta = {"model": a.model, "variant": a.variant, "method": "llm_score (LLM-Select)",
            "n_repeats": a.n_repeats, "temperature": a.temperature,
            "prompts": "llm/05_baseline_100_data/helpers/llm_client.py + feature_descriptions.yaml",
            "replies_new": n_new, "replies_reused": n_reused, "incomplete_features": incomplete,
            "seconds": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / f"{key}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nwrote {out / (key + '.csv')} ({n_new} new replies, {n_reused} reused)")
    if incomplete:
        print(f"WARNING: fewer than {a.n_repeats} replies for {incomplete}: rerun to fill them in.")
    print("top-10:", ", ".join(df["Feature"].head(10)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
