"""
make_jobs.py — writes jobs.yaml for run_queue.py (priority order = file order).

Lanes: gpu (deep models, one job at a time), cpu (GBDTs and scripts, one at a time).
Each runner job = one run.py call: arm x model list x seed x target x phase2_frac x
extraction. Per (arm, lane): seed 42 at p2=0.1 (Phase-1 search) -> seeds 43/44 with
--reuse-params -> seeds 42/43/44 at p2=1.0 with --reuse-params. Within a block, every
arm's seed-42 job comes before any arm's seed-43/44 job, and those before p2=1.0, so
whatever is unfinished on Sunday is the least valuable part.

`after`: soft dependencies (wait until done OR failed: a reuse job without params just
searches itself). `requires`: hard dependencies (if one failed, this job is blocked).

    uv run python exp/Tab_exp/ablations/queue/make_jobs.py
"""
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
A = "exp/Tab_exp/ablations"
DEEP = "MLP,AutoInt,ResNet,FTTransformer"
GBDT = "LightGBM,XGBoost,CatBoost"
LANE_MODELS = {"gpu": DEEP, "cpu": GBDT}
EXT_ARG = "--set features.extraction_dir=../../../shap_huim_extractions/{}/csvs"

# estimates (h) / timeouts (h), from the results.csv timestamps and logs of 02 / 02b:
# 02b seed 42 (search, 7 models) ~2.0 h; seeds 43/44 ~5 min; p2=1.0 ~30-37 min per seed.
EST = {("gpu", "search"): 3.0, ("gpu", "reuse"): 0.15, ("gpu", "full"): 0.8,
       ("cpu", "search"): 0.5, ("cpu", "reuse"): 0.05, ("cpu", "full"): 0.25}
TIMEOUT = {("gpu", "search"): 8, ("gpu", "reuse"): 1.5, ("gpu", "full"): 4,
           ("cpu", "search"): 3, ("cpu", "reuse"): 1, ("cpu", "full"): 2}

jobs = []


def runner_job(block, arm, lane, seed, p2, target, ext_name, extra=(), after=(), requires=(),
               est_scale=1.0, tag=""):
    phase = "search" if (seed == 42 and p2 == 0.1) else ("reuse" if p2 == 0.1 else "full")
    # --reuse-params on EVERY job, also the seed-42 "search" jobs: a stored Phase-1 entry with
    # a matching signature is reused, a missing one is searched and saved. Without it the
    # runner re-searches and OVERWRITES existing best_params entries (e.g. when a search job
    # is retried after a crash, or an earlier process already saved some models' entries).
    # Phase 1 is seeded by run.phase1_seed (42), so the params don't depend on the job's seed.
    args = [f"{A}/{arm}/run.py", "--seed", str(seed), "--target", target,
            "--models", LANE_MODELS[lane], *extra, "--reuse-params"]
    if p2 != 0.1:
        args += ["--set", f"training.phase2_frac={p2}"]
    jid = f"{block}__{Path(arm).name}{tag}__{target}__{lane}__s{seed}__p{p2}"
    jobs.append({"id": jid, "block": block, "lane": lane, "kind": "runner", "args": args,
                 "expect": {"arm": arm, "models": LANE_MODELS[lane].split(","), "seed": seed,
                            "target": target, "phase2_frac": p2, "extraction": ext_name},
                 "after": list(after), "requires": list(requires),
                 "est_h": round(EST[(lane, phase)] * est_scale, 2),
                 "timeout_h": TIMEOUT[(lane, phase)]})
    return jid


def three_stage(block, arms, target, lanes=("gpu", "cpu"), requires=(), est_scale=None):
    """arms: list of (arm_dir, extraction_name, extra_args, tag)."""
    s42, s4344 = {}, {}
    for arm, ext, extra, tag in arms:
        for lane in lanes:
            s42[(arm, tag, lane)] = runner_job(block, arm, lane, 42, 0.1, target, ext, extra,
                                               requires=requires, tag=tag,
                                               est_scale=(est_scale or {}).get(arm, 1.0))
    for arm, ext, extra, tag in arms:
        for lane in lanes:
            s4344[(arm, tag, lane)] = [runner_job(block, arm, lane, s, 0.1, target, ext, extra,
                                                  after=[s42[(arm, tag, lane)]], requires=requires, tag=tag)
                                       for s in (43, 44)]
    for arm, ext, extra, tag in arms:
        for lane in lanes:
            for s in (42, 43, 44):
                runner_job(block, arm, lane, s, 1.0, target, ext, extra,
                           after=s4344[(arm, tag, lane)], requires=requires, tag=tag)


def script_job(block, jid, lane, args, timeout_h, est_h, skip_if_exists=(), after=(), requires=()):
    jobs.append({"id": jid, "block": block, "lane": lane, "kind": "script", "args": args,
                 "skip_if_exists": list(skip_if_exists), "after": list(after),
                 "requires": list(requires), "est_h": est_h, "timeout_h": timeout_h})
    return jid


# ── 1. TODO 5: 2024 cross-year rerun, patterns ranked numerically (01_2024_sorted) ────────
S24 = "01_2024_sorted"
three_stage("1_todo5_2024_sorted",
            [(arm, S24, EXT_ARG.format(S24).split(" ", 1), "") for arm in ("huim/03_shap_plus_huim", "huim/04_huim_only")],
            "abs")

# ── 2. TODO 3: AP backfill on existing predictions ──────────────────────────────────────
script_job("2_todo3_ap_backfill", "2_todo3_ap_backfill__cpu", "cpu",
           [f"{A}/aggregate/backfill_ap.py"], timeout_h=2, est_h=0.2)

# ── 3. TODO 6: late target: extraction, then 01b / 02 / 03 / 04 ─────────────────────────
LATE = "03_2020_train_late"
late_csvs = f"exp/Tab_exp/shap_huim_extractions/{LATE}/csvs"
ext_job = script_job("3_todo6_late", "3_todo6_late__extraction__cpu", "cpu",
                     [f"exp/Tab_exp/shap_huim_extractions/{LATE}/run.py"], timeout_h=3, est_h=0.6,
                     skip_if_exists=[f"{late_csvs}/{f}" for f in
                                     ("shap_feature_importance.csv", "huim_delay_drivers.csv",
                                      "huim_delay_protectors.csv", "extraction_meta.json")])
late_ext = EXT_ARG.format(LATE).split(" ", 1)
three_stage("3_todo6_late", [("baseline/01b_baseline_matched_training", "-", [], "")], "late",
            est_scale={"baseline/01b_baseline_matched_training": 1.2})
three_stage("3_todo6_late", [(arm, LATE, late_ext, "") for arm in
                             ("shap/02_shap_only", "huim/03_shap_plus_huim", "huim/04_huim_only")],
            "late", requires=[ext_job])

# ── 4. TODO 4: 02b SHAP top-5 (abs; already complete -> verified and skipped) ───────────
three_stage("4_todo4_02b", [("shap/02b_shap_top5", "02_2020_train", [], "")], "abs")

# ── 5. TODO 7: random feature subsets, abs, training seed 42 ────────────────────────────
# GBDTs: all 10 subsets. Deep models: subsets 0..4 first; 5..9 appended as the lowest-
# priority GPU block (TODO 7 keeps deep models to 0..4 only if compute is short; with the
# estimates the GPU lane would otherwise idle for the last ~35 h of the window).
for lane, subsets in (("cpu", range(10)), ("gpu", range(5)), ("gpu", range(5, 10))):
    p01 = {}
    for k in (10, 5):
        for s in subsets:
            extra = ["--set", f"features.top_n={k}", "--set", f"features.subset_seed={s}"]
            p01[(k, s)] = runner_job("5_todo7_random", "baseline/07_random_subset", lane, 42, 0.1, "abs",
                                     f"random_k{k}_s{s}", extra, tag=f"_k{k}_s{s}",
                                     est_scale=0.7 if lane == "gpu" else 1.0)
    for k in (10, 5):
        for s in subsets:
            extra = ["--set", f"features.top_n={k}", "--set", f"features.subset_seed={s}"]
            jid = runner_job("5_todo7_random", "baseline/07_random_subset", lane, 42, 1.0, "abs",
                             f"random_k{k}_s{s}", extra, after=[p01[(k, s)]], tag=f"_k{k}_s{s}")

# ── separate job file: arm 08 (all features + HUIM) on late ─────────────────────────────
# `make_jobs.py 08` writes jobs_08.yaml only (run with --jobs jobs_08.yaml --workdir run_08),
# so the unfinished jobs of jobs.yaml are left untouched.
import sys  # noqa: E402
if sys.argv[1:] == ["08"]:
    jobs.clear()
    three_stage("8_all_plus_huim_late", [("huim/08_all_plus_huim", LATE, late_ext, "")], "late")
    ids = [j["id"] for j in jobs]
    agg = script_job("9_final", "9_final__aggregate__cpu", "cpu", [f"{A}/aggregate.py"],
                     timeout_h=1, est_h=0.1, after=ids)
    pairs = []
    for a, b in (("huim/03_shap_plus_huim", "baseline/01b_baseline_matched_training"), ("huim/03_shap_plus_huim", "shap/02_shap_only"),
                 ("shap/02_shap_only", "baseline/01b_baseline_matched_training"), ("huim/08_all_plus_huim", "baseline/01b_baseline_matched_training")):
        pairs += ["--pair", a, b]
    pt = script_job("9_final", "9_final__paired_late__cpu", "cpu", [f"{A}/paired_test.py", "--target", "late", *pairs],
                    timeout_h=3, est_h=0.5, after=[agg])
    script_job("9_final", "9_final__report__cpu", "cpu", [f"{A}/queue/weekend_report.py"],
               timeout_h=1, est_h=0.1, after=[pt])
    out = HERE / "jobs_08.yaml"
    out.write_text("# Generated by `make_jobs.py 08` — arm 08 on late only.\n"
                   + yaml.safe_dump({"jobs": jobs}, sort_keys=False, width=120), encoding="utf-8")
    print(f"wrote {out}: {len(jobs)} jobs")
    for lane in ("gpu", "cpu"):
        lj = [j for j in jobs if j["lane"] == lane]
        print(f"  {lane}: {len(lj)} jobs, est {sum(j['est_h'] for j in lj):.1f} h")
    sys.exit(0)

# ── separate job file: arm 09 (encoding swap: coordinates <-> airport index), abs ────────
# `make_jobs.py 09` writes jobs_09.yaml only (run with --jobs jobs_09.yaml --workdir run_09).
if sys.argv[1:] == ["09"]:
    jobs.clear()
    variants = [("followups/09_encoding_swap", "llm10_plus_coords", [], "_coords"),
                ("followups/09_encoding_swap", "shap5_index",
                 ["--set", "features.importance_file=shap5_index.csv", "--set", "features.top_n=4"], "_index")]
    three_stage("9_encoding_swap", variants, "abs")
    ids = [j["id"] for j in jobs]
    script_job("9_final", "9_final__checkpoint__cpu", "cpu",
               ["exp/Tab_exp/ablations/queue/checkpoint.py", "--final"], timeout_h=4, est_h=0.7, after=ids)
    out = HERE / "jobs_09.yaml"
    out.write_text("# Generated by `make_jobs.py 09` — arm 09 encoding swap, abs.\n"
                   + yaml.safe_dump({"jobs": jobs}, sort_keys=False, width=120), encoding="utf-8")
    print(f"wrote {out}: {len(jobs)} jobs")
    for lane in ("gpu", "cpu"):
        lj = [j for j in jobs if j["lane"] == lane]
        print(f"  {lane}: {len(lj)} jobs, est {sum(j['est_h'] for j in lj):.1f} h")
    sys.exit(0)

# ── 9. final: backfill, aggregate, paired tests, weekend report (also run periodically) ──
all_ids = [j["id"] for j in jobs]
script_job("9_final", "9_final__checkpoint__cpu", "cpu",
           ["exp/Tab_exp/ablations/queue/checkpoint.py", "--final"], timeout_h=4, est_h=0.7,
           after=all_ids)

out = HERE / "jobs.yaml"
header = ("# Generated by make_jobs.py — edit that script, not this file.\n"
          f"# {len(jobs)} jobs; priority = order below (each lane takes its first runnable job).\n")
out.write_text(header + yaml.safe_dump({"jobs": jobs}, sort_keys=False, width=120), encoding="utf-8")
print(f"wrote {out}: {len(jobs)} jobs")
for lane in ("gpu", "cpu"):
    lj = [j for j in jobs if j["lane"] == lane]
    print(f"  {lane}: {len(lj)} jobs, est {sum(j['est_h'] for j in lj):.1f} h")
