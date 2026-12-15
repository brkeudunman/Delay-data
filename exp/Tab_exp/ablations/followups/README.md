# Follow-up analyses (not ablations)

The arms in `ablations/` (01b–08) each test a **feature set**. The folders here test
**why** some of those arm results came out as they did. They use the same shared runner
(`../common/`, same `base_config.yaml`, same test set) but are not feature-set ablations,
so `aggregate.py` shows their results as **extra columns next to the arm they relate to**
(follow-up AUC + seed-matched Δ in that arm's `RESULTS.md` and in the last section of
`aggregate/ABLATIONS.md`). They are comparisons, not corrected arm results.

| folder | explains | question | answer | target |
|---|---|---|---|---|
| `09_encoding_swap` | 06 LLM top-10 vs 02 / 02b SHAP | Is the SHAP vs LLM gap about information or encoding? | encoding: continuous coordinates vs categorical airport index | T4 |
| `../shap/10_catboost_check` | CatBoost on 02 vs 06 (vs 09) at `phase2_frac` 1.0 | Why does CatBoost prefer the LLM set? | the 2000-tree cap, not the features; also found T6 | T3 |

10 moved to `shap/` (2026-12-15, folders grouped by method) because its main output is a
SHAP ranking; `aggregate.py` still shows it as a follow-up column next to 02.

The folder numbers are kept from when these ran as arms 09 and 10 (commit history, job
IDs in `queue/jobs_09.yaml`, and the reports refer to them as "09" and "10").

Run as before, with the new path, e.g.

```bash
uv run python exp/Tab_exp/ablations/followups/09_encoding_swap/run.py --seed 42
uv run python exp/Tab_exp/ablations/shap/10_catboost_check/rank.py
```
