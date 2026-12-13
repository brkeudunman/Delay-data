# 09 — encoding swap (coordinates ↔ airport index)

**Question.** SHAP top-k beats LLM top-k by 0.03–0.09 AUC on MLP / ResNet. SHAP picks the
airport coordinates (O/D LATITUDE, LONGITUDE); the LLM picks the label-encoded airport
indices. Is the gap about *which information* the set holds, or about *how it is encoded*?

**Why the test is clean.** In 2020 every airport index maps to exactly one coordinate pair
(316 origin and 316 destination airports, checked on `Flight_tab_2020.csv`). So
ORIGIN_INDEX ≡ (O_LATITUDE, O_LONGITUDE) and DEST_INDEX ≡ (D_LATITUDE, D_LONGITUDE): swapping
one for the other changes the encoding only, never the information.

| variant (extraction) | features | information equal to | comparison |
|---|---|---|---|
| `llm10_plus_coords` (default) | LLM top-10 + 4 coordinates (14) | 06 LLM top-10 | 09 − 06 |
| `shap5_index` | ORIGIN_INDEX, CRS_ELAPSED_TIME, O_TEMP, D_LONGITUDE (4) | 02b SHAP top-5 | 09 − 02b |

Reading: if 09 − 06 is large and positive on MLP / ResNet, and 09 − 02b large and negative,
the SHAP vs LLM gap there is an encoding effect (continuous coordinates suit MLP-type models),
not better feature *selection*. Rankings are in the two CSVs; `features.mode: llm_only` simply
takes the top `top_n` rows of a ranked Feature CSV.

## Run

```bash
A=exp/Tab_exp/ablations/followups/09_encoding_swap
uv run python $A/run.py --seed 42                                   # llm10_plus_coords
uv run python $A/run.py --seed 42 --set features.importance_file=shap5_index.csv --set features.top_n=4
```

Queued with every seed and both `phase2_frac` values: `queue/make_jobs.py 09` →
`queue/jobs_09.yaml` (workdir `queue/run_09`).
