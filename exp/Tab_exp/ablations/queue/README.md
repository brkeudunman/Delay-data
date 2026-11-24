# Run queue

Unattended, resumable two-lane queue for the ablation runs.

| file | role |
|---|---|
| `make_jobs.py` | writes `jobs.yaml` (priority order, dependencies, estimates, timeouts) |
| `jobs.yaml` | generated job list — edit `make_jobs.py`, not this file |
| `run_queue.py` | the queue: `gpu` lane (deep models) + `cpu` lane (GBDTs, scripts), one job each |
| `checkpoint.py` | AP backfill → `aggregate.py` → paired tests → weekend report (every 12 h + at the end) |
| `weekend_report.py` | `../aggregate/WEEKEND_REPORT.md` (status, results, draft text) |
| `queue_status.md` | live status (running / done / failed / remaining), rewritten every 10 s |
| `logs/<job>.log`, `state.json` | per-job logs (all attempts) and resumable state — gitignored |

```bash
uv run python exp/Tab_exp/ablations/queue/make_jobs.py     # regenerate jobs.yaml
uv run python exp/Tab_exp/ablations/queue/run_queue.py     # start (or resume) the queue
```

**Restarting is always safe.** A runner job counts as done only when all its rows are in
`<arm>/results.csv`; complete jobs are skipped before launch, a job interrupted by a crash
or reboot is reset to pending, and stale `.running__*` markers (dead PID) and old `*.lock`
files are removed on start. Only one queue instance runs at a time (`queue.lock`).

**Failures never stop the queue.** Timeout or error → the process tree is killed, the job
retried once, then marked failed (error tail in `queue_status.md`). Jobs that `require` a
failed job are marked blocked; jobs that only come `after` it still run. If another live
process holds a job's claim, the job is deferred 15 min without using an attempt.

To stop: close the queue's window or Ctrl-C (running jobs are killed and rerun on restart).
