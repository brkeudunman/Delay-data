"""
checkpoint.py — refresh all derived outputs from whatever has finished so far.

Steps (each with its own timeout; a failing step never stops the next one):
  1. aggregate/backfill_ap.py      AP for rows that lack it (locked write, see that file)
  2. aggregate.py                  ABLATIONS.md, ablation_table.csv, deltas.csv, RESULTS.md
  3. paired_test.py                paired DeLong tests, abs
  4. paired_test.py --target late  same for late (if late labels exist)
  5. queue/weekend_report.py       aggregate/WEEKEND_REPORT.md

Run by run_queue.py every CHECKPOINT_H hours and as the final job (--final).

    uv run python exp/Tab_exp/ablations/queue/checkpoint.py [--final]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABL = HERE.parent
STEPS = [("ap_backfill", [str(ABL / "aggregate" / "backfill_ap.py")], 7200),
         ("aggregate", [str(ABL / "aggregate.py")], 1800),
         ("paired_abs", [str(ABL / "paired_test.py")], 7200),
         ("paired_late", [str(ABL / "paired_test.py"), "--target", "late"], 7200),
         ("report", [str(HERE / "weekend_report.py")], 1800)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    failures = []
    for name, args, timeout in STEPS:
        if name == "paired_late" and not list((ABL / "_ytest").glob("late__*.npy")):
            print(f"--- {name}: skipped (no late labels yet)", flush=True)
            continue
        t0 = time.time()
        print(f"--- {name}: {' '.join(args)}", flush=True)
        cmd = [sys.executable, *args] + (["--final"] if name == "report" and a.final else [])
        try:
            r = subprocess.run(cmd, cwd=ABL.parents[2], timeout=timeout,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace")
            out, rc = r.stdout, r.returncode
        except subprocess.TimeoutExpired as e:
            out, rc = (e.stdout or "") if isinstance(e.stdout, str) else "", "TIMEOUT"
        lines = out.splitlines()
        print("\n".join(lines[-40:]), flush=True)
        print(f"--- {name}: exit {rc} in {time.time() - t0:.0f}s", flush=True)
        if rc != 0:
            failures.append(f"{name} (exit {rc})")
    print(f"checkpoint done; failed steps: {failures or 'none'}", flush=True)
    # the report must exist even if a step failed; the queue only needs the outputs
    sys.exit(0 if (HERE.parent / "aggregate" / "WEEKEND_REPORT.md").exists() else 1)


if __name__ == "__main__":
    main()
