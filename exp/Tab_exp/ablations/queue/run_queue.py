"""
run_queue.py — unattended, resumable two-lane job queue for the ablation runs
=============================================================================
Lanes: `gpu` (deep models) and `cpu` (GBDTs + scripts), one job at a time each, in the
priority order of jobs.yaml (see make_jobs.py). A lane takes its first job whose
dependencies are resolved: `after` = done or failed, `requires` = done (a failed hard
dependency blocks the job).

Safety
  * A runner job counts as done only if every expected row is in <arm>/results.csv
    (model, seed, target, phase2_frac, extraction) — not because it exited 0. Rows already
    there are verified before launch and the job is skipped, so restarting is always safe.
  * If rows are missing because another live process holds their claim, the job is
    deferred 15 min without using an attempt.
  * Timeout (per job) or failure: kill the process tree, log, retry once, then mark failed
    and continue. One failure never stops the queue.
  * On start (and every 30 min): delete `.running__*` markers whose PID is dead and
    `*.lock` files older than 15 min (a lock is only held for a single file write).
  * Waits while less than MIN_FREE_GB of RAM is available. Single instance (queue.lock).
  * Every CHECKPOINT_H hours the cpu lane runs checkpoint.py (AP backfill, aggregate,
    paired tests, WEEKEND_REPORT.md), so a report exists even if the queue never finishes.

Files: logs/<job>.log (all attempts), state.json (resumable state), queue_status.md.

    uv run python exp/Tab_exp/ablations/queue/run_queue.py
"""
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import psutil
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
ABL = HERE.parent
JOBS = HERE / "jobs.yaml"
WORK = HERE  # state / logs / status / lock live here (--workdir for tests)
LOGS = WORK / "logs"
STATE = WORK / "state.json"
STATUS = WORK / "queue_status.md"
LOCK = WORK / "queue.lock"
MAX_ATTEMPTS = 2
DEFER_MIN = 15
MIN_FREE_GB = 4.0
CHECKPOINT_H = 12.0
POLL_S = 10
LANES = ("gpu", "cpu")


def now():
    return dt.datetime.now()


def ts(t=None):
    return (t or now()).strftime("%Y-%m-%d %H:%M:%S")


def log_main(msg):
    line = f"[{ts()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "_queue.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ── state ────────────────────────────────────────────────────────────────────
def load_jobs():
    return yaml.safe_load(JOBS.read_text(encoding="utf-8"))["jobs"]


def load_state(jobs):
    st = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    for j in jobs:
        s = st.setdefault(j["id"], {"status": "pending", "attempts": 0})
        if s["status"] == "running":  # the queue died while it ran: run it again
            s["status"] = "pending"
            s["note"] = "reset after queue restart"
            # an attempt cut short by the queue stopping (reboot, window closed) is not the
            # job's failure: don't let it use up the retry
            s["attempts"] = max(0, s.get("attempts", 0) - 1)
    st.setdefault("_meta", {})
    return st


def save_state(st):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, STATE)


# ── housekeeping ─────────────────────────────────────────────────────────────
def cleanup_stale():
    removed = []
    for m in list(ABL.glob("*/.running__*")) + list(ABL.glob("followups/*/.running__*")):
        try:
            pid = int(m.read_text().split()[0])
        except (OSError, ValueError, IndexError):
            pid = -1
        if pid <= 0 or not psutil.pid_exists(pid):
            m.unlink(missing_ok=True)
            removed.append(m.relative_to(ABL).as_posix())
    for lk in list(ABL.glob("*/*.lock")) + list(ABL.glob("followups/*/*.lock")) + list(ABL.glob("*.lock")):
        if lk.parent in (HERE, WORK):  # the queue's own single-instance lock
            continue
        if time.time() - lk.stat().st_mtime > 15 * 60:
            lk.unlink(missing_ok=True)
            removed.append(lk.relative_to(ABL).as_posix())
    if removed:
        log_main(f"removed stale markers/locks: {removed}")


def single_instance():
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text().split()[0])
        except (OSError, ValueError, IndexError):
            pid = -1
        if pid > 0 and psutil.pid_exists(pid) and pid != os.getpid():
            try:
                cmd = " ".join(psutil.Process(pid).cmdline())
            except psutil.Error:
                cmd = ""
            if "run_queue.py" in cmd:
                sys.exit(f"queue already running (pid {pid}); not starting a second one")
    LOCK.write_text(f"{os.getpid()} {ts()}")


def kill_tree(pid):
    try:
        p = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    procs = p.children(recursive=True) + [p]
    for q in procs:
        try:
            q.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=30)


# ── job checks ───────────────────────────────────────────────────────────────
def missing_rows(job):
    e = job["expect"]
    f = ABL / e["arm"] / "results.csv"
    if not f.exists():
        return list(e["models"])
    try:
        d = pd.read_csv(f)
    except Exception:  # mid-write: treat as unknown -> missing
        return list(e["models"])
    d = d[(d.seed == e["seed"]) & (d.target == e["target"]) &
          ((d.phase2_frac - e["phase2_frac"]).abs() < 1e-9) & (d.extraction.astype(str) == e["extraction"])]
    return [m for m in e["models"] if m not in set(d.model)]


def outputs_exist(job):
    return bool(job.get("skip_if_exists")) and all((REPO / p).exists() for p in job["skip_if_exists"])


def deps_state(job, st):
    """'ok' (all resolved), 'wait', or 'blocked' (a hard dependency failed/blocked)."""
    for d in job.get("requires", []):
        s = st[d]["status"]
        if s in ("failed", "blocked"):
            return "blocked"
        if s != "done":
            return "wait"
    for d in job.get("after", []):
        if st[d]["status"] not in ("done", "failed", "blocked"):
            return "wait"
    return "ok"


def tail(path, n=25):
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    keep = [l for l in lines if l.strip() and not l.startswith(("Epoch", "Predicting", "\r"))]
    return "\n".join(keep[-n:])


# ── running ──────────────────────────────────────────────────────────────────
class Lane:
    def __init__(self, name):
        self.name, self.proc, self.job, self.start, self.logf = name, None, None, None, None

    def busy(self):
        return self.proc is not None


def launch(lane, job, st, uv):
    LOGS.mkdir(exist_ok=True)
    log = LOGS / f"{job['id']}.log"
    s = st[job["id"]]
    s["attempts"] += 1
    s.update(status="running", start=ts(), end=None, log=log.relative_to(WORK).as_posix())
    cmd = [uv, "run", "python", *job["args"]]
    lane.logf = open(log, "a", encoding="utf-8", errors="replace")
    lane.logf.write(f"\n{'=' * 80}\n[{ts()}] attempt {s['attempts']}: {' '.join(cmd)}\n{'=' * 80}\n")
    lane.logf.flush()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    lane.proc = subprocess.Popen(cmd, cwd=REPO, stdout=lane.logf, stderr=subprocess.STDOUT,
                                 env=env, creationflags=flags)
    lane.job, lane.start = job, now()
    s["pid"] = lane.proc.pid
    log_main(f"[{lane.name}] START {job['id']} (attempt {s['attempts']}, pid {lane.proc.pid})")


def finish(lane, st, rc, timed_out=False):
    job, s = lane.job, st[lane.job["id"]]
    lane.logf.write(f"\n[{ts()}] exit code {rc}{' (TIMEOUT, killed)' if timed_out else ''}\n")
    lane.logf.close()
    s["end"] = ts()
    s["minutes"] = round((now() - lane.start).total_seconds() / 60, 1)
    log_path = WORK / s["log"]
    if job["kind"] == "runner":
        miss = missing_rows(job)
        if not miss:
            s["status"], s["note"] = "done", f"rows present (exit {rc})"
        else:
            text = log_path.read_text(encoding="utf-8", errors="replace")
            claimed = [m for m in miss if f"Skipping {m}: running in process" in text.split("attempt " + str(s["attempts"]))[-1]]
            if not timed_out and claimed and len(claimed) == len(miss):
                s["attempts"] -= 1  # not this job's fault: another live process runs them
                s["status"] = "pending"
                s["deferred_until"] = ts(now() + dt.timedelta(minutes=DEFER_MIN))
                s["note"] = f"deferred: {claimed} claimed by another live process"
            else:
                fail(s, f"missing rows for {miss}" + (" after TIMEOUT" if timed_out else f", exit {rc}"),
                     log_path)
    else:
        ok = rc == 0 and not timed_out and (not job.get("skip_if_exists") or outputs_exist(job))
        if ok:
            s["status"], s["note"] = "done", "exit 0"
        else:
            fail(s, "TIMEOUT" if timed_out else f"exit {rc}", log_path)
    log_main(f"[{lane.name}] END {job['id']}: {s['status']} ({s.get('note', '')}, {s['minutes']} min)")
    lane.proc = lane.job = lane.start = lane.logf = None


def fail(s, why, log_path):
    s["error"] = why
    s["error_tail"] = tail(log_path)
    if s["attempts"] < MAX_ATTEMPTS:
        s["status"], s["note"] = "pending", f"retry after: {why}"
    else:
        s["status"], s["note"] = "failed", why


def next_job(lane, jobs, st):
    t = now()
    for j in jobs:
        s = st[j["id"]]
        if j["lane"] != lane.name or s["status"] != "pending":
            continue
        if s.get("deferred_until") and dt.datetime.strptime(s["deferred_until"], "%Y-%m-%d %H:%M:%S") > t:
            continue
        ds = deps_state(j, st)
        if ds == "blocked":
            s["status"], s["note"], s["end"] = "blocked", "a required job failed", ts()
            log_main(f"[{lane.name}] BLOCKED {j['id']}")
            continue
        if ds == "wait":
            continue
        # already complete? (restart safety; rows written by an earlier run / other process)
        if (j["kind"] == "runner" and not missing_rows(j)) or (j["kind"] == "script" and outputs_exist(j)):
            s.update(status="done", note="already complete, skipped", end=ts())
            log_main(f"[{lane.name}] SKIP {j['id']} (already complete)")
            continue
        if j["id"].startswith("9_final") and any(
                st[x["id"]]["status"] in ("pending", "running") for x in jobs if x is not j):
            continue
        return j
    return None


# ── status file ──────────────────────────────────────────────────────────────
def write_status(jobs, st, lanes, started):
    by_block = {}
    for j in jobs:
        by_block.setdefault(j["block"], []).append(j)
    L = [f"# Queue status\n",
         f"Updated {ts()} · queue pid {os.getpid()} · running since {ts(started)} "
         f"({(now() - started).total_seconds() / 3600:.1f} h) · last checkpoint: "
         f"{st['_meta'].get('last_checkpoint', 'none yet')}\n",
         "## Lanes\n", "| lane | job | started | elapsed | timeout |", "|---|---|---|---|---|"]
    for ln in lanes.values():
        if ln.busy():
            el = (now() - ln.start).total_seconds() / 3600
            L.append(f"| {ln.name} | `{ln.job['id']}` | {ts(ln.start)} | {el:.2f} h | {ln.job['timeout_h']} h |")
        else:
            L.append(f"| {ln.name} | idle | | | |")
    L += ["", "## Blocks\n", "| block | done | running | pending | failed | blocked | est. h left (gpu / cpu) |",
          "|---|---|---|---|---|---|---|"]
    for b, js in by_block.items():
        c = {k: sum(st[j["id"]]["status"] == k for j in js) for k in ("done", "running", "pending", "failed", "blocked")}
        left = {ln: sum(j["est_h"] for j in js if j["lane"] == ln and st[j["id"]]["status"] in ("pending", "running"))
                for ln in LANES}
        L.append(f"| {b} | {c['done']} | {c['running']} | {c['pending']} | {c['failed']} | {c['blocked']} | "
                 f"{left['gpu']:.1f} / {left['cpu']:.1f} |")
    failed = [j for j in jobs if st[j["id"]]["status"] in ("failed", "blocked")]
    L += ["", f"## Failed / blocked ({len(failed)})\n"]
    for j in failed:
        s = st[j["id"]]
        L += [f"### `{j['id']}` — {s['status']}: {s.get('note', '')}",
              f"attempts {s['attempts']}, last start {s.get('start')}, end {s.get('end')}, log `{s.get('log', '')}`\n",
              "```", s.get("error_tail", "") or "(no output)", "```", ""]
    done = sorted([j for j in jobs if st[j["id"]]["status"] == "done" and st[j["id"]].get("end")],
                  key=lambda j: st[j["id"]]["end"], reverse=True)
    L += [f"## Done ({len(done)}, newest first)\n", "| job | start | end | min | note |", "|---|---|---|---|---|"]
    for j in done[:40]:
        s = st[j["id"]]
        L.append(f"| `{j['id']}` | {s.get('start', '')} | {s['end']} | {s.get('minutes', '')} | {s.get('note', '')} |")
    L += ["", "## Remaining (next 15 per lane)\n"]
    for ln in LANES:
        rem = [j for j in jobs if j["lane"] == ln and st[j["id"]]["status"] == "pending"]
        L.append(f"**{ln}** — {len(rem)} pending, est. {sum(j['est_h'] for j in rem):.1f} h")
        L += [f"- `{j['id']}`" + (f" (deferred until {st[j['id']]['deferred_until']})"
                                   if st[j['id']].get("deferred_until") else "") for j in rem[:15]]
        L.append("")
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text("\n".join(L) + "\n", encoding="utf-8")
    os.replace(tmp, STATUS)


# ── main loop ────────────────────────────────────────────────────────────────
def main():
    global JOBS, WORK, LOGS, STATE, STATUS, LOCK
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(JOBS))
    ap.add_argument("--workdir", default=str(WORK), help="state/logs/status dir (tests)")
    ap.add_argument("--checkpoint-h", type=float, default=CHECKPOINT_H)
    a = ap.parse_args()
    JOBS, WORK = Path(a.jobs).resolve(), Path(a.workdir).resolve()
    LOGS, STATE, STATUS, LOCK = WORK / "logs", WORK / "state.json", WORK / "queue_status.md", WORK / "queue.lock"
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    single_instance()
    uv = shutil.which("uv") or "uv"
    jobs = load_jobs()
    ids = {j["id"] for j in jobs}
    for j in jobs:
        bad = [d for d in j.get("after", []) + j.get("requires", []) if d not in ids]
        if bad:
            sys.exit(f"{j['id']}: unknown dependencies {bad}")
    st = load_state(jobs)
    started = now()
    log_main(f"queue start: {len(jobs)} jobs, pid {os.getpid()}, uv={uv}")
    cleanup_stale()
    lanes = {n: Lane(n) for n in LANES}
    last_clean = time.time()
    if "last_checkpoint" not in st["_meta"]:
        st["_meta"]["last_checkpoint_t"] = time.time()  # first checkpoint after CHECKPOINT_H
    checkpoint_job = {"id": "_checkpoint", "lane": "cpu", "kind": "script", "timeout_h": 4,
                      "args": ["exp/Tab_exp/ablations/queue/checkpoint.py"], "est_h": 0.7}
    try:
        while True:
            for ln in lanes.values():
                if ln.busy():
                    rc = ln.proc.poll()
                    timed_out = rc is None and (now() - ln.start).total_seconds() > ln.job["timeout_h"] * 3600
                    if timed_out:
                        log_main(f"[{ln.name}] TIMEOUT {ln.job['id']} after {ln.job['timeout_h']} h: killing")
                        kill_tree(ln.proc.pid)
                        rc = ln.proc.wait()
                    if rc is not None:
                        if ln.job["id"] == "_checkpoint":
                            ln.logf.write(f"\n[{ts()}] exit code {rc}\n")
                            ln.logf.close()
                            st["_meta"]["last_checkpoint"] = ts()
                            log_main(f"[cpu] checkpoint finished (exit {rc})")
                            ln.proc = ln.job = ln.start = ln.logf = None
                        else:
                            finish(ln, st, rc, timed_out)
                        save_state(st)
                if not ln.busy():
                    if psutil.virtual_memory().available < MIN_FREE_GB * 2 ** 30:
                        continue
                    if (ln.name == "cpu" and time.time() - st["_meta"].get("last_checkpoint_t", 0) > a.checkpoint_h * 3600):
                        st["_meta"]["last_checkpoint_t"] = time.time()
                        st.setdefault("_checkpoint", {"status": "pending", "attempts": 0})
                        st["_checkpoint"]["attempts"] = 0
                        launch(ln, checkpoint_job, st, uv)
                        save_state(st)
                        continue
                    j = next_job(ln, jobs, st)
                    if j:
                        launch(ln, j, st, uv)
                    save_state(st)
            if time.time() - last_clean > 30 * 60:
                cleanup_stale()
                last_clean = time.time()
            write_status(jobs, st, lanes, started)  # every POLL_S: cheap, keeps elapsed times fresh
            open_jobs = [j for j in jobs if st[j["id"]]["status"] in ("pending", "running")]
            if not open_jobs and not any(ln.busy() for ln in lanes.values()):
                log_main("all jobs resolved; queue finished")
                write_status(jobs, st, lanes, started)
                break
            time.sleep(POLL_S)
    finally:
        for ln in lanes.values():
            if ln.busy():
                log_main(f"[{ln.name}] queue exiting: killing {ln.job['id']} (it will rerun on restart)")
                kill_tree(ln.proc.pid)
        save_state(st)
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
