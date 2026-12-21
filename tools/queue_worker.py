"""Pull-based queue worker for Molab RTX Pro 6000 (96GB) autonomous research loop.

Usage:
    python tools/queue_worker.py --status      # print table of all jobs and states
    python tools/queue_worker.py --dry-run     # print execution plan without running jobs
    python tools/queue_worker.py --once        # execute at most one ready job and exit
    python tools/queue_worker.py               # run continuously until queue complete, walltime cap, or HALT

Control files:
    - Queue definition: `molab/queue.json` (hot-reloaded every loop iteration)
    - Atomic worker state: `runs/worker_state.json`
    - Event log: `runs/worker_events.log`
    - Results ledger: `runs/results.csv`
    - Emergency brake: create `runs/worker.halt` to stop launching new jobs cleanly
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_QUEUE = ROOT / "molab" / "queue.json"
DEFAULT_RUNS = ROOT / "runs"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_queue(queue_path: Path) -> dict[str, Any]:
    return json.loads(queue_path.read_text(encoding="utf-8"))


def load_state(state_path: Path, queue: dict[str, Any]) -> dict[str, Any]:
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else {"started": utc_now(), "jobs": {}, "halt": None}
    )
    jobs_state = state.setdefault("jobs", {})
    for job in queue.get("jobs", []):
        jobs_state.setdefault(job["id"], {"status": "pending", "attempts": 0})
    return state


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for delay in (0.05, 0.1, 0.2, 0.4):
        try:
            tmp.replace(state_path)
            return
        except PermissionError:
            time.sleep(delay)
    tmp.replace(state_path)


def log_event(events_path: Path, kind: str, msg: str) -> None:
    events_path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now()} {kind} {msg}"
    print(line, flush=True)
    with events_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def append_result_row(results_csv: Path, job: dict[str, Any], summary: dict[str, Any]) -> None:
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics = summary.get("metrics") or {}
    row = {
        "timestamp_utc": utc_now(),
        "job_id": job["id"],
        "wave": job.get("wave", ""),
        "mode": summary.get("mode", ""),
        "BERTScore-F1": metrics.get("BERTScore-F1", ""),
        "BERTScore-P": metrics.get("BERTScore-P", ""),
        "BERTScore-R": metrics.get("BERTScore-R", ""),
        "BLEU": metrics.get("BLEU", ""),
        "ROUGE-L": metrics.get("ROUGE-L", ""),
        "Coverage": metrics.get("Coverage", ""),
        "run_dir": summary.get("run_dir", ""),
        "why": job.get("why", ""),
    }
    exists = results_csv.exists()
    with results_csv.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def deps_satisfied(job: dict[str, Any], state: dict[str, Any]) -> tuple[bool, str | None]:
    for dep in job.get("after") or []:
        dep_status = state.get("jobs", {}).get(dep, {}).get("status", "pending")
        if dep_status == "failed":
            return False, f"dependency_failed:{dep}"
        if dep_status != "done":
            return False, f"waiting_on:{dep}"
    return True, None


def job_matches_worker(job: dict[str, Any], worker_id: str | None) -> bool:
    """Route jobs across multiple Molab tabs (`w1`, `w2`, `w3`).

    - If `worker_id` is None or `'all'`, any job matches.
    - If a job specifies `"worker": "w2"`, only worker `'w2'` picks it up.
    - If a job omits `"worker"`, only default worker `'w1'` picks it up (prevents duplicates).
    """
    if not worker_id or worker_id == "all":
        return True
    assigned = job.get("worker")
    if assigned is None:
        return worker_id == "w1"
    if isinstance(assigned, list):
        return worker_id in assigned
    return str(assigned) == worker_id


def pick_next_ready_job(
    queue: dict[str, Any],
    state: dict[str, Any],
    worker_id: str | None = None,
) -> dict[str, Any] | None:
    for job in queue.get("jobs", []):
        if not job.get("enabled", True):
            continue
        if not job_matches_worker(job, worker_id):
            continue
        entry = state["jobs"].get(job["id"], {})
        if entry.get("status") != "pending":
            continue
        ok, _ = deps_satisfied(job, state)
        if ok:
            return job
    return None


def try_git_pull(repo_root: Path) -> str:
    if not (repo_root / ".git").exists():
        return "no_git_repo"
    proc = subprocess.run(
        ["git", "pull", "--ff-only"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return (proc.stdout or "ok").strip().splitlines()[-1] if proc.stdout else "ok"
    return f"git_pull_error:{(proc.stderr or '').strip()[-200:]}"


def print_status(queue: dict[str, Any], state: dict[str, Any]) -> None:
    print(f"{'ID':<26} {'WAVE':<6} {'EN':<4} {'STATUS':<10} {'DEPS':<24} {'F1':<10}")
    print("-" * 86)
    for job in queue.get("jobs", []):
        jid = job["id"]
        entry = state["jobs"].get(jid, {})
        status = entry.get("status", "pending")
        en = "yes" if job.get("enabled", True) else "no"
        deps = ",".join(job.get("after") or []) or "-"
        f1 = entry.get("BERTScore-F1")
        f1_str = f"{f1:.6f}" if isinstance(f1, (int, float)) else "-"
        print(f"{jid:<26} {job.get('wave', '-'):<6} {en:<4} {status:<10} {deps:<24} {f1_str:<10}")


def run_worker_loop(
    queue_path: Path = DEFAULT_QUEUE,
    runs_root: Path = DEFAULT_RUNS,
    once: bool = False,
    dry_run: bool = False,
    no_sync: bool = False,
    watch: bool = False,
    max_idle_polls: int | None = None,
    worker_id: str | None = None,
    executor: Callable[[dict[str, Any], Path, bool], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    state_suffix = f"_{worker_id}" if worker_id and worker_id not in {"all", "w1"} else ""
    state_path = runs_root / f"worker_state{state_suffix}.json"
    events_path = runs_root / f"worker_events{state_suffix}.log"
    results_csv = runs_root / "results.csv"
    halt_file = runs_root / "worker.halt"

    if executor is None:
        def _default_exec(job: dict[str, Any], rroot: Path, sync_flag: bool) -> dict[str, Any]:
            # Run each job in a fresh subprocess so `git pull` updates to src/*.py take effect automatically.
            cmd = [
                sys.executable,
                str(ROOT / "tools" / "run_job.py"),
                "--job",
                str(job["id"]),
                "--queue",
                str(queue_path),
                "--runs",
                str(rroot),
            ]
            if not sync_flag:
                cmd.append("--no-sync")
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            if proc.stdout:
                print(proc.stdout, end="", flush=True)
            if proc.stderr:
                print(proc.stderr, end="", file=sys.stderr, flush=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"run_job.py exited with code {proc.returncode}: {(proc.stderr or proc.stdout or '')[-400:]}"
                )
            # Parse JSON summary emitted at the end of run_job.py stdout
            raw_out = (proc.stdout or "").strip()
            brace = raw_out.rfind("\n{")
            json_blob = raw_out[brace + 1 :] if brace != -1 else raw_out[raw_out.find("{") :]
            return json.loads(json_blob)

        executor = _default_exec

    t_start = time.time()
    executed_ids: list[str] = []
    sim_state: dict[str, Any] | None = None
    idle_polls = 0

    while True:
        queue = load_queue(queue_path)
        if dry_run:
            if sim_state is None:
                sim_state = load_state(state_path, queue)
            state = sim_state
        else:
            state = load_state(state_path, queue)

        if queue.get("auto_git_pull") and not dry_run:
            pull_msg = try_git_pull(ROOT)
            if pull_msg not in {"no_git_repo", "Already up to date."}:
                log_event(events_path, "GIT_PULL", pull_msg)
            queue = load_queue(queue_path)
            state = load_state(state_path, queue)

        if halt_file.exists():
            state["halt"] = f"Halt file detected: {halt_file}"
            save_state(state_path, state)
            log_event(events_path, "HALT", state["halt"])
            break

        if queue.get("halt"):
            state["halt"] = "Remote halt requested via molab/queue.json (`halt: true`)."
            save_state(state_path, state)
            log_event(events_path, "HALT", state["halt"])
            break
        elif str(state.get("halt") or "").startswith("Remote halt requested via molab/queue.json"):
            state["halt"] = None
            save_state(state_path, state)
            log_event(events_path, "RESUME", "Cleared previous remote halt state (`halt: false`).")

        if state.get("halt"):
            log_event(events_path, "HALT", str(state["halt"]))
            break

        elapsed_h = (time.time() - t_start) / 3600.0
        max_h = float(queue.get("max_session_hours", 11.2))
        if elapsed_h >= max_h:
            log_event(events_path, "SESSION_CAP", f"Reached {elapsed_h:.2f}h >= {max_h:.2f}h cap; stopping cleanly.")
            break

        next_job = pick_next_ready_job(queue, state, worker_id=worker_id)
        if next_job is None:
            blocked = []
            for job in queue.get("jobs", []):
                if job.get("enabled", True) and state["jobs"][job["id"]]["status"] == "pending":
                    ok, reason = deps_satisfied(job, state)
                    if not ok:
                        blocked.append(f"{job['id']}({reason})")
            if not dry_run:
                log_event(
                    events_path,
                    "IDLE",
                    f"No ready jobs. blocked={blocked or 'none'} executed={len(executed_ids)}",
                )
            else:
                print(f"[DRY-RUN] Plan complete ({len(executed_ids)} jobs). blocked={blocked or 'none'}")

            if watch and not dry_run and not once:
                idle_polls += 1
                if max_idle_polls is not None and idle_polls >= max_idle_polls:
                    break
                poll_s = int(queue.get("poll_interval_seconds", 60))
                print(
                    f"[watch] Heartbeat ({elapsed_h:.2f}h/{max_h:.2f}h): waiting {poll_s}s for new queue updates...",
                    flush=True,
                )
                time.sleep(poll_s)
                continue
            break
        idle_polls = 0

        jid = next_job["id"]
        if dry_run:
            print(f"[DRY-RUN] Would execute: {jid} (wave={next_job.get('wave')}, mode={next_job.get('set', {}).get('MODE')})")
            state["jobs"][jid]["status"] = "done"
            executed_ids.append(jid)
            if once:
                break
            continue

        entry = state["jobs"][jid]
        entry["status"] = "running"
        entry["attempts"] = int(entry.get("attempts", 0)) + 1
        entry["started_at"] = utc_now()
        save_state(state_path, state)
        log_event(events_path, "START", f"{jid} attempt={entry['attempts']}")

        try:
            do_sync = bool(queue.get("auto_sync", True)) and not no_sync
            summary = executor(next_job, runs_root, do_sync)
            metrics = summary.get("metrics") or {}
            f1 = metrics.get("BERTScore-F1")
            entry.update(
                status="done",
                finished_at=utc_now(),
                run_dir=summary.get("run_dir"),
                BERTScore_F1=f1,
                **({"BERTScore-F1": f1} if f1 is not None else {}),
            )
            append_result_row(results_csv, next_job, summary)
            log_event(events_path, "DONE", f"{jid} F1={f1} run_dir={summary.get('run_dir')}")
            executed_ids.append(jid)

            min_f1 = float(queue.get("halt_if_f1_below", 0.45))
            if isinstance(f1, (int, float)) and f1 < min_f1 and not next_job.get("allow_low", False):
                state["halt"] = f"{jid} scored BERTScore-F1={f1:.6f} < {min_f1}; possible pipeline bug."
                log_event(events_path, "HALT", state["halt"])
        except Exception as exc:  # noqa: BLE001
            entry["error"] = str(exc)[-600:]
            entry["finished_at"] = utc_now()
            if entry["attempts"] < 2:
                entry["status"] = "pending"
                log_event(events_path, "RETRY", f"{jid}: {entry['error']}")
            else:
                entry["status"] = "failed"
                log_event(events_path, "FAIL", f"{jid}: {entry['error']}")
                n_fail = sum(1 for e in state["jobs"].values() if e.get("status") == "failed")
                if n_fail >= int(queue.get("halt_after_failures", 3)):
                    state["halt"] = f"Reached {n_fail} failed jobs; halting worker."
                    log_event(events_path, "HALT", state["halt"])

        save_state(state_path, state)
        if once:
            break

    return {"executed": executed_ids, "state_path": str(state_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull-based MMCultureQA Molab queue worker")
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--status", action="store_true", help="Print queue status table and exit")
    parser.add_argument("--dry-run", action="store_true", help="Simulate execution order without running jobs")
    parser.add_argument("--once", action="store_true", help="Run at most one ready job and exit")
    parser.add_argument("--watch", action="store_true", help="Keep polling git & queue.json for new jobs up to max_session_hours")
    parser.add_argument("--worker-id", default=None, help="Worker slot ID (e.g. w1, w2, w3) for multi-Molab runs")
    parser.add_argument("--no-sync", action="store_true", help="Skip Google Drive / HF sync")
    parser.add_argument("--reset-job", default=None, help="Reset a specific job back to pending state")
    args = parser.parse_args()

    queue = load_queue(args.queue)
    state_path = args.runs / "worker_state.json"
    state = load_state(state_path, queue)

    if args.reset_job:
        if args.reset_job not in state["jobs"]:
            sys.exit(f"Unknown job ID: {args.reset_job}")
        state["jobs"][args.reset_job] = {"status": "pending", "attempts": 0}
        state["halt"] = None
        save_state(state_path, state)
        print(f"Reset {args.reset_job} to pending.")
        return

    if args.status:
        print_status(queue, state)
        return

    run_worker_loop(
        queue_path=args.queue,
        runs_root=args.runs,
        once=args.once,
        dry_run=args.dry_run,
        no_sync=args.no_sync,
        watch=args.watch,
        worker_id=args.worker_id,
    )


if __name__ == "__main__":
    main()
