"""Execute a single experiment job from `molab/queue.json`."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sync_io import make_review_zip, sync_all
from src.vlm_runner import (
    run_eval_mbr,
    run_eval_or_submit,
    run_hardware_probe,
    run_merge_adapters,
    run_train_grpo,
    run_train_lora,
    run_train_simpo,
)

DEFAULT_QUEUE = ROOT / "molab" / "queue.json"
DEFAULT_RUNS = ROOT / "runs"


def _parse_override(raw: str) -> tuple[str, Any]:
    if "=" not in raw:
        raise ValueError(f"Expected KEY=VALUE override, got: {raw!r}")
    key, val = raw.split("=", 1)
    key = key.strip()
    try:
        parsed = json.loads(val)
    except json.JSONDecodeError:
        parsed = val
    return key, parsed


def load_job_spec(queue_path: Path, job_id: str) -> dict[str, Any]:
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    for job in queue.get("jobs", []):
        if job.get("id") == job_id:
            return job
    available = [j.get("id") for j in queue.get("jobs", [])]
    raise KeyError(f"Job {job_id!r} not found in {queue_path}. Available: {available}")


def find_resumable_run_dir(runs_root: Path, job_id: str) -> Path | None:
    """Return the newest incomplete run directory for `job_id` that has partial checkpoint files."""
    if not runs_root.exists():
        return None
    markers = ("raw_predictions.jsonl", "checkpoint_latest", "neg_preds.jsonl", "simpo_pairs.jsonl", "grpo_rollouts.jsonl")
    candidates = sorted(
        (p for p in runs_root.iterdir() if p.is_dir() and p.name.endswith(f"_{job_id}")),
        key=lambda p: p.name,
        reverse=True,
    )
    for cand in candidates:
        if (cand / "run_manifest.json").exists():
            continue
        if any((cand / m).exists() for m in markers):
            return cand
    return None


def execute_job(
    job: dict[str, Any],
    runs_root: Path = DEFAULT_RUNS,
    overrides: dict[str, Any] | None = None,
    run_dir: Path | None = None,
    do_sync: bool = True,
) -> dict[str, Any]:
    cfg = dict(job.get("set") or {})
    if overrides:
        cfg.update(overrides)

    job_id = str(job["id"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    resumed_dir = (
        find_resumable_run_dir(runs_root, job_id)
        if run_dir is None and bool(cfg.get("AUTO_RESUME", True))
        else None
    )
    out_dir = run_dir or resumed_dir or (runs_root / f"{stamp}_{job_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if resumed_dir is not None:
        print(f"[run_job] Resuming incomplete run directory for {job_id} -> {out_dir}", flush=True)

    mode = str(cfg.get("MODE", "eval_greedy"))
    print(f"[run_job] Starting {job_id} (mode={mode}) -> {out_dir}", flush=True)
    if job.get("why"):
        print(f"[run_job] Hypothesis: {job['why']}", flush=True)

    if mode == "probe":
        result = run_hardware_probe(out_dir)
        manifest = {"run_id": out_dir.name, "job_id": job_id, "mode": mode, "probe": result}
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    elif mode == "train_lora":
        manifest = run_train_lora(cfg, out_dir)
        manifest["job_id"] = job_id
        manifest["why"] = job.get("why", "")
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    elif mode == "train_simpo":
        manifest = run_train_simpo(cfg, out_dir)
        manifest["job_id"] = job_id
        manifest["why"] = job.get("why", "")
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    elif mode == "train_grpo":
        manifest = run_train_grpo(cfg, out_dir)
        manifest["job_id"] = job_id
        manifest["why"] = job.get("why", "")
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    elif mode == "merge_adapters":
        manifest = run_merge_adapters(cfg, out_dir)
        manifest["job_id"] = job_id
        manifest["why"] = job.get("why", "")
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    elif mode == "eval_mbr":
        manifest = run_eval_mbr(cfg, out_dir, runs_root=runs_root)
        manifest["job_id"] = job_id
        manifest["why"] = job.get("why", "")
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    elif mode in {"eval_greedy", "sample_candidates", "submit_devtest", "submit_test"}:
        manifest = run_eval_or_submit(cfg, out_dir)
        manifest["job_id"] = job_id
        manifest["why"] = job.get("why", "")
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    else:
        raise ValueError(f"Unsupported MODE={mode!r}")

    zip_path = make_review_zip(out_dir)
    sync_report = sync_all(out_dir, run_name=out_dir.name) if do_sync else {"skipped": True}
    summary = {
        "job_id": job_id,
        "run_dir": str(out_dir),
        "review_zip": str(zip_path),
        "mode": mode,
        "metrics": manifest.get("metrics"),
        "sync": sync_report,
    }
    (out_dir / "sync_report.json").write_text(
        json.dumps(sync_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[run_job] Finished {job_id}: metrics={manifest.get('metrics')}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single MMCultureQA job from molab/queue.json")
    parser.add_argument("--job", required=True, help="Job ID from molab/queue.json")
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE, help="Path to queue.json")
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS, help="Output runs directory")
    parser.add_argument("--resume-dir", type=Path, default=None, help="Existing run dir to resume in-place")
    parser.add_argument("--set", action="append", default=[], help="Override KEY=VALUE (repeatable)")
    parser.add_argument("--no-sync", action="store_true", help="Disable Google Drive / HF sync")
    args = parser.parse_args()

    job = load_job_spec(args.queue, args.job)
    overrides = dict(_parse_override(item) for item in args.set)
    summary = execute_job(
        job=job,
        runs_root=args.runs,
        overrides=overrides,
        run_dir=args.resume_dir,
        do_sync=not args.no_sync,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
