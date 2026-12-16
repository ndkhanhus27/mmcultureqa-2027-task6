"""Artifact synchronization to Google Drive, Hugging Face Hub, and Git summaries.

Never logs or persists secret tokens to manifests or stdout.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

LIGHTWEIGHT_FILES = {
    "scores.json",
    "metric_manifest.json",
    "parsing_summary.json",
    "run_manifest.json",
    "prompt.json",
    "per_sample_scores.csv",
    "predictions.jsonl",
    "raw_predictions.jsonl",
    "candidates.jsonl",
    "review.html",
    "probe.json",
    "mbr_summary.json",
    "bundle_status.json",
}


def make_review_zip(run_dir: Path, zip_path: Path | None = None) -> Path:
    zip_path = zip_path or run_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(run_dir.rglob("*")):
            if not file_path.is_file():
                continue
            # Never bundle heavy base weights or huge safetensors in review zip
            if file_path.suffix in {".safetensors", ".bin", ".pt", ".pth"}:
                continue
            zf.write(file_path, arcname=file_path.relative_to(run_dir).as_posix())
    return zip_path


def sync_to_gdrive(run_dir: Path, run_name: str | None = None) -> dict[str, Any]:
    """Copy run artifacts to mounted Google Drive directory or rclone remote."""
    run_name = run_name or run_dir.name
    gdrive_dir = os.environ.get("GDRIVE_SYNC_DIR", "").strip()
    rclone_remote = os.environ.get("RCLONE_REMOTE", "").strip()

    if gdrive_dir:
        dest = Path(gdrive_dir) / "runs" / run_name
        dest.mkdir(parents=True, exist_ok=True)
        copied = 0
        for item in sorted(run_dir.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(run_dir)
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            copied += 1
        return {"backend": "gdrive_mount", "destination": str(dest), "files_copied": copied, "ok": True}

    if rclone_remote:
        remote_target = f"{rclone_remote.rstrip('/')}/runs/{run_name}"
        proc = subprocess.run(
            ["rclone", "copy", str(run_dir), remote_target],
            capture_output=True,
            text=True,
        )
        return {
            "backend": "rclone",
            "destination": remote_target,
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stderr": (proc.stderr or "")[-400:],
        }

    return {"backend": "none", "ok": False, "reason": "Neither GDRIVE_SYNC_DIR nor RCLONE_REMOTE is set."}


def sync_to_hf(run_dir: Path, run_name: str | None = None) -> dict[str, Any]:
    """Upload run directory to Hugging Face dataset/artifact repo if configured."""
    repo_id = os.environ.get("HF_RESULTS_REPO", "").strip()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not repo_id or not token:
        return {"backend": "hf", "ok": False, "reason": "HF_RESULTS_REPO or HF_TOKEN not configured."}

    run_name = run_name or run_dir.name
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(run_dir),
        path_in_repo=f"runs/{run_name}",
        commit_message=f"Sync MMCultureQA run {run_name}",
    )
    return {"backend": "hf", "repo_id": repo_id, "path_in_repo": f"runs/{run_name}", "ok": True}


def sync_all(run_dir: Path, run_name: str | None = None) -> dict[str, Any]:
    """Sync artifacts to all configured remote backends without failing the run."""
    report: dict[str, Any] = {}
    try:
        report["gdrive"] = sync_to_gdrive(run_dir, run_name=run_name)
    except Exception as exc:  # noqa: BLE001
        report["gdrive"] = {"backend": "gdrive", "ok": False, "error": str(exc)}

    try:
        report["hf"] = sync_to_hf(run_dir, run_name=run_name)
    except Exception as exc:  # noqa: BLE001
        report["hf"] = {"backend": "hf", "ok": False, "error": str(exc)}

    return report
