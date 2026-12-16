"""Pull completed Molab run artifacts from Google Drive or Hugging Face Hub to local `runs/`."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sync_io import LIGHTWEIGHT_FILES

DEFAULT_RUNS = ROOT / "runs"


def load_local_dotenv(env_path: Path = ROOT / ".env") -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


def pull_from_gdrive(
    runs_root: Path = DEFAULT_RUNS,
    gdrive_dir: Path | None = None,
    include_weights: bool = False,
) -> dict[str, Any]:
    src_base = gdrive_dir or (
        Path(os.environ["GDRIVE_SYNC_DIR"]) if os.environ.get("GDRIVE_SYNC_DIR") else None
    )
    if src_base is not None:
        remote_runs = src_base / "runs"
        if not remote_runs.exists():
            return {"backend": "gdrive_mount", "ok": False, "reason": f"Missing {remote_runs}"}
        copied_files = 0
        synced_runs: list[str] = []
        for run_dir in sorted(p for p in remote_runs.iterdir() if p.is_dir()):
            local_run = runs_root / run_dir.name
            local_run.mkdir(parents=True, exist_ok=True)
            run_copied = 0
            for item in sorted(run_dir.rglob("*")):
                if not item.is_file():
                    continue
                if not include_weights and item.name not in LIGHTWEIGHT_FILES and item.suffix in {".safetensors", ".bin", ".pt", ".pth", ".zip"}:
                    continue
                rel = item.relative_to(run_dir)
                dest = local_run / rel
                if dest.exists() and dest.stat().st_size == item.stat().st_size:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest)
                copied_files += 1
                run_copied += 1
            if run_copied > 0:
                synced_runs.append(run_dir.name)
        return {
            "backend": "gdrive_mount",
            "ok": True,
            "files_copied": copied_files,
            "updated_runs": synced_runs,
        }

    rclone_remote = os.environ.get("RCLONE_REMOTE", "").strip()
    if rclone_remote:
        cmd = ["rclone", "copy", f"{rclone_remote.rstrip('/')}/runs", str(runs_root)]
        if not include_weights:
            cmd += ["--exclude", "*.safetensors", "--exclude", "*.bin", "--exclude", "*.pt", "--exclude", "*.zip"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return {
            "backend": "rclone",
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stderr": (proc.stderr or "")[-400:],
        }

    return {"backend": "none", "ok": False, "reason": "Neither GDRIVE_SYNC_DIR nor RCLONE_REMOTE is set."}


def pull_from_hf(
    runs_root: Path = DEFAULT_RUNS,
    repo_id: str | None = None,
    include_weights: bool = False,
) -> dict[str, Any]:
    repo = repo_id or os.environ.get("HF_RESULTS_REPO", "").strip()
    token = os.environ.get("HF_TOKEN", "").strip() or None
    if not repo:
        return {"backend": "hf", "ok": False, "reason": "HF_RESULTS_REPO not set."}

    from huggingface_hub import snapshot_download

    ignore = [] if include_weights else ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.zip"]
    snap_dir = Path(
        snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            token=token,
            allow_patterns=["runs/**"],
            ignore_patterns=ignore,
            max_workers=1,
        )
    )
    return pull_from_gdrive(runs_root=runs_root, gdrive_dir=snap_dir, include_weights=include_weights)


def rebuild_results_csv(runs_root: Path = DEFAULT_RUNS) -> Path:
    rows: list[dict[str, Any]] = []
    for score_file in sorted(runs_root.rglob("scores.json")):
        run_dir = score_file.parent
        data = json.loads(score_file.read_text(encoding="utf-8"))
        metrics = data.get("metrics") or data
        manifest_path = run_dir / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        rows.append(
            {
                "timestamp_utc": manifest.get("timestamp_utc", ""),
                "job_id": manifest.get("job_id", run_dir.name),
                "run_id": run_dir.name,
                "phase": data.get("phase", manifest.get("split", "?")),
                "n_items": data.get("n_items", 0),
                "BERTScore-F1": metrics.get("BERTScore-F1", ""),
                "BERTScore-P": metrics.get("BERTScore-P", ""),
                "BERTScore-R": metrics.get("BERTScore-R", ""),
                "BLEU": metrics.get("BLEU", ""),
                "ROUGE-L": metrics.get("ROUGE-L", ""),
                "Coverage": metrics.get("Coverage", ""),
                "run_dir": str(run_dir),
            }
        )
    rows.sort(key=lambda r: float(r["BERTScore-F1"]) if r["BERTScore-F1"] != "" else -1.0, reverse=True)
    out_csv = runs_root / "results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_utc",
        "job_id",
        "run_id",
        "phase",
        "n_items",
        "BERTScore-F1",
        "BERTScore-P",
        "BERTScore-R",
        "BLEU",
        "ROUGE-L",
        "Coverage",
        "run_dir",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


def main() -> None:
    load_local_dotenv()
    parser = argparse.ArgumentParser(description="Pull Molab results from Google Drive / HF Hub into local runs/")
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--gdrive-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--include-weights", action="store_true")
    args = parser.parse_args()

    report = {
        "gdrive": pull_from_gdrive(args.runs, gdrive_dir=args.gdrive_dir, include_weights=args.include_weights),
        "hf": pull_from_hf(args.runs, repo_id=args.hf_repo, include_weights=args.include_weights),
    }
    csv_path = rebuild_results_csv(args.runs)
    report["results_csv"] = str(csv_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
