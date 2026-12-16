"""Marimo reactive notebook for molab.marimo.io (NVIDIA RTX Pro 6000 96GB).

1-Click Autonomous Workflow:
1. Open or mirror this file in molab.marimo.io and attach RTX Pro 6000 (96GB).
2. Configure Secrets in the Molab sidebar: GITHUB_REPO_URL, GDRIVE_SYNC_DIR (or HF_TOKEN + HF_RESULTS_REPO).
3. Click "Start Molab Worker": dependencies auto-install, the repo auto-syncs,
   and `watch_queue` continuously pulls new jobs from GitHub and syncs outputs to Drive/HF.
"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    import marimo as mo

    mo.md(
        """
        # MMCultureQA 2027 · Molab Autonomous Worker (Task 2 · `qa_mena_en`)

        Pull-based GPU worker for **SemEval-2027 Task 6 (MMCultureQA)** on
        **molab.marimo.io (NVIDIA RTX Pro 6000 96GB)**.
        """
    )
    return Path, json, mo, os, subprocess, sys


@app.cell
def _(mo, os):
    repo_url_input = mo.ui.text(
        value=os.environ.get(
            "GITHUB_REPO_URL",
            "https://github.com/ndkhanhus27/mmcultureqa-2027-task6.git",
        ),
        label="GitHub Repo URL (cloned automatically into /tmp/mmcqa_repo if needed)",
        full_width=True,
    )
    branch_input = mo.ui.text(
        value=os.environ.get("GITHUB_BRANCH", "main"),
        label="Git Branch",
    )
    gdrive_input = mo.ui.text(
        value=os.environ.get("GDRIVE_SYNC_DIR", ""),
        label="Google Drive Sync Directory (GDRIVE_SYNC_DIR)",
        full_width=True,
    )
    hf_repo_input = mo.ui.text(
        value=os.environ.get("HF_RESULTS_REPO", ""),
        label="HF Results Dataset Repo (optional, e.g. user/mmcqa-runs)",
        full_width=True,
    )
    auto_install_cb = mo.ui.checkbox(
        value=True,
        label="Auto-install requirements-cloud.txt if missing",
    )
    job_mode = mo.ui.dropdown(
        options=["watch_queue", "run_queue", "run_once", "probe_only", "dry_run"],
        value="watch_queue",
        label="Execution Mode",
    )
    worker_id_input = mo.ui.dropdown(
        options=["w1", "w2", "w3", "w4", "w5", "w6", "all"],
        value=os.environ.get("MMCQA_WORKER_ID", "w1"),
        label="Worker Slot (use w1..w6 if running multiple Molab tabs in parallel)",
    )
    run_button = mo.ui.run_button(label="Start Molab Worker")

    mo.vstack(
        [
            mo.md("## 1. Configuration (1-Click Setup)"),
            repo_url_input,
            branch_input,
            gdrive_input,
            hf_repo_input,
            auto_install_cb,
            job_mode,
            worker_id_input,
            run_button,
        ]
    )
    return (
        auto_install_cb,
        branch_input,
        gdrive_input,
        hf_repo_input,
        job_mode,
        repo_url_input,
        run_button,
        worker_id_input,
    )


@app.cell
def _(Path, branch_input, gdrive_input, hf_repo_input, json, mo, os, repo_url_input, subprocess, sys):
    if gdrive_input.value.strip():
        os.environ["GDRIVE_SYNC_DIR"] = gdrive_input.value.strip()
    if hf_repo_input.value.strip():
        os.environ["HF_RESULTS_REPO"] = hf_repo_input.value.strip()

    cwd = Path.cwd()
    if (cwd / "molab" / "queue.json").exists():
        repo_root = cwd
    elif (cwd.parent / "molab" / "queue.json").exists():
        repo_root = cwd.parent
    else:
        repo_root = Path("/tmp/mmcqa_repo")
        url = repo_url_input.value.strip()
        if url:
            if not (repo_root / ".git").exists():
                subprocess.run(
                    ["git", "clone", "-b", branch_input.value.strip() or "main", url, str(repo_root)],
                    check=True,
                )
            else:
                subprocess.run(["git", "pull", "--ff-only"], cwd=str(repo_root), check=False)

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    queue_file = repo_root / "molab" / "queue.json"
    queue_preview = (
        json.loads(queue_file.read_text(encoding="utf-8")).get("jobs", [])
        if queue_file.exists()
        else []
    )
    mo.md(
        f"**Workspace root**: `{repo_root}` · **Queued jobs**: `{len(queue_preview)}` · "
        f"**Drive sync**: `{bool(os.environ.get('GDRIVE_SYNC_DIR') or os.environ.get('RCLONE_REMOTE'))}` · "
        f"**HF sync**: `{bool(os.environ.get('HF_RESULTS_REPO') and os.environ.get('HF_TOKEN'))}`"
    )
    return queue_file, repo_root


@app.cell
def _(auto_install_cb, job_mode, mo, repo_root, run_button, subprocess, sys, worker_id_input):
    mo.stop(not run_button.value, mo.md("*Click **Start Molab Worker** above when ready.*"))

    install_log = ""
    if auto_install_cb.value:
        req_file = repo_root / "requirements-cloud.txt"
        marker = repo_root / ".deps_installed"
        if req_file.exists() and not marker.exists():
            inst = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)],
                capture_output=True,
                text=True,
            )
            install_log = f"[pip install exit={inst.returncode}]\n{(inst.stderr or '')[-800:]}\n"
            if inst.returncode == 0:
                marker.write_text("ok", encoding="utf-8")

    mode = job_mode.value
    w_id = worker_id_input.value
    if mode == "probe_only":
        cmd = [sys.executable, str(repo_root / "tools" / "run_job.py"), "--job", "W0-probe-env"]
    elif mode == "dry_run":
        cmd = [sys.executable, str(repo_root / "tools" / "queue_worker.py"), "--dry-run", "--worker-id", w_id]
    elif mode == "run_once":
        cmd = [sys.executable, str(repo_root / "tools" / "queue_worker.py"), "--once", "--worker-id", w_id]
    elif mode == "watch_queue":
        cmd = [sys.executable, str(repo_root / "tools" / "queue_worker.py"), "--watch", "--worker-id", w_id]
    else:
        cmd = [sys.executable, str(repo_root / "tools" / "queue_worker.py"), "--worker-id", w_id]

    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True)
    out_text = install_log + (proc.stdout or "") + "\n" + (proc.stderr or "")
    status_badge = "SUCCESS" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"

    probe_path = sorted((repo_root / "runs").glob("*W0-probe-env/probe.json"))
    probe_block = ""
    if probe_path:
        probe_block = f"\n\n### Latest Probe\n```json\n{probe_path[-1].read_text(encoding='utf-8')}\n```"

    mo.md(f"## 2. Execution Output (`{status_badge}`)\n\n```text\n{out_text[-8000:]}\n```{probe_block}")
    return


if __name__ == "__main__":
    app.run()
