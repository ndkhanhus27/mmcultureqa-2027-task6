"""Unit tests for Molab queue dependencies, worker safety guards, Drive sync, and Marimo syntax."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

from src.sync_io import make_review_zip, sync_to_gdrive
from tools.queue_worker import load_queue, run_worker_loop

ROOT = Path(__file__).resolve().parents[1]


def test_default_queue_is_valid_and_smoke_gated() -> None:
    q = load_queue(ROOT / "molab" / "queue.json")
    jobs_by_id = {j["id"]: j for j in q["jobs"]}
    assert "W0-probe-env" in jobs_by_id
    assert "W0-smoke-e3" in jobs_by_id
    assert "W1-full-e3-native" in jobs_by_id
    assert "W0-smoke-e3" in (jobs_by_id["W1-full-e3-native"].get("after") or [])
    assert "W0-smoke-e1" in (jobs_by_id["W1-full-e1-anchor"].get("after") or [])


def test_molab_worker_notebook_compiles_cleanly() -> None:
    py_compile.compile(str(ROOT / "molab" / "molab_worker.py"), doraise=True)


def test_worker_respects_after_dependencies_and_low_f1_halt(tmp_path: Path) -> None:
    queue_file = tmp_path / "queue.json"
    runs_dir = tmp_path / "runs"
    queue_payload = {
        "max_session_hours": 1.0,
        "halt_if_f1_below": 0.50,
        "halt_after_failures": 2,
        "auto_git_pull": False,
        "auto_sync": False,
        "jobs": [
            {"id": "smoke_a", "wave": "W0", "enabled": True, "set": {"MODE": "eval_greedy"}},
            {"id": "full_a", "wave": "W1", "enabled": True, "after": ["smoke_a"], "set": {"MODE": "eval_greedy"}},
            {"id": "full_b", "wave": "W1", "enabled": True, "after": ["full_a"], "set": {"MODE": "eval_greedy"}},
        ],
    }
    queue_file.write_text(json.dumps(queue_payload), encoding="utf-8")

    order: list[str] = []

    def fake_exec(job: dict, rroot: Path, sync_flag: bool) -> dict:
        order.append(job["id"])
        # Trigger low-F1 safety halt on full_a so full_b must NOT run
        f1 = 0.85 if job["id"] == "smoke_a" else 0.20
        return {"job_id": job["id"], "run_dir": str(rroot / job["id"]), "mode": "eval_greedy", "metrics": {"BERTScore-F1": f1}}

    run_worker_loop(queue_path=queue_file, runs_root=runs_dir, executor=fake_exec)
    assert order == ["smoke_a", "full_a"]
    state = json.loads((runs_dir / "worker_state.json").read_text(encoding="utf-8"))
    assert state["halt"] is not None
    assert state["jobs"]["full_b"]["status"] == "pending"


def test_worker_respects_halt_file_brake(tmp_path: Path) -> None:
    queue_file = tmp_path / "queue.json"
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)
    (runs_dir / "worker.halt").write_text("stop", encoding="utf-8")
    queue_file.write_text(
        json.dumps({"auto_git_pull": False, "jobs": [{"id": "j1", "enabled": True, "set": {"MODE": "probe"}}]}),
        encoding="utf-8",
    )

    called = []
    run_worker_loop(queue_path=queue_file, runs_root=runs_dir, executor=lambda j, r, s: called.append(j["id"]) or {})
    assert called == []


def test_worker_respects_remote_queue_halt_flag(tmp_path: Path) -> None:
    queue_file = tmp_path / "queue.json"
    runs_dir = tmp_path / "runs"
    queue_file.write_text(
        json.dumps({"auto_git_pull": False, "halt": True, "jobs": [{"id": "j1", "enabled": True, "set": {"MODE": "probe"}}]}),
        encoding="utf-8",
    )
    called = []
    run_worker_loop(queue_path=queue_file, runs_root=runs_dir, executor=lambda j, r, s: called.append(j["id"]) or {})
    assert called == []
    state = json.loads((runs_dir / "worker_state.json").read_text(encoding="utf-8"))
    assert "Remote halt" in state["halt"]


def test_worker_dry_run_terminates_in_dependency_order(tmp_path: Path) -> None:
    q = load_queue(ROOT / "molab" / "queue.json")
    enabled_jobs = [j for j in q["jobs"] if j.get("enabled", True)]
    q_copy = dict(q)
    q_copy["halt"] = False
    tmp_q = tmp_path / "queue_no_halt.json"
    tmp_q.write_text(json.dumps(q_copy), encoding="utf-8")
    res = run_worker_loop(
        queue_path=tmp_q,
        runs_root=tmp_path / "runs",
        dry_run=True,
    )
    executed = res["executed"]
    assert set(executed) == {j["id"] for j in enabled_jobs}
    pos = {jid: idx for idx, jid in enumerate(executed)}
    for job in enabled_jobs:
        for dep in job.get("after") or []:
            assert pos[dep] < pos[job["id"]], f"Dependency {dep} did not run before {job['id']}"


def test_worker_watch_mode_polls_and_exits_at_max_idle_polls(tmp_path: Path) -> None:
    queue_file = tmp_path / "queue.json"
    runs_dir = tmp_path / "runs"
    queue_file.write_text(
        json.dumps({"auto_git_pull": False, "poll_interval_seconds": 0, "jobs": []}),
        encoding="utf-8",
    )
    res = run_worker_loop(
        queue_path=queue_file,
        runs_root=runs_dir,
        watch=True,
        max_idle_polls=2,
        executor=lambda j, r, s: {},
    )
    assert res["executed"] == []


def test_worker_routes_jobs_by_worker_id(tmp_path: Path) -> None:
    q = {
        "halt": False,
        "jobs": [
            {"id": "job-w1-a", "worker": "w1", "enabled": True, "after": [], "set": {"MODE": "probe"}},
            {"id": "job-w1-b", "worker": "w1", "enabled": True, "after": ["job-w1-a"], "set": {"MODE": "probe"}},
            {"id": "job-w2-a", "worker": "w2", "enabled": True, "after": [], "set": {"MODE": "probe"}},
            {"id": "job-disabled", "worker": "w2", "enabled": False, "after": [], "set": {"MODE": "probe"}},
        ],
    }
    q_path = tmp_path / "queue.json"
    q_path.write_text(json.dumps(q), encoding="utf-8")

    res_w1 = run_worker_loop(
        queue_path=q_path,
        runs_root=tmp_path / "runs_w1",
        dry_run=True,
        worker_id="w1",
    )
    res_w2 = run_worker_loop(
        queue_path=q_path,
        runs_root=tmp_path / "runs_w2",
        dry_run=True,
        worker_id="w2",
    )
    res_w3 = run_worker_loop(
        queue_path=q_path,
        runs_root=tmp_path / "runs_w3",
        dry_run=True,
        worker_id="w3",
    )
    assert res_w1["executed"] == ["job-w1-a", "job-w1-b"]
    assert res_w2["executed"] == ["job-w2-a"]
    assert res_w3["executed"] == []


def test_trainer_state_checkpoint_roundtrip_and_subprocess_probe(tmp_path: Path) -> None:
    from src.vlm_runner import _load_trainer_state, _save_trainer_state

    ckpt = tmp_path / "checkpoint_latest"
    payload = {
        "epoch": 0,
        "next_mb_start": 256,
        "step": 32,
        "best_step": 16,
        "best_dev_loss": 0.8812,
        "eval_history": [{"step": 16, "dev_loss": 0.8812}],
        "seed": 42,
        "order": [3, 1, 2, 0],
    }
    _save_trainer_state(ckpt, payload)
    loaded = _load_trainer_state(ckpt)
    assert loaded == payload

    # Verify real subprocess hot-reload executor runs W0-probe-env cleanly
    q_path = tmp_path / "queue.json"
    q_path.write_text(
        json.dumps(
            {
                "auto_git_pull": False,
                "auto_sync": False,
                "jobs": [{"id": "W0-probe-env", "wave": "W0", "enabled": True, "set": {"MODE": "probe"}}],
            }
        ),
        encoding="utf-8",
    )
    res = run_worker_loop(queue_path=q_path, runs_root=tmp_path / "runs", once=True, no_sync=True)
    assert res["executed"] == ["W0-probe-env"]


def test_gdrive_mount_sync_and_review_zip(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "runs" / "20261216_test_run"
    run_dir.mkdir(parents=True)
    (run_dir / "scores.json").write_text('{"metrics":{"BERTScore-F1":0.85}}', encoding="utf-8")
    (run_dir / "big.safetensors").write_bytes(b"weights")

    zip_path = make_review_zip(run_dir)
    assert zip_path.exists()

    drive_root = tmp_path / "fake_gdrive"
    monkeypatch.setenv("GDRIVE_SYNC_DIR", str(drive_root))
    res = sync_to_gdrive(run_dir)
    assert res["ok"] is True
    assert (drive_root / "runs" / "20261216_test_run" / "scores.json").exists()


def test_find_resumable_run_dir_and_partial_checkpoint_hooks(tmp_path: Path) -> None:
    import inspect
    from src import vlm_runner
    from tools.run_job import find_resumable_run_dir

    runs = tmp_path / "runs"
    # Completed run must be ignored
    done_run = runs / "20261220T010000Z_W9-eval"
    done_run.mkdir(parents=True)
    (done_run / "raw_predictions.jsonl").write_text('{"id":"1","answer":"a"}\n', encoding="utf-8")
    (done_run / "run_manifest.json").write_text('{"run_id":"done"}\n', encoding="utf-8")
    assert find_resumable_run_dir(runs, "W9-eval") is None

    # Older incomplete run + newer incomplete run -> picks newest incomplete
    inc_old = runs / "20261220T020000Z_W9-eval"
    inc_old.mkdir(parents=True)
    (inc_old / "raw_predictions.jsonl").write_text('{"id":"1","answer":"a"}\n', encoding="utf-8")

    inc_new = runs / "20261220T030000Z_W9-eval"
    inc_new.mkdir(parents=True)
    (inc_new / "neg_preds.jsonl").write_text('{"id":"1","answer":"b"}\n', encoding="utf-8")

    assert find_resumable_run_dir(runs, "W9-eval") == inc_new

    # Verify incremental sync & checkpoint hooks exist in eval, lora, and simpo runners
    eval_src = inspect.getsource(vlm_runner.run_eval_or_submit)
    assert "SYNC_EVERY_ITEMS" in eval_src and "os.fsync" in eval_src
    lora_src = inspect.getsource(vlm_runner.run_train_lora)
    assert "SAVE_CHECKPOINT_EVERY_SECONDS" in lora_src
    simpo_src = inspect.getsource(vlm_runner.run_train_simpo)
    assert "neg_preds.jsonl" in simpo_src and "checkpoint_latest" in simpo_src
