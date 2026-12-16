"""Unit tests for MMCultureQA-MBR selection and official EvalAI format checker packaging."""

from __future__ import annotations

import json
from pathlib import Path

from src.mbr import select_mbr_batch, select_mbr_single
from tools.eval_offline_mbr import load_candidate_pool
from tools.package_submission import package_submission


def _jaccard_pairwise(hyps: list[str], refs: list[str]) -> tuple[list[float], list[float], list[float]]:
    ps, rs, fs = [], [], []
    for h, r in zip(hyps, refs):
        ht = set(h.lower().split())
        rt = set(r.lower().split())
        inter = len(ht & rt)
        p = inter / len(ht) if ht else 0.0
        rec = inter / len(rt) if rt else 0.0
        f = (2 * p * rec / (p + rec)) if (p + rec) > 0 else 0.0
        ps.append(p)
        rs.append(rec)
        fs.append(f)
    return ps, rs, fs


def test_mbr_prefers_consensus_over_outlier() -> None:
    candidates = [
        "The building is the National Museum of Qatar.",
        "This is the National Museum of Qatar in Doha.",
        "National Museum of Qatar.",
        "A completely unrelated red bicycle on a hill.",
    ]
    res = select_mbr_single(candidates, pairwise_fn=_jaccard_pairwise, beta=1.0)
    assert "National Museum of Qatar" in str(res["selected"])
    assert res["unique_count"] == 4


def test_mbr_deduplicates_and_weights_multiplicity() -> None:
    candidates = ["Falafel", "Falafel", "Falafel", "Hummus"]
    res = select_mbr_single(candidates, pairwise_fn=_jaccard_pairwise)
    assert res["selected"] == "Falafel"
    assert res["unique_count"] == 2


def test_mbr_handles_empty_candidates() -> None:
    res = select_mbr_single(["", "   "], pairwise_fn=_jaccard_pairwise)
    assert res["selected"] == ""
    assert res["unique_count"] == 0


def test_load_candidate_pool_merges_multiple_sources(tmp_path: Path) -> None:
    f1 = tmp_path / "c1.jsonl"
    f2 = tmp_path / "c2.jsonl"
    f1.write_text(json.dumps({"id": "q1", "candidates": ["A", "B"]}) + "\n", encoding="utf-8")
    f2.write_text(json.dumps({"id": "q1", "answer": "C"}) + "\n", encoding="utf-8")

    pool = load_candidate_pool([f1, f2], source_weights=[1.0, 2.0])
    assert len(pool) == 1
    assert pool[0]["candidates"] == ["A", "B", "C"]
    assert pool[0]["weights"] == [1.0, 1.0, 2.0]

    batch = select_mbr_batch(pool, pairwise_fn=_jaccard_pairwise)
    assert batch[0]["id"] == "q1"
    assert batch[0]["answer"] in {"A", "B", "C"}


def test_package_submission_passes_official_format_checker(tmp_path: Path) -> None:
    ids_file = tmp_path / "devtest_en.jsonl"
    preds_file = tmp_path / "predictions.jsonl"
    out_dir = tmp_path / "submission"

    ids_rows = [{"id": "mena_001", "question": "Q1"}, {"id": "mena_002", "question": "Q2"}]
    pred_rows = [
        {"id": "mena_001", "answer": "It is a traditional clay pot."},
        {"id": "mena_002", "answer": "The landmark is Petra in Jordan."},
    ]
    ids_file.write_text("\n".join(json.dumps(r) for r in ids_rows) + "\n", encoding="utf-8")
    preds_file.write_text("\n".join(json.dumps(r) for r in pred_rows) + "\n", encoding="utf-8")

    manifest = package_submission(preds_file, out_dir, ids_path=ids_file, lang="en")
    assert manifest["n_rows"] == 2
    assert manifest["n_empty"] == 0
    assert "format OK" in manifest["checker_output"]
    assert (out_dir / "prediction.zip").exists()
    assert len(manifest["zip_sha256"]) == 64


def test_resolve_job_artifact_picks_latest_matching_run(tmp_path: Path) -> None:
    from src.vlm_runner import resolve_job_artifact

    older = tmp_path / "20261216T010000Z_W2-train-qwen7b-rslora" / "best_adapter"
    newer = tmp_path / "20261216T020000Z_W2-train-qwen7b-rslora" / "best_adapter"
    older.mkdir(parents=True)
    newer.mkdir(parents=True)

    resolved = resolve_job_artifact("W2-train-qwen7b-rslora", ["best_adapter", "adapter"], runs_root=tmp_path)
    assert resolved == newer
