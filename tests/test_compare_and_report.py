"""Unit tests for Gate 2 Paired Bootstrap CI comparison, report CLI, and review HTML."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.review_html import build_review_html
from tools.compare import compare_runs
from tools.report import collect_runs, report_run


def _write_mock_run(run_dir: Path, f1_values: list[float], empty_idx: int | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, f1 in enumerate(f1_values):
        pred = "" if idx == empty_idx else f"Answer {idx}"
        rows.append(
            {
                "id": f"item_{idx:03d}",
                "BERTScore-F1": f"{f1:.6f}",
                "BERTScore-P": f"{min(1.0, f1 + 0.01):.6f}",
                "BERTScore-R": f"{max(0.0, f1 - 0.01):.6f}",
                "ROUGE-L": f"{f1 * 0.5:.6f}",
                "pred_words": 0 if not pred else 4,
                "gold_words": 5,
                "country": "Qatar" if idx % 2 == 0 else "Egypt",
                "category": "Food",
                "question": f"What is item {idx}?",
                "reference": f"Gold answer {idx}",
                "prediction": pred,
                "image": f"images/item_{idx:03d}.jpg",
            }
        )
    mean_f1 = sum(f1_values) / len(f1_values)
    scores = {
        "phase": "dev",
        "language": "en",
        "n_items": len(rows),
        "n_empty": 1 if empty_idx is not None else 0,
        "metrics": {
            "BERTScore-F1": round(mean_f1, 6),
            "BERTScore-P": round(min(1.0, mean_f1 + 0.01), 6),
            "BERTScore-R": round(max(0.0, mean_f1 - 0.01), 6),
            "BLEU": 25.0,
            "ROUGE-L": round(mean_f1 * 0.5, 6),
            "Coverage": 1.0 if empty_idx is None else (len(rows) - 1) / len(rows),
        },
        "f1_per_country": {"Qatar": round(mean_f1, 6), "Egypt": round(mean_f1, 6)},
        "mean_pred_words": 4.0,
        "mean_gold_words": 5.0,
    }
    (run_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    with (run_dir / "per_sample_scores.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_compare_runs_pass_and_fail_gate2(tmp_path: Path) -> None:
    anchor = tmp_path / "anchor"
    better = tmp_path / "better"
    worse = tmp_path / "worse"
    incomplete = tmp_path / "incomplete"

    base_scores = [0.80 + (i % 5) * 0.01 for i in range(40)]
    better_scores = [x + 0.03 for x in base_scores]
    worse_scores = [x - 0.03 for x in base_scores]

    _write_mock_run(anchor, base_scores)
    _write_mock_run(better, better_scores)
    _write_mock_run(worse, worse_scores)
    _write_mock_run(incomplete, better_scores, empty_idx=0)

    res_pass = compare_runs(anchor, better, n_boot=500, seed=42)
    assert res_pass["gate2_pass"] is True
    assert res_pass["BERTScore-F1"]["ci_low"] > 0.0
    assert res_pass["n_gain"] == 40
    assert res_pass["harm_rate"] == 0.0

    res_fail = compare_runs(anchor, worse, n_boot=500, seed=42)
    assert res_fail["gate2_pass"] is False
    assert res_fail["BERTScore-F1"]["delta"] < 0.0
    assert res_fail["harm_rate"] == 1.0

    # Even with higher F1, Coverage < 1.0 fails Gate 2
    res_cov = compare_runs(anchor, incomplete, n_boot=500, seed=42)
    assert res_cov["gate2_pass"] is False


def test_compare_rejects_id_mismatch(tmp_path: Path) -> None:
    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    _write_mock_run(r1, [0.8, 0.85])
    _write_mock_run(r2, [0.8, 0.85, 0.9])
    with pytest.raises(ValueError, match="ID mismatch"):
        compare_runs(r1, r2)


def test_leaderboard_report_and_review_html(tmp_path: Path) -> None:
    r1 = tmp_path / "run_a"
    r2 = tmp_path / "run_b"
    _write_mock_run(r1, [0.72, 0.84, 0.91])
    _write_mock_run(r2, [0.78, 0.88, 0.93])

    lb = collect_runs(tmp_path)
    assert len(lb) == 2
    assert lb[0]["run_id"] == "run_b"

    rep = report_run(r1, worst_k=2)
    assert len(rep["worst"]) == 2
    assert rep["worst"][0]["id"] == "item_000"

    scores = json.loads((r1 / "scores.json").read_text(encoding="utf-8"))
    html_path = r1 / "review.html"
    html_text = build_review_html("run_a", scores, rep["worst"], out_path=html_path)
    assert html_path.exists()
    assert "MMCultureQA Error Forensics" in html_text
    assert "item_000" in html_text
