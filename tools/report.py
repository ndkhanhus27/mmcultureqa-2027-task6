"""Leaderboard and per-run error forensics CLI for MMCultureQA."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ROOT / "runs"


def collect_runs(runs_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not runs_root.exists():
        return records
    for score_file in sorted(runs_root.rglob("scores.json")):
        run_dir = score_file.parent
        data = json.loads(score_file.read_text(encoding="utf-8"))
        metrics = data.get("metrics") or data
        manifest_path = run_dir / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        records.append(
            {
                "run_id": run_dir.name,
                "run_dir": str(run_dir),
                "job_id": manifest.get("job_id", run_dir.name),
                "phase": data.get("phase", manifest.get("split", "?")),
                "n_items": int(data.get("n_items", manifest.get("n_items", 0))),
                "f1": float(metrics.get("BERTScore-F1", 0.0)),
                "p": float(metrics.get("BERTScore-P", 0.0)),
                "r": float(metrics.get("BERTScore-R", 0.0)),
                "bleu": float(metrics.get("BLEU", 0.0)),
                "rouge_l": float(metrics.get("ROUGE-L", 0.0)),
                "coverage": float(metrics.get("Coverage", 0.0)),
            }
        )
    records.sort(key=lambda x: (x["n_items"] >= 1000, x["f1"]), reverse=True)
    return records


def print_leaderboard(runs_root: Path) -> list[dict[str, Any]]:
    records = collect_runs(runs_root)
    if not records:
        print(f"No scored runs found under {runs_root}.")
        print("Verified external anchor: E1 (qwen25vl3b_lora_dev_e561c2f7bdfe) -> dev(1000) F1=0.843533 BLEU=27.6193 ROUGE-L=0.465898 Cov=1.0")
        return records

    print(f"{'RUN_ID':<34} {'SPLIT':<7} {'N':>5} {'F1':>9} {'P':>9} {'R':>9} {'BLEU':>8} {'ROUGE-L':>9} {'COV':>6}")
    print("-" * 106)
    for rec in records:
        print(
            f"{rec['run_id'][:34]:<34} {rec['phase']:<7} {rec['n_items']:>5} "
            f"{rec['f1']:>9.6f} {rec['p']:>9.6f} {rec['r']:>9.6f} "
            f"{rec['bleu']:>8.4f} {rec['rouge_l']:>9.6f} {rec['coverage']:>6.4f}"
        )
    return records


def load_per_sample(run_dir: Path) -> list[dict[str, Any]]:
    csv_path = run_dir / "per_sample_scores.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def report_run(run_dir: Path, worst_k: int = 30) -> dict[str, Any]:
    scores_path = run_dir / "scores.json"
    if not scores_path.exists():
        raise FileNotFoundError(f"Missing {scores_path}")
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    metrics = scores.get("metrics") or scores
    parse_path = run_dir / "parsing_summary.json"
    parse_summary = json.loads(parse_path.read_text(encoding="utf-8")) if parse_path.exists() else None
    rows = load_per_sample(run_dir)

    f1_vals = [float(r["BERTScore-F1"]) for r in rows]
    strata = {
        "<0.75": sum(v < 0.75 for v in f1_vals),
        "[0.75,0.80)": sum(0.75 <= v < 0.80 for v in f1_vals),
        "[0.80,0.85)": sum(0.80 <= v < 0.85 for v in f1_vals),
        "[0.85,0.90)": sum(0.85 <= v < 0.90 for v in f1_vals),
        ">=0.90": sum(v >= 0.90 for v in f1_vals),
    }

    print(f"=== Run Report: {run_dir.name} ===")
    print(
        f"Items: {scores.get('n_items', len(rows))} | "
        f"F1={metrics.get('BERTScore-F1', 0):.6f} "
        f"(P={metrics.get('BERTScore-P', 0):.6f} / R={metrics.get('BERTScore-R', 0):.6f}) | "
        f"BLEU={metrics.get('BLEU', 0):.4f} | ROUGE-L={metrics.get('ROUGE-L', 0):.6f} | "
        f"Cov={metrics.get('Coverage', 0):.4f}"
    )
    if "mean_pred_words" in scores and "mean_gold_words" in scores:
        ratio = scores["mean_pred_words"] / max(1e-6, scores["mean_gold_words"])
        print(
            f"Length: pred={scores['mean_pred_words']:.2f} words vs gold={scores['mean_gold_words']:.2f} words "
            f"(ratio={ratio:.2f}x)"
        )
    print(f"F1 Strata: {strata}")
    if parse_summary:
        print(f"Parsing: {parse_summary}")

    if scores.get("f1_per_country"):
        print("\nPer-Country F1:")
        for c, val in sorted(scores["f1_per_country"].items(), key=lambda kv: kv[1]):
            print(f"  {c:<20} {val:.6f}")

    worst = sorted(rows, key=lambda r: float(r["BERTScore-F1"]))[:worst_k]
    print(f"\nWorst-{len(worst)} Examples:")
    for rank, r in enumerate(worst, 1):
        print(
            f"  #{rank:02d} id={r['id']} F1={float(r['BERTScore-F1']):.4f} "
            f"(P={float(r['BERTScore-P']):.3f}/R={float(r['BERTScore-R']):.3f}) "
            f"Q={r.get('question', '')[:80]}"
        )
        print(f"      GOLD: {r.get('reference', '')[:120]}")
        print(f"      PRED: {r.get('prediction', '')[:120]}")

    return {
        "run_dir": str(run_dir),
        "metrics": metrics,
        "strata": strata,
        "parsing_summary": parse_summary,
        "worst": worst,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MMCultureQA leaderboard & error forensics")
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--leaderboard", action="store_true")
    parser.add_argument("--run", type=Path, default=None, help="Run directory to inspect")
    parser.add_argument("--worst-k", type=int, default=30)
    args = parser.parse_args()

    if args.run:
        report_run(args.run, worst_k=args.worst_k)
        return
    print_leaderboard(args.runs)


if __name__ == "__main__":
    main()
