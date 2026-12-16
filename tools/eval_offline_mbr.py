"""Offline MMCultureQA-MBR over one or more `candidates.jsonl` or `predictions.jsonl` files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mbr import build_mmbert_pairwise_fn, select_mbr_batch
from src.review_html import build_review_html
from src.scoring import read_rows_any, score_predictions


def load_candidate_pool(paths: list[Path], source_weights: list[float] | None = None) -> list[dict[str, Any]]:
    weights = source_weights or [1.0] * len(paths)
    if len(weights) != len(paths):
        raise ValueError("Number of --weights must match number of --candidates files.")

    pool: dict[str, dict[str, list[Any]]] = {}
    for path, src_w in zip(paths, weights):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rid = str(row["id"]).strip()
            slot = pool.setdefault(rid, {"candidates": [], "weights": []})
            if "candidates" in row and isinstance(row["candidates"], list):
                for c in row["candidates"]:
                    slot["candidates"].append(str(c))
                    slot["weights"].append(float(src_w))
            elif "answer" in row:
                slot["candidates"].append(str(row["answer"]))
                slot["weights"].append(float(src_w))

    return [
        {"id": rid, "candidates": data["candidates"], "weights": data["weights"]}
        for rid, data in sorted(pool.items())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline mmBERT Layer-17 MBR decoding")
    parser.add_argument("--candidates", nargs="+", required=True, type=Path, help="candidates.jsonl or predictions.jsonl files")
    parser.add_argument("--weights", nargs="*", type=float, default=None, help="Optional per-file weights")
    parser.add_argument("--gold", type=Path, default=None, help="Optional gold dev parquet/jsonl to score output")
    parser.add_argument("--out", required=True, type=Path, help="Output run directory")
    parser.add_argument("--beta", type=float, default=1.0, help="F-beta parameter (1.0 = exact BERTScore-F1)")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    items = load_candidate_pool(args.candidates, args.weights)
    pairwise_fn = build_mmbert_pairwise_fn(batch_size=args.batch_size)
    selected = select_mbr_batch(items, pairwise_fn=pairwise_fn, beta=args.beta)

    pred_rows = [{"id": r["id"], "answer": r["answer"]} for r in selected]
    (args.out / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n", encoding="utf-8"
    )
    (args.out / "mbr_details.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n", encoding="utf-8"
    )

    summary: dict[str, Any] = {
        "n_items": len(selected),
        "sources": [str(p) for p in args.candidates],
        "weights": args.weights or [1.0] * len(args.candidates),
        "beta": args.beta,
    }
    if args.gold is not None:
        gold_rows = read_rows_any(args.gold)
        scored = score_predictions(gold_rows, pred_rows, out_dir=args.out, lang="en", phase="dev")
        build_review_html(
            run_id=args.out.name,
            scores_payload=scored["scores"],
            per_sample=scored["per_sample"],
            out_path=args.out / "review.html",
        )
        summary["metrics"] = scored["scores"]["metrics"]

    (args.out / "mbr_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
