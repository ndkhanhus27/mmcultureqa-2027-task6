"""Official MMCultureQA scoring wrapper (mmBERT-base Layer 17 + per-sample outputs)."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_SCORER_DIR = ROOT / "external" / "official_scorer"


def _ensure_official_scorer_on_path() -> None:
    p = str(OFFICIAL_SCORER_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def read_rows_any(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def pin_mmbert_weights(revision: str | None = None) -> str | None:
    _ensure_official_scorer_on_path()
    import backbone

    if os.environ.get("MMCQA_MODEL_DIR"):
        return os.environ["MMCQA_MODEL_DIR"]
    rev = revision or getattr(backbone, "HUB_REVISION", None)
    if not rev:
        return None
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(backbone.HUB_MODEL, revision=rev)
    os.environ["MMCQA_MODEL_DIR"] = local_dir
    return local_dir


def score_predictions(
    gold_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    out_dir: Path | None = None,
    lang: str = "en",
    phase: str = "dev",
    pin_weights: bool = True,
) -> dict[str, Any]:
    """Compute official aggregate metrics AND per-sample BERTScore-F1/P/R & ROUGE-L.

    Uses the exact pinned `external/official_scorer/backbone.py` functions so
    aggregate numbers match the EvalAI leaderboard verbatim.
    """
    _ensure_official_scorer_on_path()
    import backbone

    if pin_weights:
        pin_mmbert_weights()

    gold_map: dict[str, dict[str, Any]] = {}
    for r in gold_rows:
        rid = str(r["id"]).strip()
        ans = r.get("answer")
        if isinstance(ans, dict):
            ref = backbone._clean(ans.get(lang, ""))
        else:
            ref = backbone._clean(ans)
        gold_map[rid] = {
            "id": rid,
            "question": str(r.get("question", "")),
            "answer": ref,
            "country": str(r.get("country", "?")),
            "category": str(r.get("category", "?")),
            "subcategory": str(r.get("subcategory", "?")),
            "image": str(r.get("image", "")),
        }

    pred_map: dict[str, str] = {}
    for r in pred_rows:
        rid = str(r["id"]).strip()
        pred_map[rid] = backbone._clean(r.get("answer", ""))

    ids = sorted(gold_map.keys())
    missing = [i for i in ids if i not in pred_map]
    if missing:
        raise ValueError(f"Missing {len(missing)} prediction IDs (e.g. {missing[:3]})")

    cands = [pred_map[i] for i in ids]
    refs = [gold_map[i]["answer"] for i in ids]

    P = [0.0] * len(ids)
    R = [0.0] * len(ids)
    F = [0.0] * len(ids)
    nz = [k for k, c in enumerate(cands) if c]
    if nz:
        p_t, r_t, f_t = backbone.get_scorer().score(
            [cands[k] for k in nz],
            [refs[k] for k in nz],
            verbose=False,
            batch_size=backbone.BATCH_SIZE,
        )
        for j, k in enumerate(nz):
            P[k], R[k], F[k] = float(p_t[j]), float(r_t[j]), float(f_t[j])

    rouge = backbone.get_rouge()
    RL = [
        float(rouge.score(refs[k], cands[k])["rougeL"].fmeasure) if cands[k] else 0.0
        for k in range(len(ids))
    ]
    bleu = backbone.corpus_bleu(cands, refs)

    aggregate = {
        "BERTScore-F1": round(backbone.mean(F), 6),
        "BERTScore-P": round(backbone.mean(P), 6),
        "BERTScore-R": round(backbone.mean(R), 6),
        "BLEU": round(bleu, 4),
        "ROUGE-L": round(backbone.mean(RL), 6),
        "Coverage": round(len(nz) / len(ids), 4) if ids else 0.0,
    }

    per_country: dict[str, list[float]] = {}
    per_category: dict[str, list[float]] = {}
    per_sample: list[dict[str, Any]] = []
    for k, rid in enumerate(ids):
        g = gold_map[rid]
        per_country.setdefault(g["country"], []).append(F[k])
        per_category.setdefault(g["category"], []).append(F[k])
        per_sample.append(
            {
                "id": rid,
                "BERTScore-F1": round(F[k], 6),
                "BERTScore-P": round(P[k], 6),
                "BERTScore-R": round(R[k], 6),
                "ROUGE-L": round(RL[k], 6),
                "pred_words": len(cands[k].split()),
                "gold_words": len(refs[k].split()),
                "country": g["country"],
                "category": g["category"],
                "question": g["question"],
                "reference": refs[k],
                "prediction": cands[k],
                "image": g["image"],
            }
        )

    scores_payload = {
        "phase": phase,
        "language": lang,
        "n_items": len(ids),
        "n_empty": len(ids) - len(nz),
        "metrics": aggregate,
        "f1_per_country": {c: round(backbone.mean(v), 6) for c, v in sorted(per_country.items())},
        "f1_per_category": {c: round(backbone.mean(v), 6) for c, v in sorted(per_category.items())},
        "mean_pred_words": round(backbone.mean([r["pred_words"] for r in per_sample]), 3),
        "mean_gold_words": round(backbone.mean([r["gold_words"] for r in per_sample]), 3),
    }

    metric_manifest = {
        "official_scorer_commit": "a0a45bf4f1f007b918e8238aeb41a7aac25c3d2b",
        "bertscore_model": backbone.HUB_MODEL,
        "bertscore_revision": backbone.HUB_REVISION,
        "num_layers": backbone.NUM_LAYERS,
        "idf": False,
        "rescale_with_baseline": False,
        "max_length": 512,
        "bleu_tokenizer": backbone._BLEU_TOK or "flores200",
        "model_dir": os.environ.get("MMCQA_MODEL_DIR", ""),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scores.json").write_text(
            json.dumps(scores_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_dir / "metric_manifest.json").write_text(
            json.dumps(metric_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        fieldnames = [
            "id",
            "BERTScore-F1",
            "BERTScore-P",
            "BERTScore-R",
            "ROUGE-L",
            "pred_words",
            "gold_words",
            "country",
            "category",
            "question",
            "reference",
            "prediction",
            "image",
        ]
        with (out_dir / "per_sample_scores.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_sample)

    return {
        "scores": scores_payload,
        "metric_manifest": metric_manifest,
        "per_sample": per_sample,
    }
