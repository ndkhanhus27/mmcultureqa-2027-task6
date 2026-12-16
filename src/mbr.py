"""MMCultureQA-MBR: Minimum Bayes Risk decoding aligned with mmBERT-base Layer 17."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

PairwiseFn = Callable[[list[str], list[str]], tuple[list[float], list[float], list[float]]]


def f_beta_from_pr(p: float, r: float, beta: float = 1.0) -> float:
    if p <= 0.0 or r <= 0.0:
        return 0.0
    b2 = beta * beta
    return (1.0 + b2) * p * r / (b2 * p + r)


def select_mbr_single(
    candidates: Sequence[str],
    pairwise_fn: PairwiseFn,
    weights: Sequence[float] | None = None,
    beta: float = 1.0,
    min_words: int = 1,
    short_penalty: float = 0.0,
) -> dict[str, object]:
    """Select the MBR-optimal answer among candidates for one question.

    Deduplicates identical strings (summing their weights as multiplicity) so
    scoring is fast and exact.
    """
    cleaned = [c.strip() for c in candidates]
    raw_weights = list(weights) if weights is not None else [1.0] * len(cleaned)
    if len(raw_weights) != len(cleaned):
        raise ValueError("weights length must match candidates length")

    # Group non-empty unique candidates while preserving order
    unique_cands: list[str] = []
    unique_weights: list[float] = []
    idx_map: dict[str, int] = {}
    for text, w in zip(cleaned, raw_weights):
        if not text:
            continue
        if text in idx_map:
            unique_weights[idx_map[text]] += float(w)
        else:
            idx_map[text] = len(unique_cands)
            unique_cands.append(text)
            unique_weights.append(float(w))

    if not unique_cands:
        return {"selected": "", "expected_utility": 0.0, "unique_count": 0, "utilities": []}

    if len(unique_cands) == 1:
        return {
            "selected": unique_cands[0],
            "expected_utility": 1.0,
            "unique_count": 1,
            "utilities": [{"candidate": unique_cands[0], "utility": 1.0, "weight": unique_weights[0]}],
        }

    m = len(unique_cands)
    hyp_list: list[str] = []
    ref_list: list[str] = []
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            hyp_list.append(unique_cands[i])
            ref_list.append(unique_cands[j])

    P, R, F = pairwise_fn(hyp_list, ref_list)

    mat = np.ones((m, m), dtype=np.float64)
    cursor = 0
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            if abs(beta - 1.0) < 1e-6:
                u = float(F[cursor])
            else:
                u = f_beta_from_pr(float(P[cursor]), float(R[cursor]), beta=beta)
            mat[i, j] = u
            cursor += 1

    w_arr = np.asarray(unique_weights, dtype=np.float64)
    w_norm = w_arr / np.sum(w_arr)
    expected = mat @ w_norm

    if short_penalty > 0.0:
        for i, cand in enumerate(unique_cands):
            if len(cand.split()) < min_words:
                expected[i] -= short_penalty

    best_idx = int(np.argmax(expected))
    details = [
        {
            "candidate": unique_cands[i],
            "utility": round(float(expected[i]), 6),
            "weight": round(float(unique_weights[i]), 4),
        }
        for i in range(m)
    ]
    details.sort(key=lambda d: d["utility"], reverse=True)
    return {
        "selected": unique_cands[best_idx],
        "expected_utility": round(float(expected[best_idx]), 6),
        "unique_count": m,
        "utilities": details,
    }


def build_mmbert_pairwise_fn(batch_size: int = 128) -> PairwiseFn:
    """Create a pairwise scorer backed by the exact official mmBERT-base Layer 17 encoder."""
    from src.scoring import _ensure_official_scorer_on_path, pin_mmbert_weights

    _ensure_official_scorer_on_path()
    pin_mmbert_weights()
    import backbone

    scorer = backbone.get_scorer()

    def _score(hyps: list[str], refs: list[str]) -> tuple[list[float], list[float], list[float]]:
        p, r, f = scorer.score(hyps, refs, verbose=False, batch_size=batch_size)
        return [float(x) for x in p], [float(x) for x in r], [float(x) for x in f]

    return _score


def select_mbr_batch(
    items: list[dict[str, object]],
    pairwise_fn: PairwiseFn,
    beta: float = 1.0,
    min_words: int = 1,
    short_penalty: float = 0.0,
) -> list[dict[str, object]]:
    """Run MBR selection over a list of `{"id": ..., "candidates": [...], "weights": [...]}`."""
    outputs: list[dict[str, object]] = []
    for item in items:
        res = select_mbr_single(
            candidates=item["candidates"],  # type: ignore[arg-type]
            pairwise_fn=pairwise_fn,
            weights=item.get("weights"),  # type: ignore[arg-type]
            beta=beta,
            min_words=min_words,
            short_penalty=short_penalty,
        )
        outputs.append(
            {
                "id": str(item["id"]),
                "answer": res["selected"],
                "expected_utility": res["expected_utility"],
                "unique_count": res["unique_count"],
                "top_utilities": res["utilities"][:5],
            }
        )
    return outputs
