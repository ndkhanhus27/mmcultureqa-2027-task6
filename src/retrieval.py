"""Zero-leakage gated cultural retrieval (Unicode Word + Char BM25 with RRF Tie-Cap).

Designed to protect BERTScore Precision: retrieved passages are injected ONLY when
the relevance score meets `min_score`; noisy low-relevance hits return empty.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def tokenize_char_ngrams(text: str, n: int = 4) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    if len(cleaned) < n:
        return [cleaned] if cleaned else []
    return [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]


class SimpleBM25:
    """Lightweight Okapi BM25 index requiring zero external native extensions."""

    def __init__(self, tokenized_docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_docs)
        self.doc_lens = [len(d) for d in tokenized_docs]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for doc in tokenized_docs:
            c = Counter(doc)
            self.tfs.append(c)
            for term in c:
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query_tokens: Sequence[str]) -> list[float]:
        if not query_tokens or self.n_docs == 0:
            return [0.0] * self.n_docs
        scores = [0.0] * self.n_docs
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf_map in enumerate(self.tfs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[idx] / self.avgdl))
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class GatedCulturalRetriever:
    """Hybrid Word-BM25 + Char-4gram-BM25 retriever with RRF fusion and strict relevance gate."""

    def __init__(self, passages: Sequence[dict[str, Any]], rrf_k: int = 60, max_bonus_cap: float = 0.005) -> None:
        self.passages = list(passages)
        self.rrf_k = rrf_k
        self.max_bonus_cap = max_bonus_cap
        texts = [
            f"{p.get('title', '')} {p.get('text', '') or p.get('question', '')}".strip()
            for p in self.passages
        ]
        self.word_bm25 = SimpleBM25([tokenize_words(t) for t in texts])
        self.char_bm25 = SimpleBM25([tokenize_char_ngrams(t, n=4) for t in texts])

    @classmethod
    def from_jsonl(cls, path: Path) -> "GatedCulturalRetriever":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        return cls(rows)

    def retrieve(
        self,
        query: str,
        top_k: int = 1,
        min_word_bm25: float = 4.0,
        exclude_id: str | None = None,
        prefer_country: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self.passages or not query.strip():
            return []

        w_scores = self.word_bm25.score_all(tokenize_words(query))
        c_scores = self.char_bm25.score_all(tokenize_char_ngrams(query, n=4))

        w_order = sorted(range(len(self.passages)), key=lambda i: w_scores[i], reverse=True)
        c_order = sorted(range(len(self.passages)), key=lambda i: c_scores[i], reverse=True)

        w_rank = {idx: rank for rank, idx in enumerate(w_order, 1)}
        c_rank = {idx: rank for rank, idx in enumerate(c_order, 1)}

        candidates: list[tuple[float, float, int]] = []
        for idx, p in enumerate(self.passages):
            pid = str(p.get("id", ""))
            if exclude_id is not None and pid == str(exclude_id):
                continue
            if w_scores[idx] < min_word_bm25:
                continue
            rrf = (1.0 / (self.rrf_k + w_rank[idx])) + (1.0 / (self.rrf_k + c_rank[idx]))
            # RRF Tie-Cap bonus (matches TaskQA RRF tie-cap rule so metadata never evicts strong lexical hits)
            if prefer_country and str(p.get("country", "")).lower() == prefer_country.lower():
                rrf += min(self.max_bonus_cap, 0.25 * (1.0 / (self.rrf_k + 1)))
            candidates.append((rrf, w_scores[idx], idx))

        candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
        results: list[dict[str, Any]] = []
        for rrf, bm25_s, idx in candidates[:top_k]:
            item = dict(self.passages[idx])
            item["rrf_score"] = round(float(rrf), 6)
            item["word_bm25_score"] = round(float(bm25_s), 4)
            results.append(item)
        return results


def format_gated_context(passages: Sequence[dict[str, Any]], max_chars: int = 500) -> str:
    if not passages:
        return ""
    blocks = []
    for p in passages:
        title = str(p.get("title", "")).strip()
        text = str(p.get("text", "")).strip()
        snippet = f"{title}: {text}" if title else text
        blocks.append(snippet[:max_chars])
    return "Relevant reference context:\n" + "\n".join(f"- {b}" for b in blocks) + "\n\n"
