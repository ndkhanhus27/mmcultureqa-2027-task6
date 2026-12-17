"""Zero-leakage Visual-to-Wikipedia MENA Landmark RAG (SigLIP + ReflectiVA gating) and Gated Self-OCR helpers."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WIKI_TITLES_PATH = ROOT / "configs" / "mena_landmarks_wiki.json"

OCR_QUESTION_PATTERN = re.compile(
    r"\b("
    r"text|sign|signs|written|write|arabic|french|book|cover|title|banner|banners|"
    r"inscription|label|logo|livery|facade|protest|message|slogan|headline|"
    r"newspaper|poster|plaque|menu|license|plate|airline|name of the ship|"
    r"purpose of the building|what does .* say"
    r")\b",
    re.IGNORECASE,
)

LANDMARK_QUESTION_PATTERN = re.compile(
    r"\b("
    r"name of the building|name of the|landmark|monument|fortress|fort|castle|"
    r"mosque|citadel|palace|tower|towers|ancient site|historical site|ruins|"
    r"museum|parliament|shrine|cathedral|church|temple|pyramid|amphitheatre|"
    r"historical significance|prominent building|iconic|what building|what site|"
    r"what city|where is .* located"
    r")\b",
    re.IGNORECASE,
)

OCR_EXTRACTION_PROMPT = (
    "Transcribe all visible text (Arabic, French, English, or numbers) on signs, "
    "banners, book covers, building facades, logos, or plaques in this image verbatim. "
    "If there is no clearly readable text, respond with exactly: NONE"
)

_OCR_NONE_RE = re.compile(
    r"^(none|n/a|no readable text|no visible text|there is no (clearly )?(visible|readable) text).*$",
    re.IGNORECASE | re.DOTALL,
)


def should_trigger_ocr(question: str) -> bool:
    """Return True if the question targets text, signs, book covers, banners, or logos."""
    return bool(OCR_QUESTION_PATTERN.search(question or ""))


def clean_ocr_text(raw_text: str, max_chars: int = 240) -> str:
    """Clean raw OCR output; return empty string if model reported NONE or noise."""
    cleaned = re.sub(r"\s+", " ", (raw_text or "").strip()).strip("\"'` ")
    if len(cleaned) < 3:
        return ""
    if _OCR_NONE_RE.match(cleaned):
        return ""
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return cleaned


def is_landmark_question(question: str) -> bool:
    """ReflectiVA-style question gate: trigger visual landmark retrieval only for entity/site questions."""
    return bool(LANDMARK_QUESTION_PATTERN.search(question or ""))


def _first_sentence(text: str, max_chars: int = 220) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", clean)
    sent = parts[0] if parts else clean
    if len(sent) > max_chars:
        sent = sent[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return sent


def fetch_wikipedia_landmark_entry(title: str, timeout: float = 12.0) -> dict[str, Any] | None:
    """Fetch public Wikipedia REST summary + lead image URL for a single landmark title."""
    encoded = urllib.parse.quote(title.replace(" ", "_"), safe="")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MMCultureQA-Research-Bot/1.0 (SemEval-2027-Task6; academic-research)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    if data.get("type") == "disambiguation":
        return None
    thumb = (data.get("thumbnail") or {}).get("source") or (data.get("originalimage") or {}).get("source")
    extract = _first_sentence(str(data.get("extract") or ""))
    if not thumb or not extract:
        return None
    return {
        "title": str(data.get("title") or title),
        "extract": extract,
        "image_url": str(thumb),
        "page_url": str((data.get("content_urls") or {}).get("desktop", {}).get("page") or url),
    }


def _download_pil_image(url: str, timeout: float = 15.0) -> Any | None:
    from PIL import Image

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MMCultureQA-Research-Bot/1.0 (SemEval-2027-Task6; academic-research)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        return Image.open(BytesIO(raw)).convert("RGB")
    except Exception:
        return None


def _extract_siglip_features(model: Any, processor: Any, images: Sequence[Any], device: Any, batch_size: int = 16) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    all_feats: list[np.ndarray] = []
    for i in range(0, len(images), batch_size):
        batch_imgs = list(images[i : i + batch_size])
        inputs = processor(images=batch_imgs, return_tensors="pt")
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
            if hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
            feats = F.normalize(feats.float(), dim=-1)
        all_feats.append(feats.cpu().numpy().astype(np.float32))
    if not all_feats:
        return np.zeros((0, 1), dtype=np.float32)
    return np.concatenate(all_feats, axis=0)


class VisualLandmarkRetriever:
    """In-memory SigLIP visual landmark retriever with ReflectiVA-style cosine + margin + question gating."""

    def __init__(
        self,
        embeddings: np.ndarray,
        metadata: Sequence[dict[str, Any]],
        min_cosine: float = 0.85,
        min_margin: float = 0.02,
        require_landmark_question: bool = True,
    ) -> None:
        if len(embeddings) != len(metadata):
            raise ValueError("embeddings and metadata must have the same length.")
        norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        self.embeddings = (embeddings / norms).astype(np.float32)
        self.metadata = list(metadata)
        self.min_cosine = float(min_cosine)
        self.min_margin = float(min_margin)
        self.require_landmark_question = bool(require_landmark_question)

    def retrieve(self, query_embedding: np.ndarray, question: str) -> dict[str, Any]:
        """Return gated retrieval decision dict: {triggered, title, extract, sim1, sim2, margin, reason}."""
        if self.require_landmark_question and not is_landmark_question(question):
            return {"triggered": False, "reason": "question_gate_blocked", "sim1": 0.0, "sim2": 0.0, "margin": 0.0}
        if len(self.metadata) == 0:
            return {"triggered": False, "reason": "empty_index", "sim1": 0.0, "sim2": 0.0, "margin": 0.0}

        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        qn = float(np.linalg.norm(q))
        if qn <= 1e-12:
            return {"triggered": False, "reason": "zero_query_embedding", "sim1": 0.0, "sim2": 0.0, "margin": 0.0}
        q = q / qn

        sims = self.embeddings @ q
        order = np.argsort(-sims)
        top1_idx = int(order[0])
        sim1 = float(sims[top1_idx])
        sim2 = float(sims[int(order[1])]) if len(order) > 1 else 0.0
        margin = sim1 - sim2

        if sim1 < self.min_cosine:
            return {
                "triggered": False,
                "reason": "below_min_cosine",
                "candidate_title": self.metadata[top1_idx]["title"],
                "sim1": round(sim1, 5),
                "sim2": round(sim2, 5),
                "margin": round(margin, 5),
            }
        if margin < self.min_margin:
            return {
                "triggered": False,
                "reason": "ambiguous_margin",
                "candidate_title": self.metadata[top1_idx]["title"],
                "sim1": round(sim1, 5),
                "sim2": round(sim2, 5),
                "margin": round(margin, 5),
            }
        hit = self.metadata[top1_idx]
        return {
            "triggered": True,
            "reason": "passed_reflectiva_gate",
            "title": hit["title"],
            "extract": hit["extract"],
            "page_url": hit.get("page_url", ""),
            "sim1": round(sim1, 5),
            "sim2": round(sim2, 5),
            "margin": round(margin, 5),
        }

    def format_context(self, hit: dict[str, Any]) -> str:
        if not hit.get("triggered"):
            return ""
        return f"[Visual Landmark Reference: {hit['title']} — {hit['extract']}]"


def build_or_load_wikipedia_landmark_index(
    cache_dir: Path,
    titles_path: Path = DEFAULT_WIKI_TITLES_PATH,
    model_id: str = "google/siglip-so400m-patch14-384",
    device: str | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build (or load cached) SigLIP visual index over public Wikipedia MENA landmark images."""
    import torch
    from transformers import AutoModel, AutoProcessor

    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_path = cache_dir / "siglip_wiki_embeddings.npy"
    meta_path = cache_dir / "siglip_wiki_metadata.json"
    if emb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embs = np.load(str(emb_path))
        if len(embs) == len(meta) and len(meta) > 0:
            print(f"[visual_rag] Loaded cached Wikipedia SigLIP index ({len(meta)} landmarks) from {cache_dir}", flush=True)
            return embs, meta

    cfg = json.loads(titles_path.read_text(encoding="utf-8"))
    titles = list(cfg.get("titles") or [])
    print(f"[visual_rag] Fetching public Wikipedia summaries & lead images for {len(titles)} MENA landmarks...", flush=True)

    entries: list[dict[str, Any]] = []
    images: list[Any] = []
    for title in titles:
        entry = fetch_wikipedia_landmark_entry(title)
        if entry is None:
            continue
        img = _download_pil_image(entry["image_url"])
        if img is None:
            continue
        entries.append(entry)
        images.append(img)

    if not entries:
        raise RuntimeError("Failed to fetch any Wikipedia landmark images for visual index.")

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(dev)
    model.eval()
    embs = _extract_siglip_features(model, processor, images, device=dev, batch_size=16)

    del model, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    np.save(str(emb_path), embs)
    meta_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[visual_rag] Built Wikipedia SigLIP index: {len(entries)}/{len(titles)} landmarks indexed.", flush=True)
    return embs, entries


def precompute_visual_rag_contexts(
    rows: Sequence[dict[str, Any]],
    data_root: Path,
    cache_dir: Path,
    model_id: str = "google/siglip-so400m-patch14-384",
    min_cosine: float = 0.85,
    min_margin: float = 0.02,
    require_landmark_question: bool = True,
    titles_path: Path = DEFAULT_WIKI_TITLES_PATH,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Precompute gated visual Wikipedia contexts BEFORE loading the main VLM (0 GB extra VLM VRAM)."""
    import gc
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    embs, meta = build_or_load_wikipedia_landmark_index(
        cache_dir=cache_dir,
        titles_path=titles_path,
        model_id=model_id,
    )
    retriever = VisualLandmarkRetriever(
        embeddings=embs,
        metadata=meta,
        min_cosine=min_cosine,
        min_margin=min_margin,
        require_landmark_question=require_landmark_question,
    )

    candidate_rows = [
        r for r in rows if (not require_landmark_question) or is_landmark_question(str(r.get("question") or ""))
    ]
    contexts: dict[str, str] = {}
    hits_log: list[dict[str, Any]] = []
    if candidate_rows:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id).to(dev)
        model.eval()

        pil_imgs = [Image.open(data_root / str(r["image"])).convert("RGB") for r in candidate_rows]
        q_embs = _extract_siglip_features(model, processor, pil_imgs, device=dev, batch_size=32)

        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for r, q_emb in zip(candidate_rows, q_embs):
            rid = str(r["id"])
            res = retriever.retrieve(q_emb, str(r.get("question") or ""))
            if res.get("triggered"):
                contexts[rid] = retriever.format_context(res)
                hits_log.append(
                    {
                        "id": rid,
                        "title": res["title"],
                        "sim1": res["sim1"],
                        "sim2": res["sim2"],
                        "margin": res["margin"],
                    }
                )

    summary = {
        "index_size": len(meta),
        "model_id": model_id,
        "min_cosine": min_cosine,
        "min_margin": min_margin,
        "require_landmark_question": require_landmark_question,
        "question_gate_candidates": len(candidate_rows),
        "injected_count": len(contexts),
        "sample_hits": hits_log[:20],
    }
    print(
        f"[visual_rag] Gated Visual Wiki RAG: {len(contexts)}/{len(rows)} items injected "
        f"(candidates={len(candidate_rows)}, min_cosine={min_cosine}, min_margin={min_margin}).",
        flush=True,
    )
    return contexts, summary
