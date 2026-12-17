"""Zero-leakage Visual-to-Wikipedia MENA Landmark RAG (SigLIP + ReflectiVA gating) and Gated Self-OCR helpers."""

from __future__ import annotations

import json
import re
import time
import urllib.error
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


def fetch_wikipedia_landmark_entries_batch(titles: Sequence[str], batch_size: int = 20, timeout: float = 15.0) -> list[dict[str, Any]]:
    """Fetch public Wikipedia summaries + thumbnail URLs via batched MediaWiki Action API calls."""
    entries: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    headers = {"User-Agent": "MMCultureQA-Research/1.0 (https://github.com/ndkhanhus27/mmcultureqa-2027-task6; Python-urllib)"}
    for i in range(0, len(titles), batch_size):
        chunk = list(titles[i : i + batch_size])
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "format": "json",
                "redirects": "1",
                "prop": "pageimages|extracts",
                "piprop": "thumbnail",
                "pithumbsize": "384",
                "pilimit": "max",
                "exlimit": "max",
                "exintro": "1",
                "exsentences": "2",
                "explaintext": "1",
                "titles": "|".join(chunk),
            }
        )
        url = f"https://en.wikipedia.org/w/api.php?{params}"
        req = urllib.request.Request(url, headers=headers)
        data: dict[str, Any] | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as err:
                if err.code in {429, 503} and attempt < 2:
                    wait_s = 3.0 * (attempt + 1)
                    print(f"[visual_rag] Wikipedia API {err.code} on chunk {i}; sleeping {wait_s:.1f}s...", flush=True)
                    time.sleep(wait_s)
                    continue
                print(f"[visual_rag] MediaWiki batch API error (chunk {i}): {err}", flush=True)
                break
            except Exception as exc:
                print(f"[visual_rag] MediaWiki batch API error (chunk {i}): {exc}", flush=True)
                break
        if data is None:
            continue
        pages = (data.get("query") or {}).get("pages") or {}
        for page in pages.values():
            if page.get("missing") is not None:
                continue
            title = str(page.get("title") or "").strip()
            thumb = (page.get("thumbnail") or {}).get("source")
            extract = _first_sentence(str(page.get("extract") or ""))
            if not title or not thumb or not extract or title in seen_titles:
                continue
            seen_titles.add(title)
            entries.append(
                {
                    "title": title,
                    "extract": extract,
                    "image_url": str(thumb),
                    "page_url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                }
            )
        time.sleep(1.0)
    return entries


def _download_pil_image(url: str, timeout: float = 12.0) -> Any | None:
    from PIL import Image

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MMCultureQA-Research/1.0 (https://github.com/ndkhanhus27/mmcultureqa-2027-task6; Python-urllib)"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            return Image.open(BytesIO(raw)).convert("RGB")
        except urllib.error.HTTPError as err:
            if err.code in {429, 503} and attempt < 2:
                retry_after = err.headers.get("Retry-After") if err.headers else None
                try:
                    wait_s = float(retry_after) if retry_after else 3.0 * (attempt + 1)
                except ValueError:
                    wait_s = 3.0 * (attempt + 1)
                time.sleep(min(wait_s, 15.0))
                continue
            return None
        except Exception:
            return None
    return None


def _extract_siglip_features(model: Any, processor: Any, images: Sequence[Any], device: Any, batch_size: int = 16) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    try:
        model_dtype = next(model.parameters()).dtype
    except StopIteration:
        model_dtype = torch.float32

    all_feats: list[np.ndarray] = []
    for i in range(0, len(images), batch_size):
        batch_imgs = list(images[i : i + batch_size])
        inputs = processor(images=batch_imgs, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=model_dtype)
        with torch.no_grad():
            feats = model.get_image_features(pixel_values=pixel_values)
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
    print(f"[visual_rag] Fetching public Wikipedia summaries & lead images via batch API for {len(titles)} MENA landmarks...", flush=True)

    meta_entries = fetch_wikipedia_landmark_entries_batch(titles)
    if not meta_entries:
        print("[visual_rag] Batch API empty, falling back to single REST fetches...", flush=True)
        for title in titles:
            entry = fetch_wikipedia_landmark_entry(title)
            if entry is not None:
                meta_entries.append(entry)

    entries: list[dict[str, Any]] = []
    images: list[Any] = []
    for idx, entry in enumerate(meta_entries, 1):
        img = _download_pil_image(entry["image_url"])
        if img is not None:
            entries.append(entry)
            images.append(img)
        if idx % 25 == 0:
            print(f"[visual_rag] Downloaded {len(entries)}/{idx} landmark thumbnails...", flush=True)
        time.sleep(0.35)

    if len(entries) < 20 and len(meta_entries) >= 20:
        raise RuntimeError(f"Too few Wikipedia landmark images downloaded ({len(entries)}/{len(meta_entries)}).")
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
