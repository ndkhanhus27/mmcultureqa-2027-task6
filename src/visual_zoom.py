"""Training-Free Active Visual Search & Dual-View Evidence Zoom (V*-Zoom).

Grounded in V* / SEAL (Wu & Xie, CVPR 2024), Chain-of-Focus (2025), and
CropVLM (CVPR 2026): on latency-gated fine-detail / text / symbol questions,
the single VLM first localizes the target evidence bounding box in [0, 1000]
normalized coordinates, crops the original full-resolution image with context
padding, and answers jointly from [global_image, zoomed_evidence_crop].
"""

from __future__ import annotations

import re
from typing import Any

_ZOOM_TRIGGER_RE = re.compile(
    r"\b("
    r"text|sign|signs|signage|banner|banners|poster|billboard|placard|protest|"
    r"book|title|cover|newspaper|magazine|headline|inscription|written|reads|"
    r"arabic|french|label|packaging|logo|emblem|symbol|flag|flags|badge|coat of arms|"
    r"coin|banknote|currency|stamp|license plate|number plate|street name|"
    r"mosaic|carving|engraving|calligraphy|pattern|motif|embroidery|bracelet|jewelry"
    r")\b",
    re.IGNORECASE,
)

_BBOX_RE = re.compile(
    r"[\[\(]\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*[\]\)]"
)

ZOOM_GROUNDING_SYSTEM_PROMPT = (
    "You are a precise visual grounding assistant. "
    "Output ONLY a single bounding box [x1, y1, x2, y2] in 0-1000 integer coordinates "
    "for the most informative region, or output NONE if the whole image is needed."
)


def should_trigger_visual_zoom(question: str) -> bool:
    """High-precision lexical/intent gate targeting fine-detail & text-bearing questions."""
    if not question:
        return False
    return bool(_ZOOM_TRIGGER_RE.search(question))


def build_zoom_grounding_prompt(question: str) -> str:
    return (
        f"Question: {question.strip()}\n"
        "Locate the single most important fine-grained visual region (such as text, "
        "a sign, book cover, flag, emblem, or detailed object) needed to answer this question.\n"
        "Reply with ONLY [x1, y1, x2, y2] in 0-1000 normalized coordinates (x1<x2, y1<y2), "
        "or reply NONE if no zoomed crop is needed."
    )


def parse_normalized_bbox(
    raw_text: str | None,
    min_area_frac: float = 0.015,
    max_area_frac: float = 0.70,
) -> tuple[int, int, int, int] | None:
    """Parse [x1, y1, x2, y2] in 0-1000 coords; return None on abstain or degenerate/oversized box."""
    if not raw_text:
        return None
    txt = raw_text.strip()
    if not txt or "NONE" in txt.upper():
        return None
    m = _BBOX_RE.search(txt)
    if not m:
        return None
    x1, y1, x2, y2 = (int(m.group(i)) for i in range(1, 5))
    x1 = max(0, min(1000, x1))
    y1 = max(0, min(1000, y1))
    x2 = max(0, min(1000, x2))
    y2 = max(0, min(1000, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    area_frac = ((x2 - x1) * (y2 - y1)) / 1_000_000.0
    if area_frac < min_area_frac or area_frac > max_area_frac:
        return None
    return (x1, y1, x2, y2)


def crop_evidence_region(
    img: Any,
    bbox_1000: tuple[int, int, int, int],
    pad_ratio: float = 0.12,
    min_side_px: int = 96,
) -> Any:
    """Crop normalized [x1, y1, x2, y2] from a PIL Image with context padding."""
    w, h = img.size
    x1, y1, x2, y2 = bbox_1000
    px1 = (x1 / 1000.0) * w
    py1 = (y1 / 1000.0) * h
    px2 = (x2 / 1000.0) * w
    py2 = (y2 / 1000.0) * h

    bw = max(px2 - px1, float(min_side_px))
    bh = max(py2 - py1, float(min_side_px))
    pad_x = bw * pad_ratio
    pad_y = bh * pad_ratio

    left = max(0, int(round(px1 - pad_x)))
    top = max(0, int(round(py1 - pad_y)))
    right = min(w, int(round(px2 + pad_x)))
    bottom = min(h, int(round(py2 + pad_y)))

    if right - left < 16 or bottom - top < 16:
        return img
    return img.crop((left, top, right, bottom))


def build_dual_view_user_prompt(base_user_text: str) -> str:
    """Prefix user prompt explaining the dual-view [full image, zoomed crop] input."""
    return (
        "Image 1 is the full scene; Image 2 is a high-resolution zoomed crop of the key "
        "evidence region (text, sign, symbol, or detail). Use both views together to answer accurately.\n"
        + base_user_text
    )
