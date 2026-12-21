"""Unit tests for Sprint 2 W8b Gated Self-OCR and W10 Visual-to-Wikipedia MENA Landmark RAG."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.visual_rag import (
    DEFAULT_WIKI_TITLES_PATH,
    VisualLandmarkRetriever,
    clean_ocr_text,
    is_landmark_question,
    should_trigger_ocr,
)


def test_gated_ocr_triggers_and_cleans_text() -> None:
    assert should_trigger_ocr("What is the title of the book shown in the image?")
    assert should_trigger_ocr("What is the main message conveyed by the protest signs?")
    assert should_trigger_ocr("What is the purpose of the building shown in the image?")
    assert not should_trigger_ocr("What type of food is being held in the image?")
    assert not should_trigger_ocr("What traditional dance is being performed?")

    assert clean_ocr_text("NONE") == ""
    assert clean_ocr_text("No visible text in the image.") == ""
    assert clean_ocr_text("  ") == ""
    assert clean_ocr_text("  Bourse des Valeurs Mobilieres de Tunis  ") == "Bourse des Valeurs Mobilieres de Tunis"


def test_visual_landmark_retriever_reflectiva_gates() -> None:
    assert is_landmark_question("What is the name of the building shown in the image, and what is its significance?")
    assert is_landmark_question("What historical site is depicted in the image?")
    assert not is_landmark_question("What type of bread is likely being prepared?")

    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    meta = [
        {"title": "National Assembly of Kuwait", "extract": "The National Assembly is the legislature of Kuwait."},
        {"title": "Masmak Fort", "extract": "Masmak Fort is a clay and mudbrick fort in Riyadh."},
        {"title": "Cave of the Patriarchs", "extract": "The Cave of the Patriarchs is a series of caves in Hebron."},
    ]
    retriever = VisualLandmarkRetriever(embs, meta, min_cosine=0.85, min_margin=0.05, require_landmark_question=True)

    # 1. Non-landmark question blocked even with exact embedding match
    blocked_q = retriever.retrieve(np.array([1.0, 0.0, 0.0]), "What type of food is on the table?")
    assert not blocked_q["triggered"]
    assert blocked_q["reason"] == "question_gate_blocked"

    # 2. Low cosine similarity blocked
    blocked_sim = retriever.retrieve(np.array([0.6, 0.6, 0.5]), "What landmark is shown in the image?")
    assert not blocked_sim["triggered"]
    assert blocked_sim["reason"] == "below_min_cosine"

    # 3. High cosine + clear margin passes ReflectiVA gate
    hit = retriever.retrieve(np.array([0.96, 0.2, 0.0]), "What is the name of the building shown in the image?")
    assert hit["triggered"]
    assert hit["title"] == "National Assembly of Kuwait"
    ctx = retriever.format_context(hit)
    assert "National Assembly of Kuwait" in ctx
    assert "legislature of Kuwait" in ctx


def test_wiki_landmark_config_has_zero_leakage_public_titles() -> None:
    data = json.loads(DEFAULT_WIKI_TITLES_PATH.read_text(encoding="utf-8"))
    titles = data["titles"]
    assert len(titles) >= 100
    assert "en.wikipedia.org" in data["source"]
    assert "National Assembly of Kuwait" in titles
    assert "Masmak Fort" in titles
    assert "Cave of the Patriarchs" in titles


def test_visual_zoom_gate_bbox_and_crop_and_think_parser() -> None:
    from PIL import Image

    from src.parsing import parse_plain_response
    from src.visual_zoom import (
        build_dual_view_user_prompt,
        build_zoom_grounding_prompt,
        crop_evidence_region,
        parse_normalized_bbox,
        should_trigger_visual_zoom,
    )

    assert should_trigger_visual_zoom("What is the title of the book shown in the image?") is True
    assert should_trigger_visual_zoom("What is the main message conveyed by the protest signs?") is True
    assert should_trigger_visual_zoom("What is the weather like in this desert landscape?") is False

    assert parse_normalized_bbox("[120, 200, 480, 620]") == (120, 200, 480, 620)
    assert parse_normalized_bbox("NONE") is None
    assert parse_normalized_bbox("[0, 0, 990, 990]") is None
    assert parse_normalized_bbox("[100, 100, 105, 105]") is None
    assert parse_normalized_bbox("[500, 400, 200, 600]") is None

    img = Image.new("RGB", (1000, 800), color=(20, 40, 60))
    cropped = crop_evidence_region(img, (200, 200, 500, 500), pad_ratio=0.1)
    assert cropped.size[0] < 1000 and cropped.size[1] < 800
    assert "0-1000" in build_zoom_grounding_prompt("What is written on the sign?")
    assert "Image 2" in build_dual_view_user_prompt("Question: test")

    res = parse_plain_response("<think>Let me inspect the Arabic book cover carefully.</think>\nThe title is Al-Kitab.")
    assert res.answer == "The title is Al-Kitab."
    assert "Arabic book cover" in res.reasoning
    assert res.status == "ok_think_stripped"
