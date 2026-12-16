"""Unit tests for pinned HF assets, prompts, and E1/E3 response parsing."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.assets import (
    format_user_prompt,
    load_hf_assets,
    load_prompts,
    resolve_adapter_spec,
    resolve_prompt,
    verify_sha256,
)
from src.parsing import parse_e3_response, parse_plain_response, summarize_parsing


def test_pinned_hf_assets_and_revisions() -> None:
    assets = load_hf_assets()
    assert assets["dataset"]["repo_id"] == "QCRI/MMCQA-SemEval27"
    assert assets["dataset"]["revision"] == "41c0b5b285778c1bbefceb14bacae683fcacfe9b"
    assert assets["official_scorer"]["bertscore_model"] == "jhu-clsp/mmBERT-base"
    assert assets["official_scorer"]["num_layers"] == 17

    e1 = resolve_adapter_spec("E1", assets)
    e3 = resolve_adapter_spec("E3", assets)
    assert e1 is not None and e1["revision"] == "cfe955d5cfe0fbe1193ba2a6cfc6129cc286570e"
    assert e3 is not None and e3["revision"] == "d475ce09631a1a5b1e06c0d5d700a18cdde0fa52"
    assert e1["native_max_pixels"] == 401408
    assert e3["native_max_pixels"] == 262144


def test_adapter_rejects_main_revision() -> None:
    bad_assets = {"adapters": {"BAD": {"repo_id": "x/y", "revision": "main"}}}
    with pytest.raises(ValueError, match="never 'main'"):
        resolve_adapter_spec("BAD", bad_assets)


def test_verify_sha256_pass_and_fail() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "sample.bin"
        p.write_bytes(b"mmcultureqa")
        res = verify_sha256(p, None)
        assert res["verified"] is True
        assert verify_sha256(p, res["sha256"])["verified"] is True
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            verify_sha256(p, "0" * 64)


def test_prompts_format_cleanly() -> None:
    prompts = load_prompts()
    e1_p = resolve_prompt("E1", prompts)
    e3_p = resolve_prompt("E3", prompts)
    assert e3_p["version"] == "e3-selective-v2"
    assert "What dish is this?" in format_user_prompt(e1_p, "What dish is this?")
    assert "<answer>...</answer>" in format_user_prompt(e3_p, "What dish is this?")


def test_e3_parser_all_cases() -> None:
    r1 = parse_e3_response("<reasoning>It has desert rose discs.</reasoning>\n<answer>The National Museum of Qatar.</answer>")
    assert r1.status == "ok_tagged"
    assert r1.answer == "The National Museum of Qatar."
    assert "desert rose" in r1.reasoning

    r2 = parse_e3_response("<answer>Koshari.</answer>")
    assert r2.status == "ok_answer_only"
    assert r2.answer == "Koshari."

    # Critical contract: unclosed <reasoning> with no <answer> MUST keep answer empty
    r3 = parse_e3_response("<reasoning>The photo shows a traditional coffee pot called dallah...", hit_token_limit=True)
    assert r3.status == "unclosed_reasoning_no_answer"
    assert r3.answer == ""
    assert r3.hit_token_limit is True

    r4 = parse_e3_response("<reasoning>Seen in Doha.</reasoning><answer>Souq Waqif", hit_token_limit=True)
    assert r4.status == "unclosed_answer"
    assert r4.answer == "Souq Waqif"

    r5 = parse_e3_response("A traditional brass coffee pot.")
    assert r5.status == "direct_fallback"
    assert r5.answer == "A traditional brass coffee pot."

    r6 = parse_e3_response("   ")
    assert r6.status == "empty"
    assert r6.answer == ""

    summary = summarize_parsing([r1, r2, r3, r4, r5, r6])
    assert summary["total"] == 6
    assert summary["empty_answers"] == 2
    assert summary["hit_token_limit"] == 2


def test_plain_parser() -> None:
    res = parse_plain_response("  It is   falafel. \n")
    assert res.status == "ok_plain"
    assert res.answer == "It is falafel."
