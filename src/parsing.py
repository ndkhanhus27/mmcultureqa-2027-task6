"""Response parsing for plain (E1/VLM) and selective-reasoning (E3) outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHARS = 5000

_ANS_CLOSED_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_ANS_OPEN_RE = re.compile(r"<answer>(.*)$", re.IGNORECASE | re.DOTALL)
_REASON_CLOSED_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.IGNORECASE | re.DOTALL)
_REASON_OPEN_RE = re.compile(r"<reasoning>(.*)$", re.IGNORECASE | re.DOTALL)
_THINK_CLOSED_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>(.*)$", re.IGNORECASE | re.DOTALL)
_TAG_STRIP_RE = re.compile(r"</?(?:reasoning|answer|think)>", re.IGNORECASE)


@dataclass
class ParseResult:
    answer: str
    reasoning: str
    status: str
    hit_token_limit: bool = False


def clean_answer(text: str | None) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").strip()
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_CHARS]


def parse_plain_response(raw_text: str | None, hit_token_limit: bool = False) -> ParseResult:
    raw = (raw_text or "").strip()
    if not raw:
        return ParseResult(answer="", reasoning="", status="empty", hit_token_limit=hit_token_limit)

    think_matches = _THINK_CLOSED_RE.findall(raw)
    if think_matches:
        reasoning = clean_answer("\n".join(think_matches))
        remainder = _THINK_CLOSED_RE.sub("", raw).strip()
        ans = clean_answer(_TAG_STRIP_RE.sub("", remainder))
        status = "ok_think_stripped" if ans else "empty_after_think"
        return ParseResult(answer=ans, reasoning=reasoning, status=status, hit_token_limit=hit_token_limit)

    if "</think>" in raw.lower():
        parts = re.split(r"</think>", raw, flags=re.IGNORECASE)
        reasoning = clean_answer(_TAG_STRIP_RE.sub("", parts[0]))
        ans = clean_answer(_TAG_STRIP_RE.sub("", parts[-1]))
        status = "ok_think_stripped" if ans else "empty_after_think"
        return ParseResult(answer=ans, reasoning=reasoning, status=status, hit_token_limit=hit_token_limit)

    open_think = _THINK_OPEN_RE.search(raw)
    if open_think:
        reasoning = clean_answer(open_think.group(1))
        ans = clean_answer(_TAG_STRIP_RE.sub("", raw[: open_think.start()]))
        status = "unclosed_think" if not ans else "ok_plain"
        return ParseResult(answer=ans, reasoning=reasoning, status=status, hit_token_limit=hit_token_limit)

    ans = clean_answer(raw)
    status = "ok_plain" if ans else "empty"
    return ParseResult(answer=ans, reasoning="", status=status, hit_token_limit=hit_token_limit)


def parse_e3_response(raw_text: str | None, hit_token_limit: bool = False) -> ParseResult:
    """Parse E3 selective-reasoning outputs (`e3-selective-v2`).

    Strict rules matching evaluation contract:
    - Extract `<answer>...</answer>` as the final answer (if multiple, take the last one).
    - If `<reasoning>` is opened and unclosed with NO `<answer>` tag, keep `answer=""`
      and status=`unclosed_reasoning_no_answer` (NEVER silently return reasoning as answer).
    - If `<answer>` is opened without closing `</answer>`, extract trailing text with
      status=`unclosed_answer` so cutoff is explicitly auditable.
    - If neither tag appears, return cleaned text with status=`direct_fallback`.
    """
    raw = (raw_text or "").strip()
    if not raw:
        return ParseResult(answer="", reasoning="", status="empty", hit_token_limit=hit_token_limit)

    reason_matches = _REASON_CLOSED_RE.findall(raw)
    reasoning = clean_answer(reason_matches[-1]) if reason_matches else ""

    ans_matches = _ANS_CLOSED_RE.findall(raw)
    if ans_matches:
        ans = clean_answer(_TAG_STRIP_RE.sub("", ans_matches[-1]))
        if not ans:
            return ParseResult(
                answer="",
                reasoning=reasoning,
                status="empty_answer_tag",
                hit_token_limit=hit_token_limit,
            )
        status = "ok_tagged" if reason_matches else "ok_answer_only"
        return ParseResult(answer=ans, reasoning=reasoning, status=status, hit_token_limit=hit_token_limit)

    open_ans = _ANS_OPEN_RE.search(raw)
    if open_ans:
        ans = clean_answer(_TAG_STRIP_RE.sub("", open_ans.group(1)))
        status = "unclosed_answer" if ans else "empty_unclosed_answer"
        return ParseResult(answer=ans, reasoning=reasoning, status=status, hit_token_limit=hit_token_limit)

    has_reasoning_tag = bool(re.search(r"<reasoning\b", raw, re.IGNORECASE))
    if has_reasoning_tag:
        if not reasoning:
            open_r = _REASON_OPEN_RE.search(raw)
            reasoning = clean_answer(open_r.group(1)) if open_r else ""
        status = "unclosed_reasoning_no_answer" if not reason_matches else "reasoning_only_no_answer"
        return ParseResult(answer="", reasoning=reasoning, status=status, hit_token_limit=hit_token_limit)

    ans = clean_answer(_TAG_STRIP_RE.sub("", raw))
    status = "direct_fallback" if ans else "empty"
    return ParseResult(answer=ans, reasoning="", status=status, hit_token_limit=hit_token_limit)


def parse_response(
    raw_text: str | None,
    parser_mode: str = "plain",
    hit_token_limit: bool = False,
) -> ParseResult:
    if parser_mode == "e3_tagged":
        return parse_e3_response(raw_text, hit_token_limit=hit_token_limit)
    return parse_plain_response(raw_text, hit_token_limit=hit_token_limit)


def summarize_parsing(results: list[ParseResult]) -> dict[str, object]:
    counts: dict[str, int] = {}
    empty_count = 0
    cutoff_count = 0
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
        if not r.answer:
            empty_count += 1
        if r.hit_token_limit:
            cutoff_count += 1
    total = len(results)
    return {
        "total": total,
        "empty_answers": empty_count,
        "empty_rate": round(empty_count / total, 6) if total else 0.0,
        "hit_token_limit": cutoff_count,
        "hit_token_limit_rate": round(cutoff_count / total, 6) if total else 0.0,
        "status_counts": dict(sorted(counts.items())),
    }
