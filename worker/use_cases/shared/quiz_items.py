"""
Phần dựng câu dùng chung cho quiz theo LO và quiz micro-content: nguồn của câu
theo câu trích nguyên văn, và hiểu lầm của từng phương án sai cho hồ sơ.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from worker.use_cases.shared.evidence_quote import find_quote
from worker.use_cases.shared.quiz_schema import QuestionBase


def quote_sources(
    q: QuestionBase,
    *,
    chunk_ids: Sequence[str],
    texts: Mapping[str, str],
    pages: Mapping[str, int | None] | None = None,
) -> tuple[tuple[str, ...], bool, dict[str, Any]]:
    """
    (source_chunk_ids, có phải suy ra không, mục hồ sơ về câu trích).

    Câu trích tìm thấy → nguồn là đúng đoạn chứa nó, kèm số trang. Không có câu
    trích hợp lệ (chỉ còn khi giám khảo hỏng) → id model trả nếu khớp đoạn đã
    đưa; không khớp id nào thì gán TOÀN BỘ đoạn đã đưa vào prompt và đánh dấu
    suy ra: trước đây code gán 3 đoạn đầu, trông như nguồn thật nhưng là đoán.
    """
    quote = (q.evidence_quote or "").strip()
    match = find_quote(quote, texts) if quote else None
    evidence: dict[str, Any] = {
        "evidence_quote": quote or None,
        "evidence_quote_found": match is not None,
        "evidence_quote_chunk_id": match.chunk_id if match else None,
        "evidence_quote_page": (pages or {}).get(match.chunk_id) if match else None,
    }
    if match is not None:
        return (match.chunk_id,), False, evidence
    valid = tuple(c for c in q.source_chunk_ids if c in chunk_ids)
    if valid:
        return valid, False, evidence
    return tuple(chunk_ids), True, evidence


def distractor_rationales(q: QuestionBase) -> list[dict[str, str]] | None:
    rationales = getattr(q, "distractor_rationales", None) or []
    return [{"choice": r.choice, "misconception": r.misconception} for r in rationales] or None


__all__ = ["distractor_rationales", "quote_sources"]
