"""Lấy và lọc transcript đoạn video YouTube qua video-mcp để bám nguồn câu hỏi củng cố."""
from __future__ import annotations

import asyncio
import concurrent.futures
import os
import re
from collections.abc import Sequence
from typing import Any

from document_chunk.shared.logger import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[^\W\d_]{3,}|[a-zA-Z0-9_]{2,}", re.UNICODE)
_MAX_MCP_PAGES = 10


def filter_cues_by_segment(
    cues: Sequence[dict[str, Any]],
    start_sec: int | float | None = None,
    end_sec: int | float | None = None,
) -> list[dict[str, Any]]:
    """Lọc các cue transcript giao với đoạn cắt `[start_sec, end_sec]` (hỗ trợ biên mở)."""
    start_ms = int(float(start_sec) * 1000) if start_sec is not None else None
    end_ms = int(float(end_sec) * 1000) if end_sec is not None else None

    out: list[dict[str, Any]] = []
    for cue in cues:
        if not isinstance(cue, dict):
            continue
        text = str(cue.get("text") or "").strip()
        if not text:
            continue
        c_start = int(cue.get("start_ms") or 0)
        c_end = int(cue.get("end_ms") if cue.get("end_ms") is not None else c_start)
        if c_end < c_start:
            c_end = c_start

        if start_ms is not None:
            if c_end == c_start:
                if c_start < start_ms:
                    continue
            elif c_end <= start_ms:
                continue
        if end_ms is not None and c_start >= end_ms:
            continue
        out.append(cue)
    return out


def format_segment_transcript(
    cues: Sequence[dict[str, Any]],
    max_chars: int = 8000,
) -> str:
    """Định dạng các cue đã lọc kèm mốc `[mm:ss]` phục vụ ngữ cảnh LLM."""
    lines: list[str] = []
    total = 0
    for cue in cues:
        text = str(cue.get("text") or "").strip()
        if not text:
            continue
        start_sec = max(0, int(cue.get("start_ms") or 0) // 1000)
        mm, ss = divmod(start_sec, 60)
        line = f"[{mm:02d}:{ss:02d}] {text}"
        add_len = len(line) + (1 if lines else 0)
        if total + add_len > max_chars:
            break
        lines.append(line)
        total += add_len
    return "\n".join(lines)


def compute_transcript_slide_coverage(
    transcript_text: str,
    slide_texts: Sequence[str],
) -> dict[str, Any]:
    """Đo mức độ phủ thuật ngữ giữa transcript đoạn YouTube và nội dung dải trang slide."""
    t_words = _TOKEN_RE.findall((transcript_text or "").lower())
    s_joined = "\n".join(str(s or "") for s in slide_texts)
    s_words = _TOKEN_RE.findall(s_joined.lower())
    t_set = set(t_words)
    s_set = set(s_words)
    matched = sorted(t_set & s_set)
    ratio = round(len(matched) / len(s_set), 3) if s_set else 0.0
    return {
        "overlap_ratio": ratio,
        "matched_term_count": len(matched),
        "matched_terms": matched[:30],
        "transcript_word_count": len(t_words),
        "slide_word_count": len(s_words),
    }


def _run_async(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _call_get_youtube_transcript_pages(
    *,
    mcp_url: str,
    video_id: str,
    language: str,
    end_sec: int | float | None,
    timeout_seconds: float,
) -> dict[str, Any] | None:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    end_ms_limit = int(float(end_sec) * 1000) if end_sec is not None else None
    all_cues: list[dict[str, Any]] = []
    transcript_id: str | None = None
    source: str | None = None
    resolved_lang = language
    from_cue = 0

    async with streamable_http_client(mcp_url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), timeout=timeout_seconds)
            for _ in range(_MAX_MCP_PAGES):
                args: dict[str, Any] = {
                    "video_id": video_id,
                    "language": language,
                    "from_cue": from_cue,
                    "limit": 100,
                }
                if transcript_id:
                    args["transcript_id"] = transcript_id
                res = await asyncio.wait_for(
                    session.call_tool("get_youtube_transcript", args),
                    timeout=timeout_seconds,
                )
                if getattr(res, "isError", False):
                    return None
                payload = getattr(res, "structuredContent", None)
                if not isinstance(payload, dict):
                    return None

                transcript_id = payload.get("transcript_id") or transcript_id
                source = payload.get("source") or source
                resolved_lang = payload.get("language") or resolved_lang
                page_cues = [c for c in (payload.get("cues") or []) if isinstance(c, dict)]
                all_cues.extend(page_cues)

                if end_ms_limit is not None and page_cues:
                    last_start = int(page_cues[-1].get("start_ms") or 0)
                    if last_start >= end_ms_limit:
                        break
                next_cue = payload.get("next_cue")
                if next_cue is None:
                    break
                from_cue = int(next_cue)

    return {
        "cues": all_cues,
        "source": source or "youtube",
        "language": resolved_lang,
    }


def fetch_youtube_segment_transcript(
    video_id: str,
    *,
    start_sec: int | float | None = None,
    end_sec: int | float | None = None,
    mcp_url: str | None = None,
    languages: Sequence[str] = ("vi", "en"),
    timeout_seconds: float = 15.0,
) -> dict[str, Any] | None:
    """
    Gọi `get_youtube_transcript` qua `video-mcp`, lọc theo `[start_sec, end_sec]`.
    Trả về `None` an toàn nếu không cấu hình `VIDEO_MCP_URL`, video không có phụ đề hoặc lỗi mạng.
    """
    clean_id = (video_id or "").strip()
    url = (mcp_url or os.getenv("VIDEO_MCP_URL") or "").strip()
    if not clean_id or not url:
        return None

    for lang in languages:
        try:
            raw = _run_async(
                _call_get_youtube_transcript_pages(
                    mcp_url=url,
                    video_id=clean_id,
                    language=lang,
                    end_sec=end_sec,
                    timeout_seconds=timeout_seconds,
                )
            )
            if not raw or not raw.get("cues"):
                continue
            filtered = filter_cues_by_segment(
                raw["cues"], start_sec=start_sec, end_sec=end_sec
            )
            formatted = format_segment_transcript(filtered)
            if not formatted:
                continue
            return {
                "video_id": clean_id,
                "language": raw.get("language") or lang,
                "source": raw.get("source") or "youtube",
                "start_sec": start_sec,
                "end_sec": end_sec,
                "cue_count": len(filtered),
                "text": formatted,
            }
        except Exception as exc:
            logger.warning(
                "youtube_transcript.fetch_failed",
                video_id=clean_id,
                language=lang,
                error=str(exc),
            )
    return None
