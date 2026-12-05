"""Unit tests cho Chặng 4B mục 1: Lọc transcript đoạn YouTube và bám nguồn cho GenerateMicroQuizUseCase."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

from document_chunk.domain.ports.metadata_store import StoredChunkMetadata
from document_chunk.shared.result import Ok
from tests.support import as_llm_client
from worker.llm_role import LlmRole
from worker.runners.content_generation_worker import ContentGenerationJob, _micro_quiz_request
from worker.services.youtube_transcript import (
    compute_transcript_slide_coverage,
    fetch_youtube_segment_transcript,
    filter_cues_by_segment,
    format_segment_transcript,
)
from worker.use_cases.generate_micro_quiz import (
    _MICRO_QUIZ_ID_NAMESPACE,
    GenerateMicroQuizRequest,
    GenerateMicroQuizUseCase,
)


def _mock_store(chunks: list[StoredChunkMetadata] | None = None) -> MagicMock:
    store = MagicMock()
    store.get_course.return_value = Ok(None)
    store.list_chunks.return_value = Ok(chunks or [])
    store.record_llm_usage.return_value = Ok(None)
    return store


def _quiz_llms(chunk_id_ref: str):
    calls: list[str] = []

    def gen_side_effect(prompt: str, system: str | None = None):
        calls.append(prompt)
        return Ok(
            json.dumps(
                {
                    "questions": [
                        {
                            "question": "Điều kiện Coffman thứ tư trong deadlock là gì?",
                            "choices": [
                                "Chờ vòng tròn (Circular Wait)",
                                "Cấp phát tuần tự",
                                "Tăng tốc độ CPU",
                                "Xóa hàng đợi",
                            ],
                            "correct_index": 0,
                            "explanation": "Theo đoạn giảng trong video, chờ vòng tròn là điều kiện thứ tư gây ra deadlock.",
                            "difficulty": "easy",
                            "lo_alignment_rationale": "Kiểm tra khái niệm đã giải thích trong đoạn YouTube.",
                            "source_chunk_ids": [chunk_id_ref],
                        }
                    ]
                }
            )
        )

    writer = as_llm_client(MagicMock())
    writer.model_id = "gemini-2.5-flash"
    writer.generate.side_effect = gen_side_effect

    verifier = as_llm_client(MagicMock())
    verifier.model_id = "deepseek-chat"
    verifier.generate.return_value = Ok(
        json.dumps(
            {"verdicts": [{"question_index": 0, "verdict": "supported", "reason": "Khớp transcript."}]}
        )
    )
    return writer, verifier, calls


def test_filter_and_format_youtube_segment_cues():
    cues = [
        {"index": 0, "start_ms": 200_000, "end_ms": 252_000, "text": "Phần ngoài đoạn cắt (trước)."},
        {"index": 1, "start_ms": 252_000, "end_ms": 290_000, "text": "Giới thiệu bốn điều kiện Coffman."},
        {"index": 2, "start_ms": 290_000, "end_ms": 378_000, "text": "Điều kiện thứ tư là chờ vòng tròn."},
        {"index": 3, "start_ms": 378_000, "end_ms": 420_000, "text": "Phần ngoài đoạn cắt (sau)."},
    ]
    filtered = filter_cues_by_segment(cues, start_sec=252, end_sec=378)
    assert [c["index"] for c in filtered] == [1, 2]
    formatted = format_segment_transcript(filtered)
    assert "[04:12] Giới thiệu bốn điều kiện Coffman." in formatted
    assert "[04:50] Điều kiện thứ tư là chờ vòng tròn." in formatted
    assert "ngoài đoạn cắt" not in formatted


def test_compute_transcript_slide_coverage():
    cov = compute_transcript_slide_coverage(
        "Giảng về deadlock, điều kiện Coffman và chờ vòng tròn trong hệ điều hành.",
        ["Deadlock xảy ra khi có bốn điều kiện Coffman gồm chờ vòng tròn và chiếm giữ chờ."],
    )
    assert cov["overlap_ratio"] > 0.3
    assert "deadlock" in cov["matched_terms"]
    assert "coffman" in cov["matched_terms"]


def test_fetch_youtube_transcript_returns_none_without_mcp_url(monkeypatch):
    monkeypatch.delenv("VIDEO_MCP_URL", raising=False)
    assert fetch_youtube_segment_transcript("dQw4w9WgXcQ", start_sec=10, end_sec=60) is None


def test_micro_quiz_attaches_youtube_segment_with_slides_and_youtube_only():
    chunks = [
        StoredChunkMetadata(
            chunk_id="c-slide-2",
            document_id="doc-os",
            chunk_index=0,
            heading_path=("Deadlock",),
            page_number=2,
            content_text="Bốn điều kiện Coffman gây deadlock gồm loại trừ tương hỗ và chờ vòng tròn.",
        )
    ]
    store = _mock_store(chunks)
    fetched_calls: list[tuple[str, int | None, int | None]] = []

    def fake_fetcher(video_id: str, *, start_sec=None, end_sec=None):
        fetched_calls.append((video_id, start_sec, end_sec))
        return {
            "video_id": video_id,
            "language": "vi",
            "source": "youtube-captions",
            "cue_count": 2,
            "text": "[04:12] Trong đoạn này mình xem điều kiện thứ tư là chờ vòng tròn gây deadlock.",
        }

    # Case 1: Có cả slide nguồn + YouTube cắt đoạn
    writer, verifier, gen_calls = _quiz_llms("c-slide-2")
    uc = GenerateMicroQuizUseCase(
        metadata_store=store,
        llm_client=writer,
        llm_provider="gemini",
        verifier=LlmRole(client=verifier, provider="deepseek"),
        transcript_fetcher=fake_fetcher,
    )
    res = uc.execute(
        GenerateMicroQuizRequest(
            course_id="c1",
            micro_content_id="mc-yt-1",
            topic_title="Deadlock",
            document_id="doc-os",
            page_from=2,
            page_to=2,
            count=1,
            question_types=("MCQ_SINGLE",),
            youtube_video_id="yt123456789",
            youtube_start_sec=252,
            youtube_end_sec=378,
        )
    )
    assert res.is_ok()
    assert fetched_calls == [("yt123456789", 252, 378)]
    assert "[Transcript video YouTube yt123456789 (252s–378s)" in gen_calls[0]
    assert "chờ vòng tròn gây deadlock" in gen_calls[0]

    # Case 2: Chỉ gắn YouTube (không có document_id hay script) -> vẫn sinh quiz hợp lệ
    expected_yt_cid = str(uuid.uuid5(_MICRO_QUIZ_ID_NAMESPACE, "youtube:mc-yt-only:yt987654321"))
    w2, v2, calls2 = _quiz_llms(expected_yt_cid)
    uc2 = GenerateMicroQuizUseCase(
        metadata_store=_mock_store([]),
        llm_client=w2,
        llm_provider="gemini",
        verifier=LlmRole(client=v2, provider="deepseek"),
        transcript_fetcher=fake_fetcher,
    )
    res2 = uc2.execute(
        GenerateMicroQuizRequest(
            course_id="c1",
            micro_content_id="mc-yt-only",
            topic_title="Deadlock YouTube Only",
            count=1,
            question_types=("MCQ_SINGLE",),
            youtube_video_id="yt987654321",
            youtube_start_sec=60,
            youtube_end_sec=180,
        )
    )
    assert res2.is_ok()
    assert res2.unwrap().quiz_count == 1
    assert expected_yt_cid in calls2[0]

    # Case 3: Fetcher trả None khi có slide -> lùi an toàn về slide không crash
    w3, v3, _ = _quiz_llms("c-slide-2")
    uc3 = GenerateMicroQuizUseCase(
        metadata_store=store,
        llm_client=w3,
        llm_provider="gemini",
        verifier=LlmRole(client=v3, provider="deepseek"),
        transcript_fetcher=lambda *a, **k: None,
    )
    res3 = uc3.execute(
        GenerateMicroQuizRequest(
            course_id="c1",
            micro_content_id="mc-yt-fallback",
            topic_title="Deadlock Fallback",
            document_id="doc-os",
            page_from=2,
            page_to=2,
            count=1,
            question_types=("MCQ_SINGLE",),
            youtube_video_id="yt000",
        )
    )
    assert res3.is_ok()


def test_micro_quiz_request_parses_youtube_scope_fields():
    job = ContentGenerationJob(
        request_id="req-1",
        course_id="course-1",
        content_type="micro_quiz",
        scope={
            "micro_content_id": "mc-yt",
            "topic_title": "Coffman",
            "youtube_video_id": "abcXYZ12345",
            "youtube_start_sec": 120,
            "youtube_end_sec": 300,
        },
    )
    req = _micro_quiz_request(job)
    assert req.youtube_video_id == "abcXYZ12345"
    assert req.youtube_start_sec == 120
    assert req.youtube_end_sec == 300
