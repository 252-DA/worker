"""
Ngữ cảnh nguồn theo Learning Outcome, dùng chung cho sinh quiz và sinh card.

Hai use case cùng chọn LO từ một target (lo/chapter/assessment) và cùng lấy
đoạn nguồn cho LO đó. Luật "module theo chương chỉ được dùng slide của chương
đã chọn" phải giống hệt nhau ở cả hai, nên nó nằm ở đây một lần.
"""
from dataclasses import dataclass, field
from typing import Protocol

from document_chunk.domain.exceptions import ProcessingError
from document_chunk.domain.ports.metadata_store import (
    IMetadataStore,
    StoredCourse,
    StoredLearningOutcome,
)
from document_chunk.shared.logger import get_logger
from document_chunk.shared.result import Err, Ok, Result

logger = get_logger(__name__)


class QuizContextClient(Protocol):
    def retrieve_quiz_context(
        self,
        course_id: str,
        lo_code: str,
        query: str | None = None,
        bloom_level: str | None = None,
        assessment_style: str = "quiz",
        top_k: int = 5,
        source_document_ids: list[str] | None = None,
    ):
        ...


@dataclass(frozen=True)
class LoTarget:
    course: StoredCourse
    lo: StoredLearningOutcome


# Số đoạn nguồn theo số câu yêu cầu: 5 đoạn cho tới 5 câu, tối đa 10.
MIN_CONTEXT_CHUNKS = 5
MAX_CONTEXT_CHUNKS = 10
_LOCAL_CHUNK_CHARS = 1200


def context_top_k(count: int) -> int:
    return max(MIN_CONTEXT_CHUNKS, min(MAX_CONTEXT_CHUNKS, int(count or 0)))


@dataclass(frozen=True)
class LoContext:
    """Đoạn nguồn đã đánh số cho prompt, kèm text gốc theo chunk id để kiểm câu trích."""

    parts: list[str]
    chunk_ids: list[str]
    document_id: str | None
    texts: dict[str, str] = field(default_factory=dict)
    pages: dict[str, int | None] = field(default_factory=dict)
    via: str = "local"

    def as_tuple(self) -> tuple[list[str], list[str], str | None]:
        return self.parts, self.chunk_ids, self.document_id


class LoContextLoader:
    def __init__(
        self,
        metadata_store: IMetadataStore,
        context_client: QuizContextClient | None = None,
        fallback_to_local_context: bool = True,
        max_context_chars: int = 6000,
        log_prefix: str = "lo_context",
    ) -> None:
        self._metadata_store = metadata_store
        self._context_client = context_client
        self._fallback_to_local_context = fallback_to_local_context
        self._max_context_chars = max_context_chars
        self._log_prefix = log_prefix

    def resolve_lo_ids(
        self,
        course_id: str,
        target_kind: str,
        target_code: str,
    ) -> Result[list[str], Exception]:
        kind = target_kind
        code = target_code

        if kind == "lo":
            full_code = code if code.startswith("L.O.") else f"L.O.{code}"
            curriculum_result = self._metadata_store.get_curriculum(course_id)
            if curriculum_result.is_err():
                return Err(curriculum_result.error)
            curriculum = curriculum_result.unwrap()
            if curriculum is None:
                return Ok([])
            _, _, learning_outcomes, _ = curriculum
            matching = [
                lo.lo_id
                for lo in learning_outcomes
                if lo.code == full_code or lo.lo_id == code
            ]
            return Ok(matching)

        if kind == "chapter":
            result = self._metadata_store.list_los_by_chapter(course_id, code)
            if result.is_err():
                return Err(result.error)
            return Ok([lo.lo_id for lo in result.unwrap()])

        if kind == "assessment":
            result = self._metadata_store.list_los_by_assessment(course_id, code)
            if result.is_err():
                return Err(result.error)
            return Ok([lo.lo_id for lo in result.unwrap()])

        return Err(ProcessingError(f"Unknown target_kind: {kind!r}"))

    def resolve_target(
        self,
        course_id: str,
        target_kind: str,
        target_code: str,
    ) -> Result[LoTarget, Exception]:
        """LO đầu tiên của target, kèm khoá học của nó."""
        lo_ids = self.resolve_lo_ids(course_id, target_kind, target_code)
        if lo_ids.is_err():
            return Err(lo_ids.error)
        if not lo_ids.unwrap():
            return Err(ProcessingError(
                f"No LOs found for {target_kind}={target_code} in course {course_id}"
            ))
        primary_lo_id = lo_ids.unwrap()[0]

        curriculum_result = self._metadata_store.get_curriculum(course_id)
        if curriculum_result.is_err():
            return Err(curriculum_result.error)
        curriculum = curriculum_result.unwrap()
        if curriculum is None:
            return Err(ProcessingError(f"No curriculum for course {course_id}"))

        course, _, learning_outcomes, _ = curriculum
        lo = next((lo for lo in learning_outcomes if lo.lo_id == primary_lo_id), None)
        if lo is None:
            return Err(ProcessingError(f"LO {primary_lo_id} not found in curriculum"))
        return Ok(LoTarget(course=course, lo=lo))

    def load(
        self,
        *,
        course_id: str,
        lo_id: str,
        lo_code: str,
        lo_statement: str,
        bloom: str | None,
        style: str,
        source_document_ids: list[str] | None,
        top_k: int = MIN_CONTEXT_CHUNKS,
    ) -> Result[tuple[list[str], list[str], str | None], Exception]:
        """(đoạn nguồn đã đánh số, chunk_id tương ứng, document_id đầu tiên)."""
        result = self.load_context(
            course_id=course_id,
            lo_id=lo_id,
            lo_code=lo_code,
            lo_statement=lo_statement,
            bloom=bloom,
            style=style,
            source_document_ids=source_document_ids,
            top_k=top_k,
        )
        if result.is_err():
            return Err(result.error)
        return Ok(result.unwrap().as_tuple())

    def load_context(
        self,
        *,
        course_id: str,
        lo_id: str,
        lo_code: str,
        lo_statement: str,
        bloom: str | None,
        style: str,
        source_document_ids: list[str] | None,
        top_k: int = MIN_CONTEXT_CHUNKS,
        retrieval_hint: str | None = None,
    ) -> Result[LoContext, Exception]:
        """
        Luôn hỏi MCP trước, kể cả khi giảng viên chọn tài liệu: MCP lọc đoạn của
        LO theo đúng các tài liệu đó rồi xếp theo ngữ nghĩa. Trước đây có danh
        sách tài liệu là đi thẳng đường tại chỗ (5 đoạn đầu theo confidence,
        không xếp theo mức liên quan) — đúng hai lối sinh giảng viên dùng nhiều
        nhất. Đường tại chỗ chỉ còn là dự phòng khi MCP lỗi, và vẫn không bao giờ
        lấy đoạn ngoài các tài liệu đã chọn.
        """
        if self._context_client is not None:
            query = lo_statement
            if retrieval_hint:
                # Gợi ý cho tìm kiếm theo mức Bloom (ví dụ mức Vận dụng tìm đoạn
                # có quy trình/ví dụ), để các ô khác mức của cùng LO không nhận
                # đúng cùng một bộ đoạn.
                query = f"{lo_statement} ({retrieval_hint})"
            try:
                context = self._context_client.retrieve_quiz_context(
                    course_id=course_id,
                    lo_code=lo_code,
                    query=query,
                    bloom_level=bloom,
                    assessment_style=style,
                    top_k=top_k,
                    source_document_ids=(
                        [str(v) for v in source_document_ids]
                        if source_document_ids is not None
                        else None
                    ),
                )
                bundle = self._bundle(
                    (
                        (chunk.chunk_id, chunk.document_id, chunk.page_number, chunk.content)
                        for chunk in context.chunks
                    ),
                    top_k=top_k,
                    via="mcp",
                )
                if bundle.parts:
                    logger.info(
                        f"{self._log_prefix}.context.mcp",
                        lo_id=lo_id,
                        chunks=len(bundle.parts),
                        scoped=source_document_ids is not None,
                    )
                    return Ok(bundle)
            except Exception as exc:
                if not self._fallback_to_local_context:
                    return Err(
                        ProcessingError(
                            "MCP quiz-context retrieval failed",
                            cause=exc,
                        )
                    )
                logger.warning(
                    f"{self._log_prefix}.context.mcp_failed",
                    lo_id=lo_id,
                    error=str(exc),
                )

        chunks_result = self._metadata_store.list_chunks_for_lo(lo_id)
        if chunks_result.is_err():
            return Err(chunks_result.error)

        candidates = chunks_result.unwrap()
        if source_document_ids is not None:
            # psycopg returns UUID objects even though the metadata port types
            # IDs as strings. Normalize before comparing with JSON job IDs.
            allowed_documents = {str(value) for value in source_document_ids}
            candidates = [c for c in candidates if str(c.document_id) in allowed_documents]
        return Ok(self._bundle(
            (
                (str(c.chunk_id), str(c.document_id), c.page_number, c.content_text)
                for c in candidates
            ),
            top_k=top_k,
            via="local",
            clip=_LOCAL_CHUNK_CHARS,
        ))

    def _bundle(self, rows, *, top_k: int, via: str, clip: int | None = None) -> LoContext:
        parts: list[str] = []
        chunk_ids: list[str] = []
        texts: dict[str, str] = {}
        pages: dict[str, int | None] = {}
        document_id: str | None = None
        total_chars = 0
        for chunk_id, doc_id, page, content in rows:
            text = (content or "").strip()
            if not text:
                continue
            shown = text[:clip] if clip else text
            snippet = (
                f"[{len(parts) + 1}] (chunk_id={chunk_id}, page={page or 'n/a'})\n{shown}"
            )
            if parts and total_chars + len(snippet) > self._max_context_chars:
                break
            parts.append(snippet)
            chunk_ids.append(str(chunk_id))
            texts[str(chunk_id)] = shown
            pages[str(chunk_id)] = page
            document_id = document_id or (str(doc_id) if doc_id else None)
            total_chars += len(snippet)
            if len(parts) >= top_k:
                break
        return LoContext(
            parts=parts,
            chunk_ids=chunk_ids,
            document_id=document_id,
            texts=texts,
            pages=pages,
            via=via,
        )


__all__ = [
    "LoContext",
    "LoContextLoader",
    "LoTarget",
    "QuizContextClient",
    "context_top_k",
]
