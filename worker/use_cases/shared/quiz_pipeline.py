"""
Một lần sinh quiz: sinh mẻ → bỏ câu trùng ý → kiểm và sửa → sinh bù một lần.

Dùng chung cho quiz theo LO và quiz micro-content; phần khác nhau (prompt,
giám khảo) đi vào qua hai hàm ``generate`` và ``refine``.

Sinh bù (mục 2.3): câu bị loại ở bước kiểm trước đây không có câu thay, và
model trả thiếu câu cũng không được bù — giảng viên xin 10 câu có thể chỉ nhận
7 mà không biết vì sao. Giờ nếu còn thiếu thì sinh thêm đúng số câu thiếu, MỘT
lần, kèm danh sách câu đã giữ để model không hỏi lại; câu bù đi qua đúng vòng
kiểm như câu gốc. Vẫn thiếu thì trả ít câu hơn, lý do nằm trong ``rejected``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from document_chunk.shared.logger import get_logger
from document_chunk.shared.result import Err, Ok, Result

from worker.use_cases.shared.generated_content import RejectedDraft
from worker.use_cases.shared.question_batch import QuestionBatch
from worker.use_cases.shared.quiz_rules import near_duplicates
from worker.use_cases.shared.quiz_schema import QuestionBase
from worker.use_cases.shared.verification import Kept, RefineResult

logger = get_logger(__name__)

Q = TypeVar("Q", bound=QuestionBase)

# (số câu cần, lời các câu đã giữ) → mẻ câu đã kiểm schema từng câu.
Generate = Callable[[int, list[str]], Result[QuestionBatch[Q], Exception]]
Refine = Callable[[list[Q]], RefineResult[Q]]


@dataclass(frozen=True)
class PipelineResult(Generic[Q]):
    kept: list[Kept[Q]]
    rejected: list[RejectedDraft] = field(default_factory=list)
    topup_requested: int = 0
    judge_failed: bool = False


def _drop_duplicates(
    questions: list[Q], existing: list[str], rejected: list[RejectedDraft]
) -> list[Q]:
    dupes = near_duplicates([q.question for q in questions], existing)
    for reason in dupes.values():
        rejected.append(RejectedDraft(reason=reason))
    return [q for i, q in enumerate(questions) if i not in dupes]


def _absorb(result: RefineResult[Q], kept: list[Kept[Q]], rejected: list[RejectedDraft]) -> None:
    kept.extend(result.kept)
    rejected.extend(
        RejectedDraft(reason=r.reason, regeneration_attempts=r.regeneration_attempts)
        for r in result.rejected
    )


def run_quiz_pipeline(
    *,
    count: int,
    generate: Generate[Q],
    refine: Refine[Q],
    log_prefix: str,
    trace_id: str | None = None,
) -> Result[PipelineResult[Q], Exception]:
    rejected: list[RejectedDraft] = []
    kept: list[Kept[Q]] = []

    first = generate(count, [])
    if first.is_err():
        return Err(first.error)
    batch = first.unwrap()
    rejected.extend(RejectedDraft(reason=r) for r in batch.schema_rejects)
    drafts = _drop_duplicates(batch.questions[:count], [], rejected)
    refined = refine(drafts) if drafts else RefineResult(kept=[], rejected=[])
    _absorb(refined, kept, rejected)
    judge_failed = refined.judge_failed

    shortfall = count - len(kept)
    topup = 0
    if shortfall > 0:
        topup = shortfall
        logger.info(f"{log_prefix}.topup", trace_id=trace_id, missing=shortfall)
        second = generate(shortfall, [k.item.question for k in kept])
        if second.is_err():
            # Mẻ bù hỏng không làm mất câu đã giữ.
            logger.warning(f"{log_prefix}.topup_failed", trace_id=trace_id, error=str(second.error))
        else:
            extra = second.unwrap()
            rejected.extend(RejectedDraft(reason=r) for r in extra.schema_rejects)
            more = _drop_duplicates(
                extra.questions[:shortfall], [k.item.question for k in kept], rejected
            )
            if more:
                refined_more = refine(more)
                _absorb(refined_more, kept, rejected)
                judge_failed = judge_failed or refined_more.judge_failed

    return Ok(PipelineResult(
        kept=kept, rejected=rejected, topup_requested=topup, judge_failed=judge_failed
    ))


__all__ = ["Generate", "PipelineResult", "Refine", "run_quiz_pipeline"]
