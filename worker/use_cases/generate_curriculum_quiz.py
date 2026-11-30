"""
GenerateCurriculumQuizUseCase — generate quiz items aligned to a specific LO/chapter/assessment.

Sibling to RunEnrichmentUseCase (course-scoped, not document-scoped).
Used by the queued content-generation worker and the legacy synchronous adapter.

Use case chỉ TÍNH: trả về các câu đã kiểm chứng kèm hồ sơ; runner gửi chúng về
core-api (CONTENT_GENERATION_RESULT) và core-api ghi quiz_items.
"""
import time
import uuid
from dataclasses import dataclass
from pydantic import BaseModel

from document_chunk.application.dto.generation_dto import GenerateCurriculumQuizRequest
from document_chunk.application.services.answer_layout import balanced_positions
from document_chunk.application.services.structured_output import generate_structured_payload
from document_chunk.domain.bloom import bloom_to_level, bloom_to_name
from document_chunk.domain.exceptions import ProcessingError
from document_chunk.domain.ports.llm_client import ILLMClient, LLMUsage
from document_chunk.domain.ports.metadata_store import IMetadataStore
from document_chunk.shared.logger import get_logger
from document_chunk.shared.result import Err, Ok, Result

from worker.prompts import curriculum_quiz as prompts
from worker.prompts._common import Prompt, lo_line
from worker.prompts.bloom_guide import bloom_guide
from worker.use_cases.shared.generated_content import GeneratedQuizItem, RejectedDraft
from worker.use_cases.shared.llm_role import LlmRole
from worker.use_cases.shared.lo_context import (
    LoContext,
    LoContextLoader,
    QuizContextClient,
    context_top_k,
)
from worker.use_cases.shared.question_batch import QuestionBatch, generate_question_batch
from worker.use_cases.shared.quiz_items import distractor_rationales, quote_sources
from worker.use_cases.shared.quiz_judge import TwoPassJudge, judge_warnings
from worker.use_cases.shared.quiz_pipeline import run_quiz_pipeline
from worker.use_cases.shared.quiz_rules import warning_findings, with_rule_checks
from worker.use_cases.shared.quiz_schema import (
    QUESTION_MODELS,
    QuestionBase,
    answer_key_problem,
    answer_layout,
)
from worker.use_cases.shared.verification import (
    TWO_PASS_CRITERION,
    Kept,
    RefineResult,
    verify_and_refine,
)

logger = get_logger(__name__)

# Namespace cố định để quiz_id tất định theo (LO, nội dung câu hỏi): worker retry
# sau khi đã lưu sẽ upsert đè lên chính dòng cũ thay vì sinh thêm một bộ trùng.
_QUIZ_ID_NAMESPACE = uuid.UUID("6f9b5f1e-3a4d-5c7b-8e2f-1d0a9c8b7e64")

# llm_usage_logs.status CHECK chỉ nhận ba giá trị này, phân biệt hoa thường.
_USAGE_OK = "OK"
_USAGE_ERROR = "ERROR"


class _UsageAccumulator:
    """Cộng dồn token của mọi lần gọi trong một bước (kể cả lần sửa JSON)."""

    def __init__(self) -> None:
        self.total = LLMUsage()

    def __call__(self, usage: LLMUsage) -> None:
        self.total = self.total + usage


@dataclass(frozen=True)
class GenerateCurriculumQuizResponse:
    """
    Kết quả một lần sinh: câu đã qua vòng kiểm chứng, chưa ghi đâu cả.

    ``rejected`` là câu bị loại (sai schema, trùng ý, luật/giám khảo loại sau
    lượt sửa cuối, hoặc đáp án sai dạng): không gửi đi để lưu, nhưng được đếm
    trong kết quả.
    """

    course_id: str
    lo_id: str
    bloom_level: int | None = None
    items: tuple[GeneratedQuizItem, ...] = ()
    rejected: tuple[RejectedDraft, ...] = ()

    @property
    def quiz_count(self) -> int:
        return len(self.items)

    @property
    def question_ids(self) -> list[str]:
        return [item.question_id for item in self.items]


# ---------------------------------------------------------------------------
# Use case
# ---------------------------------------------------------------------------

class GenerateCurriculumQuizUseCase:
    def __init__(
        self,
        metadata_store: IMetadataStore,
        llm_client: ILLMClient,
        max_context_chars: int = 8000,
        context_client: QuizContextClient | None = None,
        fallback_to_local_context: bool = True,
        llm_provider: str = "unknown",
        llm_profile: str | None = None,
        verifier: LlmRole | None = None,
        max_verification_retries: int = 2,
        regenerator: LlmRole | None = None,
    ) -> None:
        self._metadata_store = metadata_store
        self._context = LoContextLoader(
            metadata_store=metadata_store,
            context_client=context_client,
            fallback_to_local_context=fallback_to_local_context,
            max_context_chars=max_context_chars,
            log_prefix="generate_curriculum_quiz",
        )
        self._max_verification_retries = max_verification_retries
        # Ba vai: viết câu, chấm, sửa câu bị loại. Không truyền thì judge và
        # người sửa đều là model viết, như trước đây.
        self._writer = LlmRole(client=llm_client, provider=llm_provider, profile=llm_profile)
        self._verifier = verifier or self._writer
        self._regenerator = regenerator or self._writer

    def execute(
        self, request: GenerateCurriculumQuizRequest
    ) -> Result[GenerateCurriculumQuizResponse, Exception]:
        trace_id = str(uuid.uuid4())
        question_type = request.question_type
        if question_type not in QUESTION_MODELS:
            return Err(ProcessingError(f"Unsupported question type: {question_type}"))
        question_model, schema_name = QUESTION_MODELS[question_type]

        # 1. Resolve LO ids from target
        lo_ids = self._resolve_lo_ids(request)
        if lo_ids.is_err():
            return Err(lo_ids.error)

        target_lo_ids = lo_ids.unwrap()
        if not target_lo_ids:
            return Err(ProcessingError(
                f"No LOs found for {request.target_kind}={request.target_code} "
                f"in course {request.course_id}"
            ))

        # Kết quả (contract succeededQuiz) mang đúng một lo_id: web và core-api
        # luôn gửi target_kind="lo", mỗi yêu cầu một LO. Target chương/bài kiểm
        # tra chỉ còn ở API cũ và lấy LO đầu tiên.
        primary_lo_id = target_lo_ids[0]

        # 2. Fetch curriculum context for the LO
        curriculum_result = self._metadata_store.get_curriculum(request.course_id)
        if curriculum_result.is_err():
            return Err(curriculum_result.error)

        curriculum_data = curriculum_result.unwrap()
        if curriculum_data is None:
            return Err(ProcessingError(f"No curriculum for course {request.course_id}"))

        stored_course, _, stored_los, _ = curriculum_data
        lo_obj = next((lo for lo in stored_los if lo.lo_id == primary_lo_id), None)
        if lo_obj is None:
            return Err(ProcessingError(f"LO {primary_lo_id} not found in curriculum"))

        # D4: bloom_level của LO là INT trong Postgres. Giữ hai dạng tách bạch:
        # tên cho prompt, số cho cột bloom_level.
        bloom_level = (
            bloom_to_level(request.bloom_level)
            or bloom_to_level(lo_obj.bloom_level)
        )
        bloom = bloom_to_name(bloom_level) or "understand"
        if bloom_level is None:
            bloom_level = bloom_to_level(bloom)
            logger.info(
                "generate_curriculum_quiz.bloom_defaulted",
                lo_id=primary_lo_id,
                reason="LO không có Bloom và request không chỉ định",
                bloom=bloom,
            )
        guide = bloom_guide(bloom)
        context_result = self._context.load_context(
            course_id=request.course_id,
            lo_id=primary_lo_id,
            lo_code=lo_obj.code,
            lo_statement=lo_obj.statement_vi,
            bloom=bloom,
            style=request.style,
            source_document_ids=request.source_document_ids,
            top_k=context_top_k(request.count),
            retrieval_hint=guide.retrieval_hint if guide else None,
        )
        if context_result.is_err():
            return Err(context_result.error)
        context = context_result.unwrap()
        if not context.parts or not context.chunk_ids or not context.document_id:
            return Err(
                ProcessingError(
                    f"No grounded source chunks available for learning outcome {primary_lo_id}"
                )
            )

        lo_text = lo_line(lo_obj.code, lo_obj.statement_vi, lo_obj.statement_en)

        # 3. Sinh → bỏ trùng → kiểm (luật, câu trích, giám khảo hai lượt) → sinh bù.
        def generate(count: int, existing: list[str]) -> Result[QuestionBatch, Exception]:
            prompt = prompts.generation(
                course_title=stored_course.title_vi,
                lo_code=lo_obj.code,
                lo_vi=lo_obj.statement_vi,
                lo_en=lo_obj.statement_en,
                bloom=bloom,
                count=count,
                context_parts=context.parts,
                question_type=question_type,
                existing_questions=existing,
            )
            started = time.monotonic()
            usage = _UsageAccumulator()
            result = generate_question_batch(
                llm_client=self._writer.client,
                prompt=prompt.user,
                system=prompt.system,
                question_model=question_model,
                schema_name=schema_name,
                on_usage=usage,
            )
            self._log_usage(
                role=self._writer,
                use_case=prompt.name,
                status=_USAGE_OK if result.is_ok() else _USAGE_ERROR,
                latency_ms=int((time.monotonic() - started) * 1000),
                trace_id=trace_id,
                course_id=request.course_id,
                usage=usage.total,
            )
            return result

        refine = self._refiner(
            context=context,
            lo_text=lo_text,
            bloom=bloom,
            bloom_level=bloom_level,
            trace_id=trace_id,
            course_id=request.course_id,
            question_type=question_type,
            schema=(question_model, schema_name),
        )
        pipeline_result = run_quiz_pipeline(
            count=request.count,
            generate=generate,
            refine=refine,
            log_prefix="generate_curriculum_quiz",
            trace_id=trace_id,
        )
        if pipeline_result.is_err():
            return Err(pipeline_result.error)
        pipeline = pipeline_result.unwrap()
        rejected = list(pipeline.rejected)
        if rejected:
            logger.warning(
                "generate_curriculum_quiz.rejected_not_persisted",
                trace_id=trace_id,
                lo_id=primary_lo_id,
                rejected=len(rejected),
                reasons=[r.reason for r in rejected][:3],
            )
        if not pipeline.kept:
            return Err(ProcessingError(
                f"Tất cả {len(rejected)} câu đều bị loại sau "
                f"{self._max_verification_retries} lượt sửa và một lần sinh bù; không "
                f"lưu câu nào cho {primary_lo_id}."
            ))

        # 4. Dựng quiz_items (lo_id + bloom_level) cho core-api ghi.
        items = self._build_items(
            kept=pipeline.kept[: request.count],
            context=context,
            lo_id=primary_lo_id,
            bloom_level=bloom_level,
            question_type=question_type,
            rejected=rejected,
            trace_id=trace_id,
        )
        if not items:
            return Err(ProcessingError(
                f"Không còn câu hợp lệ nào cho {primary_lo_id} "
                f"({len(rejected)} câu bị loại); không lưu câu nào."
            ))

        logger.info(
            "generate_curriculum_quiz.done",
            course_id=request.course_id,
            lo_id=primary_lo_id,
            count=len(items),
            rejected=len(rejected),
            topup=pipeline.topup_requested,
            context=context.via,
            verified=sum(1 for i in items if i.verification.status == "VERIFIED"),
        )
        return Ok(GenerateCurriculumQuizResponse(
            course_id=request.course_id,
            lo_id=primary_lo_id,
            bloom_level=bloom_level,
            items=tuple(items),
            rejected=tuple(rejected),
        ))

    def _build_items(
        self,
        *,
        kept: list[Kept[QuestionBase]],
        context: LoContext,
        lo_id: str,
        bloom_level: int | None,
        question_type: str,
        rejected: list[RejectedDraft],
        trace_id: str,
    ) -> list[GeneratedQuizItem]:
        items: list[GeneratedQuizItem] = []
        seen_ids: set[str] = set()
        targets = balanced_positions(len(kept), options=4, seed=lo_id)
        writer_model = self._writer.client.model_id
        judge_model = self._verifier.client.model_id
        regenerator_model = self._regenerator.client.model_id

        for idx, entry in enumerate(kept):
            q = entry.item
            # O3: id tất định theo (LO, nội dung câu hỏi). Kiểu khác MCQ_SINGLE
            # thêm kiểu vào khoá để không đè lên câu cùng lời của kiểu khác.
            key = q.question.strip()
            if question_type != "MCQ_SINGLE":
                key = f"{question_type}|{key}"
            qid = str(uuid.uuid5(_QUIZ_ID_NAMESPACE, f"{lo_id}|{key}"))
            if qid in seen_ids:
                logger.info("generate_curriculum_quiz.duplicate_question_dropped", question_id=qid)
                continue
            choices, correct_index, correct_answer = answer_layout(
                q, question_type, seed=qid, target_index=targets[idx]
            )
            if correct_answer is None and 0 <= correct_index < len(choices):
                correct_answer = choices[correct_index]
            problem = answer_key_problem(question_type, q.question, choices, correct_answer)
            if problem is not None:
                logger.warning(
                    "generate_curriculum_quiz.invalid_answer_key",
                    trace_id=trace_id,
                    question_id=qid,
                    problem=problem,
                )
                rejected.append(RejectedDraft(
                    reason=problem,
                    regeneration_attempts=entry.verification.regeneration_attempts,
                ))
                continue
            seen_ids.add(qid)
            source_ids, inferred, quote_evidence = quote_sources(
                q, chunk_ids=context.chunk_ids, texts=context.texts, pages=context.pages
            )
            warnings = [f.to_dict() for f in warning_findings(q, question_type)]
            warnings += judge_warnings(entry.verification.judge_details, bloom_level)
            items.append(GeneratedQuizItem(
                question_id=qid,
                question_type=question_type,
                question=q.question,
                choices=tuple(choices),
                correct_index=correct_index,
                correct_answer=correct_answer,
                explanation=q.explanation,
                bloom_level=bloom_level,
                source_chunk_ids=source_ids,
                model_id=writer_model,
                judge_model=judge_model,
                verification=entry.verification,
                difficulty=q.difficulty,
                regenerator_model=regenerator_model,
                lo_alignment_rationale=q.lo_alignment_rationale,
                source_ids_inferred=inferred,
                extra_evidence={
                    **quote_evidence,
                    "distractor_rationales": distractor_rationales(q),
                    "warnings": warnings,
                },
            ))
        return items

    def _load_context(
        self,
        request: GenerateCurriculumQuizRequest,
        primary_lo_id: str,
        lo_code: str,
        lo_statement: str,
        bloom: str,
    ) -> Result[tuple[list[str], list[str], str | None], Exception]:
        return self._context.load(
            course_id=request.course_id,
            lo_id=primary_lo_id,
            lo_code=lo_code,
            lo_statement=lo_statement,
            bloom=bloom,
            style=request.style,
            source_document_ids=request.source_document_ids,
            top_k=context_top_k(request.count),
        )

    def _resolve_lo_ids(
        self, request: GenerateCurriculumQuizRequest
    ) -> Result[list[str], Exception]:
        return self._context.resolve_lo_ids(
            request.course_id, request.target_kind, request.target_code
        )

    # ------------------------------------------------------------------
    # Kiểm chứng: luật bằng code + câu trích → giám khảo hai lượt → sửa
    # ------------------------------------------------------------------

    def _refiner(
        self,
        *,
        context: LoContext,
        lo_text: str,
        bloom: str,
        bloom_level: int | None,
        trace_id: str,
        course_id: str,
        question_type: str,
        schema: tuple[type[QuestionBase], str],
    ):
        """
        Hàm ``refine`` cho pipeline: luật bằng code và câu trích chạy trước vì
        miễn phí; câu qua được code mới tới giám khảo. Câu không đạt ở bước nào
        cũng vào vòng sửa có lý do, tối đa ``max_verification_retries`` lượt; hết
        lượt vẫn không đạt thì không lưu.

        Giám khảo lỗi (LLM/parse hỏng) thì không kết luận được: câu vẫn được giữ
        với trạng thái INCONCLUSIVE, người duyệt vẫn là cổng cuối.
        """
        llm_judge = TwoPassJudge(
            call_llm=lambda prompt, model, name: self._call_judge(
                prompt, model, name, trace_id=trace_id, course_id=course_id
            ),
            question_type=question_type,
            context_parts=context.parts,
            lo_text=lo_text,
            requested_bloom_level=bloom_level,
        )
        judge = with_rule_checks(llm_judge, question_type=question_type, chunk_texts=context.texts)

        def regenerate(original: QuestionBase, reason: str) -> QuestionBase | None:
            return self._run_regeneration(
                original=original,
                reason=reason,
                context_parts=context.parts,
                lo_text=lo_text,
                bloom=bloom,
                trace_id=trace_id,
                course_id=course_id,
                question_type=question_type,
                schema=schema,
            )

        def refine(questions: list[QuestionBase]) -> RefineResult[QuestionBase]:
            return verify_and_refine(
                questions,
                judge=judge,
                regenerate=regenerate,
                max_retries=self._max_verification_retries,
                on_exhausted=lambda still_failing: logger.warning(
                    "generate_curriculum_quiz.verify.exhausted",
                    trace_id=trace_id,
                    still_failing=still_failing,
                ),
                criterion=TWO_PASS_CRITERION,
            )

        return refine

    def _call_judge(
        self,
        prompt: Prompt,
        schema_model: type[BaseModel],
        schema_name: str,
        *,
        trace_id: str,
        course_id: str,
    ) -> BaseModel | None:
        started = time.monotonic()
        usage = _UsageAccumulator()
        result = generate_structured_payload(
            llm_client=self._verifier.client,
            prompt=prompt.user,
            system=prompt.system,
            schema_model=schema_model,
            repair_schema_name=schema_name,
            on_usage=usage,
        )
        self._log_usage(
            role=self._verifier,
            use_case=prompt.name,
            status=_USAGE_OK if result.is_ok() else _USAGE_ERROR,
            latency_ms=int((time.monotonic() - started) * 1000),
            trace_id=trace_id,
            course_id=course_id,
            usage=usage.total,
        )
        if result.is_err():
            logger.warning(
                "generate_curriculum_quiz.verify.failed",
                trace_id=trace_id,
                step=prompt.name,
                error=str(result.error),
            )
            return None
        return result.unwrap()

    def _run_regeneration(
        self,
        *,
        original: QuestionBase,
        reason: str,
        context_parts: list[str],
        lo_text: str,
        bloom: str,
        trace_id: str,
        course_id: str,
        question_type: str = "MCQ_SINGLE",
        schema: tuple[type[QuestionBase], str] = QUESTION_MODELS["MCQ_SINGLE"],
    ) -> QuestionBase | None:
        prompt = prompts.regeneration(
            context_parts, original, reason, question_type, lo_text=lo_text, bloom=bloom
        )
        schema_model, schema_name = schema
        started = time.monotonic()
        usage = _UsageAccumulator()
        result = generate_structured_payload(
            llm_client=self._regenerator.client,
            prompt=prompt.user,
            system=prompt.system,
            schema_model=schema_model,
            repair_schema_name=schema_name,
            on_usage=usage,
        )
        self._log_usage(
            role=self._regenerator,
            use_case=prompt.name,
            status=_USAGE_OK if result.is_ok() else _USAGE_ERROR,
            latency_ms=int((time.monotonic() - started) * 1000),
            trace_id=trace_id,
            course_id=course_id,
            usage=usage.total,
        )
        if result.is_err():
            logger.warning(
                "generate_curriculum_quiz.regenerate.failed",
                trace_id=trace_id,
                error=str(result.error),
            )
            return None
        return result.unwrap()

    def _log_usage(
        self,
        *,
        role: LlmRole,
        use_case: str,
        status: str,
        latency_ms: int,
        trace_id: str,
        course_id: str,
        usage: LLMUsage | None = None,
    ) -> None:
        """
        Ghi chi phí/độ trễ, không bao giờ chặn việc sinh quiz.

        ``status`` phải viết hoa: CHECK của `llm_usage_logs` chỉ nhận
        'OK' | 'RATE_LIMITED' | 'ERROR' và so sánh phân biệt hoa thường.
        """
        usage = usage or LLMUsage()
        result = self._metadata_store.record_llm_usage(
            provider=role.provider,
            model=role.client.model_id,
            use_case=use_case,
            status=status,
            course_id=course_id,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=latency_ms,
            trace_id=trace_id,
        )
        if result.is_err():
            logger.warning(
                "generate_curriculum_quiz.usage_log_failed",
                use_case=use_case,
                profile=role.profile,
                error=str(result.error),
            )

