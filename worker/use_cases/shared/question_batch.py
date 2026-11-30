"""
Đọc một mẻ câu hỏi model trả về và kiểm schema TỪNG câu (mục 2.2).

Trước đây cả mẻ được kiểm bằng một schema: một câu sai dạng (ví dụ chỉ có 3
phương án) làm hỏng cả mẻ, buộc phải gọi sửa JSON cho cả mẻ, và nếu lần sửa
vẫn sai thì mất luôn những câu tốt. Giờ câu sai dạng bị loại riêng với lý do
``schema: ...``; chỉ gọi sửa JSON khi không đọc được JSON, hoặc không còn câu
nào hợp lệ.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field, ValidationError

from document_chunk.application.services.structured_output import (
    extract_json_block,
    generate_structured_payload,
)
from document_chunk.domain.exceptions import ProcessingError
from document_chunk.domain.ports.llm_client import ILLMClient, LLMUsage
from document_chunk.shared.result import Err, Ok, Result

from worker.use_cases.shared.quiz_schema import CurriculumQuizPayload, QuestionBase

Q = TypeVar("Q", bound=QuestionBase)

_MAX_SCHEMA_REASON_CHARS = 200
_REPAIR_SYSTEM = "You repair model outputs so they match a JSON schema. Return strict JSON only."


class _RawBatch(BaseModel):
    questions: list[dict[str, Any]] = Field(min_length=1)


@dataclass(frozen=True)
class QuestionBatch(Generic[Q]):
    questions: list[Q]
    schema_rejects: list[str] = field(default_factory=list)


def _schema_reason(exc: ValidationError) -> str:
    first = exc.errors()[0] if exc.errors() else {}
    loc = ".".join(str(p) for p in first.get("loc", ())) or "item"
    text = f"schema: {loc}: {first.get('msg', 'invalid')}"
    return text[:_MAX_SCHEMA_REASON_CHARS]


def validate_items(
    raw_items: list[dict[str, Any]], question_model: type[Q]
) -> QuestionBatch[Q]:
    questions: list[Q] = []
    rejects: list[str] = []
    for raw in raw_items:
        try:
            questions.append(question_model.model_validate(raw))
        except ValidationError as exc:
            rejects.append(_schema_reason(exc))
    return QuestionBatch(questions=questions, schema_rejects=rejects)


def _repair_prompt(raw_items: list[dict[str, Any]], question_model: type[Q], schema_name: str) -> str:
    schema = json.dumps(
        CurriculumQuizPayload[question_model].model_json_schema(),  # type: ignore[valid-type]
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        f"None of the questions below match the target schema ({schema_name}). Fix each "
        "question so it matches, keeping its content. Return strict JSON only.\n"
        f"Target schema: {schema}\n\n"
        + json.dumps({"questions": raw_items}, ensure_ascii=False)
    )


def generate_question_batch(
    *,
    llm_client: ILLMClient,
    prompt: str,
    system: str | None,
    question_model: type[Q],
    schema_name: str,
    on_usage: Callable[[LLMUsage], None] | None = None,
) -> Result[QuestionBatch[Q], Exception]:
    """
    Một lần gọi model; sửa JSON tối đa một lần (khi không đọc được JSON, hoặc
    khi không còn câu nào hợp lệ).
    """
    raw = generate_structured_payload(
        llm_client=llm_client,
        prompt=prompt,
        system=system,
        schema_model=_RawBatch,
        repair_schema_name=f"{schema_name} batch",
        on_usage=on_usage,
    )
    if raw.is_err():
        return Err(raw.error)
    raw_items = raw.unwrap().questions
    batch = validate_items(raw_items, question_model)
    if batch.questions:
        return Ok(batch)

    repaired = llm_client.generate_with_usage(
        _repair_prompt(raw_items, question_model, schema_name), system=_REPAIR_SYSTEM
    )
    if repaired.is_err():
        return Err(repaired.error)
    text, usage = repaired.unwrap()
    if on_usage is not None:
        on_usage(usage)
    try:
        items = _RawBatch.model_validate(json.loads(extract_json_block(text))).questions
    except (json.JSONDecodeError, ValidationError) as exc:
        return Err(ProcessingError(f"LLM returned no valid {schema_name} after one repair", cause=exc))
    fixed = validate_items(items, question_model)
    if not fixed.questions:
        return Err(ProcessingError(
            f"LLM returned no valid {schema_name} after one repair: "
            + "; ".join(fixed.schema_rejects[:3])
        ))
    return Ok(fixed)


__all__ = ["QuestionBatch", "generate_question_batch", "validate_items"]
