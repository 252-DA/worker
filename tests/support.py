"""Test double dùng chung."""
from document_chunk.domain.ports.llm_client import LLMUsage
from document_chunk.shared.result import Ok


def as_llm_client(mock):
    """
    Cho một MagicMock hành xử đúng như ``ILLMClient``.

    Chỗ gọi nào cần token sẽ dùng ``generate_with_usage``; test chỉ stub
    ``generate`` nên cần nối hai đường lại, nếu không mock trả về MagicMock và
    lỗi chỉ hiện ra ở tận chỗ giải nén tuple. Usage để rỗng: test double không
    có số liệu thật, và 0 token nghĩa là "không đo được", không phải "miễn phí".
    """
    def _with_usage(prompt, system=None):
        result = mock.generate(prompt, system=system)
        if result.is_err():
            return result
        return Ok((result.unwrap(), LLMUsage()))

    mock.generate_with_usage.side_effect = _with_usage
    return mock


class RecordingResultPublisher:
    """
    Thay ``WorkerResultPublisher`` trong test use case/runner: kiểm envelope
    đúng như bản thật (kind, result_id, payload JSON) rồi ghi lại thay vì gửi
    Redis. ``fail_with`` giả Redis không nhận để thử đường job gốc phải retry.
    """

    def __init__(self, fail_with: Exception | None = None) -> None:
        self.envelopes: list[dict] = []
        self.fail_with = fail_with

    def publish_sync(self, kind, payload, *, result_id, source_event_id=None, occurred_at=None) -> str:
        from worker.adapters.result_publisher import build_envelope

        envelope = build_envelope(
            kind, payload, result_id=result_id,
            source_event_id=source_event_id, occurred_at=occurred_at,
        )
        if self.fail_with is not None:
            raise self.fail_with
        self.envelopes.append(envelope)
        return result_id

    async def publish(self, kind, payload, *, result_id, source_event_id=None, occurred_at=None) -> str:
        return self.publish_sync(
            kind, payload, result_id=result_id,
            source_event_id=source_event_id, occurred_at=occurred_at,
        )

    def close(self) -> None:
        pass


# Tên hàm ghi của IMetadataStore. ``record_llm_usage`` cố ý không nằm trong đây:
# llm_usage_logs là bảng AI của worker.
_WRITER_PREFIXES = ("update_", "persist_", "upsert_", "save_", "mark_", "release_", "delete", "set_", "soft_delete")


def assert_store_made_no_writes(store) -> None:
    """
    Store (MagicMock) không nhận lời gọi ghi nào.

    Bền hơn ``assert_not_called`` trên từng tên hàm: hàm ghi bị xoá hay đổi tên
    thì kiểm tra theo tên cũ trở thành vô nghĩa, còn kiểm tra theo tiền tố thì
    vẫn bắt được một lời gọi ghi mới.
    """
    writes = [name for name, _args, _kwargs in store.method_calls if name.startswith(_WRITER_PREFIXES)]
    assert writes == [], f"use case gọi hàm ghi của store: {writes}"


# ---------------------------------------------------------------------------
# LLM giả cho luồng sinh quiz: trả lời theo loại prompt (nhận ra qua system prompt)
# ---------------------------------------------------------------------------

import json as _json
import re as _re
from unittest.mock import MagicMock as _MagicMock

from document_chunk.shared.result import Err as _Err

_SOLVE_BLOCK = _re.compile(r"^\[(\d+)\] \(([^)]*)\)\n(.*?)(?=^\[\d+\] \(|\n\nAnswer every question)", _re.M | _re.S)
_OPTION = _re.compile(r"^([A-F])\. (.*)$")
_REVIEW_STEM = _re.compile(r"^\[(\d+)\] (?:Question|Statement|Sentence): (.*)$", _re.M)

KIND_GENERATE = "generate"
KIND_REGENERATE = "regenerate"
KIND_SOLVE = "solve"
KIND_REVIEW = "review"
KIND_MICRO_VERIFY = "micro_verify"
KIND_REPAIR = "repair"


def prompt_kind(system: str | None) -> str:
    s = system or ""
    if "taking a quiz" in s:
        return KIND_SOLVE
    if "strict reviewer of university assessment items" in s:
        return KIND_REVIEW
    if "fact-checking verifier" in s:
        return KIND_MICRO_VERIFY
    if "fixing one rejected" in s:
        return KIND_REGENERATE
    if "repair" in s.lower():
        return KIND_REPAIR
    return KIND_GENERATE


def _key_texts(item: dict) -> list[str]:
    if "correct_index" in item:
        return [item["choices"][item["correct_index"]]]
    if "correct_indices" in item:
        return [item["choices"][i] for i in item["correct_indices"]]
    if "is_true" in item:
        return ["Đúng" if item["is_true"] else "Sai"]
    if "accepted_answers" in item:
        return [item["accepted_answers"][0]]
    return []


def _as_result(value):
    if hasattr(value, "is_err"):
        return value
    if isinstance(value, Exception):
        return _Err(value)
    if isinstance(value, (dict, list)):
        return Ok(_json.dumps(value, ensure_ascii=False))
    return Ok(value)


class QuizLlm:
    """
    ``ILLMClient`` giả cho quiz. ``batches``/``rewrites`` được trả lần lượt cho
    prompt sinh/sửa (dict hoặc chuỗi JSON); hết kịch bản thì trả lỗi. Giám khảo
    mặc định tự giải ĐÚNG theo đáp án của các câu đã phát ra và chấm mọi câu
    ``supported``. Truyền ``review``/``solve``/``micro_verdict`` (hàm nhận
    (stem, prompt) hoặc prompt) để đổi hành vi; trả Exception để giả lỗi.
    """

    def __init__(self, *, model_id="writer-model", batches=(), rewrites=(), review=None,
                 solve=None, micro_verdict=None, usage=None):
        self.mock = as_llm_client(_MagicMock())
        if usage:
            # Token theo loại lời gọi: {"generate": LLMUsage(...), ...}.
            def _with_usage(prompt, system=None):
                result = self.mock.generate(prompt, system=system)
                if result.is_err():
                    return result
                return Ok((result.unwrap(), usage.get(prompt_kind(system), LLMUsage())))

            self.mock.generate_with_usage.side_effect = _with_usage
        self.mock.model_id = model_id
        self.batches = list(batches)
        self.rewrites = list(rewrites)
        self.review = review
        self.solve = solve
        self.micro_verdict = micro_verdict
        self.keys: dict[str, list[str]] = {}
        self.calls: list[str] = []
        self.prompts: list[tuple[str, str]] = []
        self.mock.generate.side_effect = self._route

    def _remember(self, payload):
        data = _json.loads(payload) if isinstance(payload, str) else payload
        items = data.get("questions", [data]) if isinstance(data, dict) else []
        for item in items:
            if isinstance(item, dict) and "question" in item:
                self.keys[item["question"].strip()] = _key_texts(item)

    def _route(self, prompt, system=None):
        kind = prompt_kind(system)
        self.calls.append(kind)
        self.prompts.append((kind, prompt))
        if kind == KIND_GENERATE:
            if not self.batches:
                return _Err(RuntimeError("no generation batch scripted"))
            value = self.batches.pop(0)
            if not isinstance(value, Exception) and not hasattr(value, "is_err"):
                self._remember(value)
            return _as_result(value)
        if kind == KIND_REGENERATE:
            if not self.rewrites:
                return _Err(RuntimeError("no rewrite scripted"))
            value = self.rewrites.pop(0)
            if not isinstance(value, Exception) and not hasattr(value, "is_err"):
                self._remember(value)
            return _as_result(value)
        if kind == KIND_SOLVE:
            if callable(self.solve):
                return _as_result(self.solve(prompt))
            return Ok(self._solve_by_key(prompt))
        if kind == KIND_REVIEW:
            return _as_result(self._review(prompt))
        if kind == KIND_MICRO_VERIFY:
            return _as_result(self._micro(prompt))
        return _Err(RuntimeError("repair not scripted"))

    def _solve_by_key(self, prompt):
        answers = []
        for match in _SOLVE_BLOCK.finditer(prompt):
            idx, mode, body = int(match.group(1)), match.group(2), match.group(3)
            lines = [l for l in body.strip().split("\n")]
            options = [(m.group(1), m.group(2)) for m in map(_OPTION.match, lines) if m]
            stem = "\n".join(l for l in lines if not _OPTION.match(l)).strip()
            key = self.keys.get(stem, [])
            if mode.startswith("fill"):
                selected = key[:1]
            else:
                selected = [letter for letter, text in options if text in key]
            answers.append({"question_index": idx, "selected": selected, "defensible": selected,
                            "insufficient_source": False, "reason": "giải theo nguồn"})
        return _json.dumps({"answers": answers}, ensure_ascii=False)

    def _review(self, prompt):
        reviews = []
        items = prompt.split("For each item answer:")[0]
        for match in _REVIEW_STEM.finditer(items):
            idx, stem = int(match.group(1)), match.group(2).strip()
            entry = {"question_index": idx, "verdict": "supported", "reason": "ok",
                     "lo_aligned": True, "lo_reason": "", "assessed_bloom": None,
                     "bloom_reason": "", "distractors": [], "accept_alternative": False}
            if callable(self.review):
                override = self.review(stem, prompt)
                if isinstance(override, Exception) or hasattr(override, "is_err"):
                    return override
                entry.update(override or {})
            reviews.append(entry)
        return _json.dumps({"reviews": reviews}, ensure_ascii=False)

    def _micro(self, prompt):
        verdicts = []
        for match in _REVIEW_STEM.finditer(prompt):
            idx, stem = int(match.group(1)), match.group(2).strip()
            verdict = {"question_index": idx, "verdict": "supported", "reason": "ok"}
            if callable(self.micro_verdict):
                override = self.micro_verdict(stem, prompt)
                if isinstance(override, Exception) or hasattr(override, "is_err"):
                    return override
                verdict.update(override or {})
            verdicts.append(verdict)
        return _json.dumps({"verdicts": verdicts}, ensure_ascii=False)


def mcq(question, choices, correct_index=0, quote="", **extra):
    """Một câu MCQ_SINGLE như model trả về (kèm câu trích nếu có)."""
    item = {"question": question, "choices": list(choices), "correct_index": correct_index,
            "explanation": extra.pop("explanation", "Giải thích."), "difficulty": extra.pop("difficulty", "easy"),
            "lo_alignment_rationale": extra.pop("lo_alignment_rationale", "Bám LO."),
            "evidence_quote": quote}
    item.update(extra)
    return item
