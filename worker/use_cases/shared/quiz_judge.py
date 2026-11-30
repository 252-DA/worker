"""
Giám khảo hai lượt cho quiz theo LO (kế hoạch sửa luồng sinh câu, mục 3.4).

Lượt 1 — tự làm, không có đáp án. Câu MCQ_SINGLE / MCQ_MULTI / TRUE_FALSE được
giải hai lần với hai thứ tự phương án khác nhau (cả mẻ chung một lần gọi cho
mỗi thứ tự); FILL_BLANK giải một lần; SHORT_ANSWER bỏ qua. Bảng quyết định:

- nguồn không đủ                                  → ``not_enough_evidence``
- hai lần chọn khác nhau, hoặc ≥ 2 phương án bảo vệ được → ``ambiguous``
- cả hai lần cùng chọn một đáp án khác đáp án của câu   → ``key_mismatch``
- còn lại                                          → sang lượt 2

Cờ dựa trên danh sách phương án bảo vệ được, vì chạy thử 16/10 cho thấy
giám khảo không bao giờ tự nói "có nhiều đáp án đúng". Đổi thứ tự phương án
dựa trên Pezeshkpour & Hruschka (2024): LLM đổi lựa chọn theo thứ tự khi
phân vân giữa vài phương án.

Lượt 2 — chấm có đáp án, một lần gọi cho các câu qua lượt 1. Verdict bám nguồn
chặn câu như trước; đúng LO, mức Bloom thực và nhận xét phương án sai chỉ là
cảnh báo (LLM đánh giá mức Bloom chưa ngang chuyên gia — Scaria et al., 2024).

Mọi lỗi gọi model đều trả None: ``verify_and_refine`` coi là không kết luận được.
"""
from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from document_chunk.domain.bloom import bloom_to_level

from worker.prompts import quiz_judge as judge_prompts
from worker.prompts._common import Prompt
from worker.prompts.bloom_guide import BLOOM_VI
from worker.prompts.quiz_judge import LETTERS, SolverView
from worker.use_cases.shared.evidence_quote import normalize
from worker.use_cases.shared.quiz_schema import (
    ItemReview,
    ReviewPayload,
    SolverAnswer,
    SolverPayload,
    TRUE_FALSE_OPTIONS,
)
from worker.use_cases.shared.verification import (
    AMBIGUOUS,
    KEY_MISMATCH,
    JudgeVerdict,
)

# (prompt, schema, tên schema cho bước sửa JSON) → payload, hoặc None khi lỗi.
CallLlm = Callable[[Prompt, type[BaseModel], str], BaseModel | None]

_TWO_ORDER_TYPES = ("MCQ_SINGLE", "MCQ_MULTI", "TRUE_FALSE")


@dataclass(frozen=True)
class _Prepared:
    """Một câu cần lượt 1: hai cách xếp phương án (vị trí hiển thị → vị trí gốc)."""

    view_a: SolverView
    perm_a: tuple[int, ...]
    view_b: SolverView | None
    perm_b: tuple[int, ...] | None


def _options(q: Any, question_type: str) -> list[str]:
    if question_type == "TRUE_FALSE":
        return list(TRUE_FALSE_OPTIONS)
    return list(getattr(q, "choices", None) or [])


def _key(q: Any, question_type: str) -> set[int]:
    if question_type == "MCQ_SINGLE":
        return {q.correct_index}
    if question_type == "MCQ_MULTI":
        return set(q.correct_indices)
    if question_type == "TRUE_FALSE":
        return {0 if q.is_true else 1}
    return set()


def _perm(n: int, seed: str) -> tuple[int, ...]:
    order = list(range(n))
    random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16)).shuffle(order)
    return tuple(order)


def _second_order(perm: tuple[int, ...]) -> tuple[int, ...]:
    # Đảo ngược: mọi phương án đổi vị trí (trừ phần tử giữa khi số lẻ), nên một
    # lựa chọn chỉ do vị trí sẽ lộ ra khi so hai lần giải.
    return tuple(reversed(perm))


def prepare(q: Any, question_type: str) -> _Prepared | None:
    if question_type == "SHORT_ANSWER":
        return None
    if question_type == "FILL_BLANK":
        return _Prepared(SolverView("fill", q.question), (), None, None)
    options = _options(q, question_type)
    mode = "multi" if question_type == "MCQ_MULTI" else "single"
    perm_a = _perm(len(options), f"judge|{q.question}")
    perm_b = _second_order(perm_a)
    view = lambda perm: SolverView(mode, q.question, tuple(options[i] for i in perm))  # noqa: E731
    return _Prepared(view(perm_a), perm_a, view(perm_b), perm_b)


def _picked(answer: SolverAnswer | None, perm: tuple[int, ...], attr: str) -> set[int] | None:
    if answer is None:
        return None
    out: set[int] = set()
    for letter in getattr(answer, attr):
        letter = letter.strip().upper()[:1]
        pos = LETTERS.find(letter) if letter else -1
        if 0 <= pos < len(perm):
            out.add(perm[pos])
    return out


def _texts(options: Sequence[str], indices: set[int] | None) -> list[str]:
    return [options[i] for i in sorted(indices or ())]


def decide_pass1(
    q: Any,
    question_type: str,
    prepared: _Prepared,
    answer_a: SolverAnswer | None,
    answer_b: SolverAnswer | None,
) -> tuple[JudgeVerdict | None, dict[str, Any], str | None]:
    """
    (verdict chặn câu hoặc None nếu qua, chi tiết lượt 1, đáp án điền khác cho FILL_BLANK).
    """
    if question_type == "FILL_BLANK":
        filled = (answer_a.selected[0].strip() if answer_a and answer_a.selected else "")
        details = {"mode": "fill", "answer": filled or None,
                   "insufficient_source": bool(answer_a and answer_a.insufficient_source)}
        if answer_a and answer_a.insufficient_source:
            return JudgeVerdict("not_enough_evidence",
                                "Giám khảo tự giải không điền được chỗ trống từ nguồn.",
                                {"pass1": details}), details, None
        accepted = {normalize(a) for a in q.accepted_answers}
        alternative = filled if filled and normalize(filled) not in accepted else None
        return None, details, alternative

    options = _options(q, question_type)
    key = _key(q, question_type)
    runs = []
    for answer, perm in ((answer_a, prepared.perm_a), (answer_b, prepared.perm_b or ())):
        picked = _picked(answer, perm, "selected")
        defensible = _picked(answer, perm, "defensible") or set()
        runs.append({
            "selected": _texts(options, picked) if picked is not None else None,
            "defensible": _texts(options, defensible | (picked or set())),
            "insufficient_source": bool(answer and answer.insufficient_source),
            "reason": (answer.reason if answer else "")[:500],
            "_picked": picked,
            "_defensible": defensible | (picked or set()),
        })
    details = {
        "mode": "multi" if question_type == "MCQ_MULTI" else "single",
        "runs": [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs],
    }

    def verdict(label: str, reason: str) -> tuple[JudgeVerdict, dict[str, Any], None]:
        return JudgeVerdict(label, reason, {"pass1": details}), details, None

    if any(r["insufficient_source"] for r in runs):
        return verdict("not_enough_evidence", "Giám khảo tự giải cho rằng nguồn không đủ để trả lời.")
    picks = [r["_picked"] for r in runs if r["_picked"] is not None]
    if len(picks) < 2 or any(not p for p in picks):
        # Thiếu một lần giải: không đủ để gắn cờ, để lượt 2 quyết định.
        details["incomplete"] = True
        return None, details, None
    if picks[0] != picks[1]:
        return verdict(AMBIGUOUS, (
            "Hai lần tự giải với thứ tự phương án khác nhau chọn khác nhau: "
            f"{_texts(options, picks[0])} và {_texts(options, picks[1])}."
        ))
    if picks[0] != key:
        return verdict(KEY_MISMATCH, (
            f"Giám khảo tự giải chọn {_texts(options, picks[0])}, khác đáp án "
            f"{_texts(options, key)}."
        ))
    defensible = set().union(*(r["_defensible"] for r in runs))
    if question_type != "MCQ_MULTI" and len(defensible) >= 2:
        return verdict(AMBIGUOUS, (
            f"Nhiều phương án bảo vệ được là đúng: {_texts(options, defensible)}."
        ))
    if question_type == "MCQ_MULTI" and defensible - key:
        return verdict(AMBIGUOUS, (
            f"Phương án không được đánh dấu cũng bảo vệ được: {_texts(options, defensible - key)}."
        ))
    return None, details, None


def review_details(review: ItemReview, requested_bloom_level: int | None) -> dict[str, Any]:
    assessed = bloom_to_level(review.assessed_bloom) if review.assessed_bloom else None
    return {
        "lo_aligned": review.lo_aligned,
        "lo_alignment_review": review.lo_reason[:500] or None,
        "assessed_bloom_level": assessed,
        "assessed_bloom_reason": review.bloom_reason[:500] or None,
        "bloom_matches_request": (
            None if assessed is None or requested_bloom_level is None
            else assessed == requested_bloom_level
        ),
        "distractor_review": [
            {
                "choice": d.choice,
                "plausible": d.plausible,
                "matches_rationale": d.matches_rationale,
                "note": d.note[:300],
            }
            for d in review.distractors
        ],
    }


def judge_warnings(
    details: dict[str, Any] | None, requested_bloom_level: int | None
) -> list[dict[str, str]]:
    """
    Cảnh báo cho trang duyệt từ lượt 2. Chỉ cảnh báo, không tự loại hay đổi
    nhãn: giảng viên quyết định.
    """
    if not details:
        return []
    out: list[dict[str, str]] = []
    assessed = details.get("assessed_bloom_level")
    if assessed and requested_bloom_level and assessed != requested_bloom_level:
        out.append({
            "code": "bloom_mismatch",
            "message": (
                f"Mức Bloom: yêu cầu {BLOOM_VI.get(requested_bloom_level, requested_bloom_level)}, "
                f"giám khảo đánh giá {BLOOM_VI.get(assessed, assessed)}."
            ),
        })
    if details.get("lo_aligned") is False:
        why = details.get("lo_alignment_review") or ""
        out.append({
            "code": "lo_misaligned",
            "message": f"Giám khảo cho rằng câu không hỏi đúng nội dung của LO. {why}".strip(),
        })
    for review in details.get("distractor_review") or []:
        choice = review.get("choice") or "?"
        note = review.get("note") or ""
        if review.get("plausible") is False:
            out.append({
                "code": "implausible_distractor",
                "message": f'Phương án sai "{choice}" loại được mà không cần hiểu bài. {note}'.strip(),
            })
        elif review.get("matches_rationale") is False:
            out.append({
                "code": "distractor_rationale_mismatch",
                "message": f'Phương án sai "{choice}" không khớp hiểu lầm đã ghi. {note}'.strip(),
            })
    return out


class TwoPassJudge:
    """
    ``judge`` cho ``verify_and_refine``: nhận danh sách câu, trả {chỉ số: verdict}.
    """

    def __init__(
        self,
        *,
        call_llm: CallLlm,
        question_type: str,
        context_parts: Sequence[str],
        lo_text: str,
        requested_bloom_level: int | None,
    ) -> None:
        self._call = call_llm
        self._type = question_type
        self._context = list(context_parts)
        self._lo_text = lo_text
        self._bloom = requested_bloom_level

    def _solve(self, views: list[SolverView]) -> dict[int, SolverAnswer] | None:
        if not views:
            return {}
        prompt = judge_prompts.solve(lo_text=self._lo_text, context_parts=self._context, views=views)
        payload = self._call(prompt, SolverPayload, "QuizJudgeSolve")
        if payload is None:
            return None
        out: dict[int, SolverAnswer] = {}
        for answer in payload.answers:  # type: ignore[attr-defined]
            out.setdefault(answer.question_index, answer)
        return out

    def __call__(self, questions: list[Any]) -> dict[int, JudgeVerdict] | None:
        prepared = [prepare(q, self._type) for q in questions]
        solving = [i for i, p in enumerate(prepared) if p is not None]

        answers_a = self._solve([prepared[i].view_a for i in solving])  # type: ignore[union-attr]
        if answers_a is None:
            return None
        second = [i for i in solving if prepared[i].view_b is not None]  # type: ignore[union-attr]
        answers_b = self._solve([prepared[i].view_b for i in second])  # type: ignore[union-attr,misc]
        if answers_b is None:
            return None

        verdicts: dict[int, JudgeVerdict] = {}
        pass1: dict[int, dict[str, Any]] = {}
        alternatives: dict[int, str | None] = {}
        for pos, i in enumerate(solving):
            b = answers_b.get(second.index(i)) if i in second else None
            blocked, details, alternative = decide_pass1(
                questions[i], self._type, prepared[i], answers_a.get(pos), b  # type: ignore[arg-type]
            )
            pass1[i] = details
            alternatives[i] = alternative
            if blocked is not None:
                verdicts[i] = blocked

        to_review = [i for i in range(len(questions)) if i not in verdicts]
        if not to_review:
            return verdicts
        prompt = judge_prompts.review(
            lo_text=self._lo_text,
            context_parts=self._context,
            questions=[questions[i] for i in to_review],
            question_type=self._type,
            alternatives=[alternatives.get(i) for i in to_review],
        )
        payload = self._call(prompt, ReviewPayload, "QuizJudgeReview")
        if payload is None:
            return None
        reviews: dict[int, ItemReview] = {}
        for review in payload.reviews:  # type: ignore[attr-defined]
            if 0 <= review.question_index < len(to_review):
                # Hai review cho cùng một câu: review không đạt thắng.
                old = reviews.get(review.question_index)
                if old is None or (old.verdict == "supported" and review.verdict != "supported"):
                    reviews[review.question_index] = review

        for pos, i in enumerate(to_review):
            review = reviews.get(pos)
            if review is None:
                continue  # không verdict → INCONCLUSIVE (no_verdict)
            details = {"pass1": pass1.get(i), **review_details(review, self._bloom)}
            if review.accept_alternative and alternatives.get(i):
                verdicts[i] = JudgeVerdict(AMBIGUOUS, (
                    f"Chỗ trống còn cách điền hợp lý khác chưa được chấp nhận: {alternatives[i]!r}."
                ), details)
                continue
            verdicts[i] = JudgeVerdict(review.verdict, review.reason, details)
        return verdicts


__all__ = [
    "CallLlm",
    "TwoPassJudge",
    "decide_pass1",
    "judge_warnings",
    "prepare",
    "review_details",
]
