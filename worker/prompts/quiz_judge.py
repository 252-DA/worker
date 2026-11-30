"""
Prompt giám khảo hai lượt cho quiz theo LO (kế hoạch sửa luồng sinh câu, mục 3.4).

- Lượt 1 (``solve``): giám khảo TỰ LÀM câu, không được xem đáp án. Câu trắc
  nghiệm được giải hai lần với hai thứ tự phương án khác nhau. Mục đích: bắt
  câu có nhiều đáp án bảo vệ được và câu có đáp án sai, điều mà giám khảo
  thấy đáp án trước thường bỏ qua.
- Lượt 2 (``review``): chấm có đáp án cho câu qua lượt 1: nguồn có ủng hộ đáp
  án không (chặn câu), câu có đúng LO không, mức Bloom thực, phương án sai có
  đánh lừa được người chưa nắm LO không (chỉ cảnh báo).

Prompt chỉ nhận dữ liệu đã dựng sẵn (``SolverView``/câu hỏi), không tự xáo
phương án: thứ tự do ``worker.use_cases.shared.quiz_judge`` quyết định.
"""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from worker.prompts._common import Prompt, excerpts, json_system
from worker.prompts.bloom_guide import BLOOM_GUIDES
from worker.prompts.curriculum_quiz import _KINDS

LETTERS = "ABCDEF"

SOLVE_JSON = (
    '{"answers":[{"question_index":0,"selected":["B"],"defensible":["B"],'
    '"insufficient_source":false,"reason":"..."}]}'
)

REVIEW_JSON = (
    '{"reviews":[{"question_index":0,'
    '"verdict":"supported|contradicted|not_enough_evidence","reason":"...",'
    '"lo_aligned":true,"lo_reason":"...",'
    '"assessed_bloom":"remember|understand|apply|analyze|evaluate|create","bloom_reason":"...",'
    '"distractors":[{"choice":"...","plausible":true,"matches_rationale":true,"note":"..."}],'
    '"accept_alternative":false}]}'
)


@dataclass(frozen=True)
class SolverView:
    """Một câu như người làm bài thấy: không có đáp án, phương án theo thứ tự đã xáo."""

    mode: str  # "single" | "multi" | "fill"
    stem: str
    options: tuple[str, ...] = ()


def _render_solver(idx: int, view: SolverView) -> str:
    if view.mode == "fill":
        return f"[{idx}] (fill in the blank ____ with a short term)\n{view.stem}"
    how = "choose exactly ONE" if view.mode == "single" else "select ALL correct choices"
    options = "\n".join(f"{LETTERS[i]}. {text}" for i, text in enumerate(view.options))
    return f"[{idx}] ({how})\n{view.stem}\n{options}"


def solve(
    *,
    lo_text: str,
    context_parts: Sequence[str],
    views: Sequence[SolverView],
) -> Prompt:
    rendered = "\n\n".join(_render_solver(i, v) for i, v in enumerate(views))
    return Prompt(
        name="quiz_judge_solve",
        system=json_system(
            "You are an expert examiner taking a quiz. You are not told the intended answers."
        ),
        user=(
            f"Learning Outcome being assessed: {lo_text}\n\n"
            f"Source excerpts (the only allowed knowledge):\n{excerpts(context_parts)}\n\n"
            f"Questions:\n{rendered}\n\n"
            "Answer every question yourself using ONLY the excerpts.\n"
            '- "selected": the letter(s) you pick (exactly one letter for choose-ONE, '
            "every correct letter for select-ALL, or your completion text for fill-in).\n"
            '- "defensible": EVERY letter a careful expert could defend as correct from the '
            "excerpts, including the one you selected. Be strict: list a second letter "
            "whenever it can be argued correct.\n"
            '- "insufficient_source": true if the excerpts do not let you answer.\n'
            "Return strict JSON:\n"
            f"{SOLVE_JSON}"
        ),
    )


def _bloom_scale() -> str:
    return "\n".join(
        f"- {g.name} ({g.level}): the learner must {g.learner_task}" for g in BLOOM_GUIDES.values()
    )


def _render_review(idx: int, q: Any, question_type: str, alternative: str | None) -> str:
    text = _KINDS[question_type].render(idx, q)
    rationales = getattr(q, "distractor_rationales", None) or []
    if rationales:
        lines = "\n".join(f"  - {r.choice}: {r.misconception}" for r in rationales)
        text += f"\nStated misconception behind each wrong choice:\n{lines}"
    if alternative:
        text += f"\nAn independent solver filled the blank with: {alternative!r}"
    return text


def review(
    *,
    lo_text: str,
    context_parts: Sequence[str],
    questions: Sequence[Any],
    question_type: str,
    alternatives: Sequence[str | None] = (),
) -> Prompt:
    kind = _KINDS[question_type]
    alts = list(alternatives) + [None] * (len(questions) - len(alternatives))
    rendered = "\n\n".join(
        _render_review(i, q, question_type, alts[i]) for i, q in enumerate(questions)
    )
    mcq = question_type in ("MCQ_SINGLE", "MCQ_MULTI")
    return Prompt(
        name="quiz_judge_review",
        system=json_system("You are a strict reviewer of university assessment items."),
        user=(
            f"Learning Outcome being assessed: {lo_text}\n\n"
            f"Source excerpts:\n{excerpts(context_parts)}\n\n"
            f"Items ({kind.check_subject}):\n{rendered}\n\n"
            "For each item answer:\n"
            '1. "verdict", using ONLY the excerpts:\n'
            f"{kind.verdicts}"
            '- "not_enough_evidence": the excerpts do not cover the item enough to check it.\n'
            '2. "lo_aligned": does the item assess the content of the Learning Outcome '
            '(not a side detail)? Explain in "lo_reason".\n'
            '3. "assessed_bloom": the Bloom level answering ACTUALLY requires, judged by what '
            "the learner must do, not by the verb in the stem:\n"
            f"{_bloom_scale()}\n"
            'Explain in "bloom_reason".\n'
            + (
                '4. "distractors": for EACH wrong choice: "plausible" = would it attract a '
                "learner who has not mastered the LO (false if it can be eliminated without "
                'knowing the content, e.g. wrong unit or contradicts the stem); '
                '"matches_rationale" = does the stated misconception describe it.\n'
                if mcq
                else '4. "distractors": [] for this item type.\n'
            )
            + (
                '5. "accept_alternative": true if the independent solver\'s completion is also '
                "a correct completion according to the excerpts.\n"
                if question_type == "FILL_BLANK"
                else '5. "accept_alternative": false for this item type.\n'
            )
            + "Return strict JSON:\n"
            f"{REVIEW_JSON}"
        ),
    )


__all__ = ["LETTERS", "REVIEW_JSON", "SOLVE_JSON", "SolverView", "review", "solve"]
