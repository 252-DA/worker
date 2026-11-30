"""
Luật bắt lỗi cách viết câu hỏi bằng code (kế hoạch sửa luồng sinh câu, mục 3.3).

Chạy TRƯỚC giám khảo vì miễn phí và cho cùng kết quả mỗi lần chạy. Chọn luật
theo Moore et al. (2023): với lỗi có dấu hiệu hình thức rõ (độ dài, từ khoá),
kiểm bằng code chính xác hơn hỏi GPT-4.

- Luật chặn (``blocking``): câu vào vòng sửa kèm lời giải thích; hết lượt vẫn
  vi phạm thì bị loại.
- Luật cảnh báo: câu vẫn được giữ, cảnh báo đi theo câu tới trang duyệt.

Lời giải thích viết tiếng Việt: vừa đưa vào prompt sửa, vừa hiện cho giảng viên.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from worker.use_cases.shared.evidence_quote import find_quote, normalize, quote_pieces
from worker.use_cases.shared.verification import RULE_VIOLATION, JudgeVerdict

DUPLICATE_JACCARD = 0.8
LONGEST_ANSWER_RATIO = 1.5  # ngưỡng tạm, chỉnh khi có dữ liệu


@dataclass(frozen=True)
class RuleFinding:
    code: str
    message: str
    blocking: bool

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message}


_CONTEXT_REFERENCE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"đoạn\s+trích",
        r"đoạn\s+văn\s+(?:trên|dưới|này|đã\s+cho)",
        r"\b(?:theo|trong|dựa\s+(?:trên|vào))\s+(?:tài\s+liệu|nguồn|văn\s+bản|đoạn\s+văn|ngữ\s+cảnh)"
        r"(?:\s+(?:trên|này|đã\s+cho|được\s+cung\s+cấp))?\b",
        r"\b(?:tài\s+liệu|nguồn|văn\s+bản)\s+(?:trên|đã\s+cho|được\s+cung\s+cấp)\b",
        r"\[\s*\d+\s*\]",
        r"\bchunk(?:_id)?\b",
        r"\bexcerpts?\b",
        r"\b(?:the|this|above|given|provided)\s+(?:passage|source\s+text|text\s+above)\b",
        r"\baccording\s+to\s+the\s+(?:source|text|document|passage)\b",
    )
]

_ALL_NONE_OF_ABOVE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\btất\s+cả\s+(?:các\s+)?(?:đáp\s+án|phương\s+án|lựa\s+chọn|câu)\b",
        r"\btất\s+cả\s+đều\s+(?:đúng|sai)\b",
        r"\bkhông\s+(?:có\s+)?(?:đáp\s+án|phương\s+án|lựa\s+chọn|câu)\s+nào\b",
        r"\bcả\s+(?:hai\s+)?[a-d]\s+và\s+[a-d]\b",
        r"\ball\s+of\s+the\s+above\b",
        r"\bnone\s+of\s+the\s+above\b",
        r"\bboth\s+[a-d]\s+and\s+[a-d]\b",
    )
]

# Từ tuyệt đối dễ làm lộ phương án sai. "chỉ" bỏ qua các từ ghép không mang
# nghĩa "chỉ có" (chỉ số, chỉ ra, địa chỉ...).
_ABSOLUTE_TERMS: dict[str, re.Pattern[str]] = {
    term: re.compile(pattern, re.IGNORECASE)
    for term, pattern in {
        "luôn": r"\bluôn(?:\s+luôn)?\b",
        "không bao giờ": r"\bkhông\s+bao\s+giờ\b",
        "duy nhất": r"\bduy\s+nhất\b",
        "tất cả": r"\btất\s+cả\b",
        "hoàn toàn": r"\bhoàn\s+toàn\b",
        "chỉ": r"(?<!địa\s)\bchỉ\b(?!\s+(?:số|ra|định|tiêu|dẫn|thị|mục|báo))",
        "always": r"\balways\b",
        "never": r"\bnever\b",
        "only": r"\bonly\b",
        "all": r"\ball\b",
        "none": r"\bnone\b",
        "every": r"\bevery\b",
    }.items()
}


def _texts(q: Any) -> list[str]:
    texts = [q.question, q.explanation]
    texts.extend(getattr(q, "choices", None) or [])
    return [t for t in texts if t]


def _context_reference(q: Any) -> RuleFinding | None:
    for text in _texts(q):
        for pattern in _CONTEXT_REFERENCE:
            match = pattern.search(text)
            if match:
                return RuleFinding(
                    code="context_reference",
                    message=(
                        f'Câu nhắc tới tài liệu/đoạn trích ("{match.group(0)}"). Câu hỏi, '
                        "phương án và lời giải phải tự đứng được, không nhắc đoạn trích, số "
                        "thứ tự đoạn hay chunk id."
                    ),
                    blocking=True,
                )
    return None


def _all_none_of_above(q: Any) -> RuleFinding | None:
    for choice in getattr(q, "choices", None) or []:
        for pattern in _ALL_NONE_OF_ABOVE:
            if pattern.search(choice):
                return RuleFinding(
                    code="all_none_of_above",
                    message=(
                        f'Phương án "{choice}" thuộc dạng "tất cả/không đáp án nào ở trên". '
                        "Thay bằng một phương án sai cụ thể, hợp lý."
                    ),
                    blocking=True,
                )
    return None


def _evidence_quote(q: Any, chunk_texts: Mapping[str, str]) -> RuleFinding | None:
    quote = (getattr(q, "evidence_quote", "") or "").strip()
    if not quote_pieces(quote):
        return RuleFinding(
            code="evidence_quote_missing",
            message=(
                "Thiếu câu trích làm căn cứ (evidence_quote), hoặc câu trích quá ngắn. Chép "
                "nguyên văn 1–2 câu trong một đoạn nguồn chứng minh đáp án."
            ),
            blocking=True,
        )
    if find_quote(quote, chunk_texts) is None:
        return RuleFinding(
            code="evidence_quote_not_found",
            message=(
                "Câu trích làm căn cứ không có nguyên văn trong đoạn nguồn nào. Chép đúng từng "
                "chữ từ một đoạn, không diễn đạt lại, không dịch, không ghép hai đoạn."
            ),
            blocking=True,
        )
    return None


def blocking_findings(
    q: Any, question_type: str, chunk_texts: Mapping[str, str]
) -> list[RuleFinding]:
    """Lỗi làm câu phải sửa: tham chiếu ngữ cảnh, "tất cả ở trên", câu trích không thật."""
    findings = [_context_reference(q), _all_none_of_above(q), _evidence_quote(q, chunk_texts)]
    return [f for f in findings if f is not None]


def _correct_and_wrong(q: Any, question_type: str) -> tuple[list[str], list[str]] | None:
    choices = list(getattr(q, "choices", None) or [])
    if question_type == "MCQ_SINGLE" and 0 <= q.correct_index < len(choices):
        correct = [choices[q.correct_index]]
    elif question_type == "MCQ_MULTI":
        correct = [choices[i] for i in q.correct_indices if 0 <= i < len(choices)]
    else:
        return None
    wrong = [c for c in choices if c not in correct]
    return correct, wrong


def warning_findings(q: Any, question_type: str) -> list[RuleFinding]:
    """Dấu hiệu lộ đáp án: từ tuyệt đối chỉ ở phương án sai, đáp án dài hẳn."""
    split = _correct_and_wrong(q, question_type)
    if split is None:
        return []
    correct, wrong = split
    findings: list[RuleFinding] = []

    flagged: list[str] = []
    for term, pattern in _ABSOLUTE_TERMS.items():
        in_wrong = [w for w in wrong if pattern.search(w)]
        if in_wrong and not any(pattern.search(c) for c in correct):
            flagged.append(term)
    if flagged:
        findings.append(RuleFinding(
            code="absolute_terms",
            message=(
                "Từ tuyệt đối chỉ xuất hiện ở phương án sai ("
                + ", ".join(f'"{t}"' for t in flagged)
                + "): người làm có thể loại phương án mà không cần hiểu bài."
            ),
            blocking=False,
        ))

    if question_type == "MCQ_SINGLE" and wrong:
        answer_len = len(correct[0])
        mean_wrong = sum(len(w) for w in wrong) / len(wrong)
        if answer_len > max(len(w) for w in wrong) and answer_len > LONGEST_ANSWER_RATIO * mean_wrong:
            findings.append(RuleFinding(
                code="longest_answer",
                message=(
                    f"Đáp án đúng dài nhất ({answer_len} ký tự, trung bình phương án sai "
                    f"{mean_wrong:.0f}): độ dài có thể làm lộ đáp án."
                ),
                blocking=False,
            ))
    return findings


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", normalize(text)))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def near_duplicates(questions: Sequence[str], existing: Iterable[str] = ()) -> dict[int, str]:
    """
    {vị trí: lý do} của câu trùng ý với câu đứng trước nó (hoặc với câu đã
    giữ trong ``existing``), theo độ trùng từ của câu hỏi đã chuẩn hoá. Câu
    sau bị loại, câu trước được giữ.
    """
    seen = [_tokens(q) for q in existing]
    out: dict[int, str] = {}
    for i, question in enumerate(questions):
        tokens = _tokens(question)
        if any(_jaccard(tokens, other) >= DUPLICATE_JACCARD for other in seen):
            out[i] = "duplicate: câu hỏi trùng ý với một câu khác trong mẻ"
            continue
        seen.append(tokens)
    return out


def with_rule_checks(
    llm_judge: Callable[[list[Any]], dict[int, JudgeVerdict] | None],
    *,
    question_type: str,
    chunk_texts: Mapping[str, str],
) -> Callable[[list[Any]], dict[int, JudgeVerdict] | None]:
    """
    Bọc ``judge`` của ``verify_and_refine``: câu vi phạm luật chặn nhận verdict
    ``rule_violation`` ngay (không tốn lần gọi model); chỉ câu qua được code mới
    tới giám khảo LLM. Giám khảo lỗi mà vẫn có câu vi phạm luật thì vẫn trả các
    verdict luật, để lỗi bắt được bằng code luôn được sửa.
    """

    def judge(questions: list[Any]) -> dict[int, JudgeVerdict] | None:
        verdicts: dict[int, JudgeVerdict] = {}
        passing: list[int] = []
        for i, q in enumerate(questions):
            findings = blocking_findings(q, question_type, chunk_texts)
            if findings:
                verdicts[i] = JudgeVerdict(
                    RULE_VIOLATION,
                    " ".join(f.message for f in findings),
                    {"rule_findings": [f.to_dict() for f in findings]},
                )
            else:
                passing.append(i)
        if not passing:
            return verdicts
        sub = llm_judge([questions[i] for i in passing])
        if sub is None:
            return verdicts or None
        for j, verdict in sub.items():
            if 0 <= j < len(passing):
                verdicts[passing[j]] = verdict
        return verdicts

    return judge


__all__ = [
    "DUPLICATE_JACCARD",
    "LONGEST_ANSWER_RATIO",
    "RuleFinding",
    "blocking_findings",
    "near_duplicates",
    "warning_findings",
    "with_rule_checks",
]
