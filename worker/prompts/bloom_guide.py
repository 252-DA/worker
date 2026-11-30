"""
Hướng dẫn viết câu theo từng mức Bloom, đưa vào prompt sinh và prompt sửa câu.

Mức của câu được xác định theo VIỆC SINH VIÊN PHẢI LÀM để trả lời, không theo
động từ trong câu hỏi (Anderson & Krathwohl, 2001; Krathwohl, 2002). Chỉ đưa
hướng dẫn của mức được yêu cầu vào prompt.

BẢN NHÁP: định nghĩa "đúng mức" ở đây cần giảng viên duyệt trước khi coi là
chuẩn (docs/kế hoạch sửa luồng sinh và kiểm câu hỏi, mục 3.1).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class BloomGuide:
    level: int
    name: str
    learner_task: str
    patterns: tuple[str, ...]
    pitfall: str
    # Gợi ý thêm vào truy vấn tìm đoạn nguồn: mức cao cần đoạn có quy trình,
    # ví dụ hay so sánh, không chỉ một câu định nghĩa.
    retrieval_hint: str


BLOOM_GUIDES: dict[str, BloomGuide] = {
    "remember": BloomGuide(
        level=1,
        name="remember",
        learner_task="recall a fact, term, definition or list exactly as taught.",
        patterns=(
            "What is the term for ...?",
            "Which of the following is the definition of ...?",
        ),
        pitfall="Do not add a scenario that only decorates a recall question.",
        retrieval_hint="định nghĩa, khái niệm, thuật ngữ",
    ),
    "understand": BloomGuide(
        level=2,
        name="understand",
        learner_task=(
            "explain, classify, compare or paraphrase an idea in their own words; "
            "recognise a new example or non-example of a concept."
        ),
        patterns=(
            "Which example best illustrates ...?",
            "Which statement correctly explains why ...?",
        ),
        pitfall=(
            "If the correct choice repeats a sentence from the source word for word, "
            "the item is remember, not understand: paraphrase it."
        ),
        retrieval_hint="giải thích, ý nghĩa, ví dụ minh hoạ",
    ),
    "apply": BloomGuide(
        level=3,
        name="apply",
        learner_task=(
            "carry out a procedure, rule or method from the source on a NEW, concrete "
            "case (numbers, a short scenario, a configuration) and obtain a result."
        ),
        patterns=(
            "Given <new concrete case>, what is the result of applying <procedure>?",
            "A team has <situation>. Which step/technique from the lesson should they use, "
            "and what does it produce?",
        ),
        pitfall=(
            "A question that only restates a number or fact from the source is remember, "
            "even when it mentions a scenario. The learner must have to perform a step."
        ),
        retrieval_hint="quy trình, các bước, cách làm, ví dụ áp dụng, bài tập",
    ),
    "analyze": BloomGuide(
        level=4,
        name="analyze",
        learner_task=(
            "break a situation into parts, find relationships, causes or the component "
            "that explains an outcome; distinguish relevant from irrelevant information."
        ),
        patterns=(
            "In <scenario>, which factor most likely causes <outcome>?",
            "Which component of <system> is responsible for <behaviour>, and why?",
        ),
        pitfall=(
            "Listing the parts named in the source is remember. The learner must relate "
            "parts to an outcome they have not seen stated."
        ),
        retrieval_hint="so sánh, phân biệt, nguyên nhân, thành phần, mối quan hệ",
    ),
    "evaluate": BloomGuide(
        level=5,
        name="evaluate",
        learner_task=(
            "judge options against criteria from the source and choose or defend the "
            "best one for a stated situation."
        ),
        patterns=(
            "For <situation with constraints>, which option is most appropriate according "
            "to <criteria>?",
        ),
        pitfall=(
            "The criteria must come from the source; otherwise the item tests opinion. "
            "Exactly one option must be best under those criteria."
        ),
        retrieval_hint="ưu điểm, nhược điểm, tiêu chí, đánh đổi, lựa chọn",
    ),
    "create": BloomGuide(
        level=6,
        name="create",
        learner_task=(
            "combine ideas from the source into a new design, plan or solution for a "
            "stated problem."
        ),
        patterns=(
            "Propose <design/plan> that satisfies <requirements>; which combination of "
            "components achieves it?",
        ),
        pitfall=(
            "Choosing among ready-made options is usually evaluate. Prefer SHORT_ANSWER "
            "for create; for choice questions each option must be a full design."
        ),
        retrieval_hint="thiết kế, đề xuất, kết hợp, giải pháp",
    ),
}


# Tên tiếng Việt cho cảnh báo trên trang duyệt.
BLOOM_VI = {1: "Ghi nhớ", 2: "Hiểu", 3: "Vận dụng", 4: "Phân tích", 5: "Đánh giá", 6: "Sáng tạo"}


def bloom_guide(bloom: str | None) -> BloomGuide | None:
    return BLOOM_GUIDES.get((bloom or "").strip().lower())


def bloom_instructions(bloom: str | None) -> str:
    """Khối hướng dẫn cho đúng mức được yêu cầu, rỗng nếu mức không rõ."""
    guide = bloom_guide(bloom)
    if guide is None:
        return ""
    patterns = "\n".join(f"  - {p}" for p in guide.patterns)
    return (
        f"Bloom level {guide.level} ({guide.name}): the learner must {guide.learner_task}\n"
        f"Typical stems:\n{patterns}\n"
        f"Pitfall to avoid: {guide.pitfall}\n"
        "Classify by what the learner must DO to answer, not by the verb in the stem.\n"
    )


__all__ = ["BLOOM_GUIDES", "BLOOM_VI", "BloomGuide", "bloom_guide", "bloom_instructions"]
