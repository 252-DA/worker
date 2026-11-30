"""
Các mảnh của luồng sinh và kiểm câu hỏi (kế hoạch sửa luồng sinh câu, đợt 1–3):
prompt, câu trích nguyên văn, luật cách viết, giám khảo hai lượt, đọc schema
từng câu, sinh bù và ngữ cảnh nguồn.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from document_chunk.domain.ports.metadata_store import StoredChunkMetadata
from document_chunk.shared.result import Err, Ok
from tests.support import as_llm_client
from worker.prompts import curriculum_quiz as prompts
from worker.prompts import micro_content as micro_prompts
from worker.use_cases.shared.evidence_quote import find_quote, normalize, quote_pieces
from worker.use_cases.shared.lo_context import LoContextLoader, context_top_k
from worker.use_cases.shared.question_batch import QuestionBatch, generate_question_batch
from worker.use_cases.shared.quiz_items import quote_sources
from worker.use_cases.shared.quiz_judge import decide_pass1, judge_warnings, prepare
from worker.use_cases.shared.quiz_pipeline import run_quiz_pipeline
from worker.use_cases.shared.quiz_rules import (
    blocking_findings,
    near_duplicates,
    warning_findings,
    with_rule_checks,
)
from worker.use_cases.shared.quiz_schema import (
    CurriculumQuestion,
    FillBlankQuestion,
    MultiAnswerQuestion,
    SolverAnswer,
    TrueFalseQuestion,
)
from worker.use_cases.shared.verification import (
    JudgeVerdict,
    Kept,
    RefineResult,
    Rejected,
    Verification,
)

SOURCE = "Dijkstra yêu cầu mọi trọng số cạnh đều không âm. Thuật toán chọn đỉnh gần nhất ở mỗi bước."
TEXTS = {"c1": "Nội dung không liên quan của slide khác.", "c2": SOURCE}


def _mcq(question="Dijkstra cần điều kiện gì?", choices=None, correct=0, **extra):
    return CurriculumQuestion(
        question=question,
        choices=choices or ["Trọng số không âm", "Trọng số âm", "Đồ thị đầy đủ", "Đồ thị có chu trình"],
        correct_index=correct,
        explanation=extra.pop("explanation", "Thuật toán giả định trọng số không âm."),
        evidence_quote=extra.pop("evidence_quote", "Dijkstra yêu cầu mọi trọng số cạnh đều không âm."),
        **extra,
    )


# --- 1.1 / 1.2: prompt ------------------------------------------------------


def test_generation_prompt_has_bloom_guidance_and_no_recall_style():
    user = prompts.generation(
        course_title="C", lo_code="L.O.1", lo_vi="Áp dụng Dijkstra", lo_en=None,
        bloom="apply", count=3, context_parts=["x"],
    ).user
    assert "Bloom level required: apply" in user
    assert "quick recall" not in user and "Assessment style" not in user
    assert "Bloom level 3 (apply)" in user
    assert "distractor_rationales" in user and "evidence_quote" in user
    assert "đoạn trích" in user  # quy tắc câu tự đứng được


def test_micro_verification_prompt_shows_the_shared_verdict_json():
    user = micro_prompts.micro_quiz_verification(
        page_from=1, page_to=2, context_parts=["x"], questions=[_mcq()],
    ).user
    assert prompts.VERDICTS_JSON in user
    assert '"question_index"' in user
    assert '{"verdicts":[- ' not in user


# --- 3.2: câu trích nguyên văn ------------------------------------------------


def test_quote_is_found_despite_pdf_line_breaks_quotes_and_hyphens():
    texts = {"c": "Dijkstra yêu cầu mọi trọng số cạnh\nđều không âm. Data-\ndriven là “hướng dữ liệu”."}
    assert find_quote("Dijkstra yêu cầu mọi trọng số cạnh đều không âm.", texts).chunk_id == "c"
    assert find_quote('Data-driven là "hướng dữ liệu"', texts).chunk_id == "c"


def test_quote_with_ellipsis_must_keep_order_inside_one_chunk():
    assert find_quote("Dijkstra yêu cầu mọi trọng số … chọn đỉnh gần nhất ở mỗi bước", TEXTS).chunk_id == "c2"
    assert find_quote("chọn đỉnh gần nhất ở mỗi bước … Dijkstra yêu cầu mọi trọng số", TEXTS) is None


def test_paraphrase_and_short_quotes_do_not_count():
    assert find_quote("Dijkstra cần trọng số không âm cho mọi cạnh.", TEXTS) is None
    assert quote_pieces("không âm") == []
    assert normalize("  A­B  –  C ") == "abc"


def test_source_follows_the_quote_and_unmatched_ids_are_marked_inferred():
    ids, inferred, evidence = quote_sources(_mcq(), chunk_ids=["c1", "c2"], texts=TEXTS, pages={"c2": 5})
    assert (ids, inferred) == (("c2",), False)
    assert evidence["evidence_quote_page"] == 5

    no_quote = _mcq(evidence_quote="", source_chunk_ids=["made-up"])
    ids, inferred, evidence = quote_sources(no_quote, chunk_ids=["c1", "c2"], texts=TEXTS)
    # Trước đây gán 3 đoạn đầu; giờ là toàn bộ đoạn đã đưa, kèm cờ suy ra.
    assert (ids, inferred) == (("c1", "c2"), True)
    assert evidence["evidence_quote_found"] is False


# --- 3.3: luật cách viết ------------------------------------------------------


@pytest.mark.parametrize("field, text", [
    ("question", "Theo đoạn trích, Dijkstra cần gì?"),
    ("question", "Theo tài liệu trên, Dijkstra cần gì?"),
    ("explanation", "Đoạn [2] nói rằng trọng số không âm."),
    ("explanation", "According to the passage, weights are non-negative."),
])
def test_context_references_block_the_question(field, text):
    q = _mcq(**{field: text}) if field != "question" else _mcq(question=text)
    codes = [f.code for f in blocking_findings(q, "MCQ_SINGLE", TEXTS)]
    assert "context_reference" in codes


def test_all_of_the_above_blocks_the_question():
    q = _mcq(choices=["Trọng số không âm", "Đồ thị đầy đủ", "Đồ thị có hướng", "Tất cả các đáp án trên"])
    assert [f.code for f in blocking_findings(q, "MCQ_SINGLE", TEXTS)] == ["all_none_of_above"]


def test_missing_or_invented_quote_blocks_the_question():
    assert [f.code for f in blocking_findings(_mcq(evidence_quote=""), "MCQ_SINGLE", TEXTS)] == [
        "evidence_quote_missing"
    ]
    invented = _mcq(evidence_quote="Dijkstra chạy được với mọi loại trọng số cạnh.")
    assert [f.code for f in blocking_findings(invented, "MCQ_SINGLE", TEXTS)] == ["evidence_quote_not_found"]


def test_clean_question_has_no_findings():
    assert blocking_findings(_mcq(), "MCQ_SINGLE", TEXTS) == []
    assert warning_findings(_mcq(), "MCQ_SINGLE") == []


def test_absolute_terms_only_in_distractors_warn_but_do_not_block():
    q = _mcq(choices=["Trọng số không âm", "Luôn chạy với trọng số âm", "Chỉ dùng cho cây", "Đồ thị có chu trình"])
    [finding] = warning_findings(q, "MCQ_SINGLE")
    assert finding.code == "absolute_terms" and not finding.blocking
    assert '"luôn"' in finding.message and '"chỉ"' in finding.message
    # "chỉ số", "địa chỉ" không phải từ tuyệt đối.
    q2 = _mcq(choices=["Trọng số không âm", "Chỉ số đỉnh", "Địa chỉ ô nhớ", "Đồ thị có chu trình"])
    assert warning_findings(q2, "MCQ_SINGLE") == []


def test_longest_correct_answer_warns():
    q = _mcq(choices=["Mọi trọng số cạnh phải không âm để chọn đỉnh gần nhất là đúng", "Âm", "Bằng 0", "Tuỳ ý"])
    assert [f.code for f in warning_findings(q, "MCQ_SINGLE")] == ["longest_answer"]


def test_near_duplicates_drop_the_later_question():
    dupes = near_duplicates(
        ["Dijkstra cần điều kiện gì về trọng số?", "BFS dùng hàng đợi gì?", "Dijkstra cần điều kiện gì về trọng số ?"],
        existing=["BFS dùng hàng đợi gì?"],
    )
    assert sorted(dupes) == [1, 2]


def test_rule_checks_skip_the_llm_judge_for_blocked_questions():
    seen = []

    def llm_judge(questions):
        seen.append([q.question for q in questions])
        return {0: JudgeVerdict("supported", "ok")}

    judge = with_rule_checks(llm_judge, question_type="MCQ_SINGLE", chunk_texts=TEXTS)
    verdicts = judge([_mcq(question="Theo đoạn trích, Dijkstra cần gì?"), _mcq()])

    assert seen == [["Dijkstra cần điều kiện gì?"]]
    assert verdicts[0].verdict == "rule_violation"
    assert verdicts[0].details["rule_findings"][0]["code"] == "context_reference"
    assert verdicts[1].verdict == "supported"


def test_rule_verdicts_survive_a_failed_llm_judge():
    judge = with_rule_checks(lambda qs: None, question_type="MCQ_SINGLE", chunk_texts=TEXTS)
    assert judge([_mcq()]) is None
    verdicts = judge([_mcq(evidence_quote=""), _mcq()])
    assert list(verdicts) == [0]


# --- 3.4: lượt 1 của giám khảo ----------------------------------------------


def _letters(prepared, original_indices, which="a"):
    perm = prepared.perm_a if which == "a" else prepared.perm_b
    return ["ABCDEF"[perm.index(i)] for i in original_indices]


def _answer(letters, defensible=None, insufficient=False):
    return SolverAnswer(question_index=0, selected=letters, defensible=defensible or letters,
                        insufficient_source=insufficient)


def test_second_order_moves_every_choice():
    p = prepare(_mcq(), "MCQ_SINGLE")
    assert p.perm_a != p.perm_b
    assert all(a != b for a, b in zip(p.perm_a, p.perm_b))


def test_solver_agreeing_twice_with_the_key_passes():
    q = _mcq()
    p = prepare(q, "MCQ_SINGLE")
    blocked, details, _ = decide_pass1(q, "MCQ_SINGLE", p, _answer(_letters(p, [0])), _answer(_letters(p, [0], "b")))
    assert blocked is None
    assert details["runs"][0]["selected"] == ["Trọng số không âm"]


def test_solver_changing_answer_with_the_order_flags_ambiguity():
    q = _mcq()
    p = prepare(q, "MCQ_SINGLE")
    blocked, _, _ = decide_pass1(q, "MCQ_SINGLE", p, _answer(_letters(p, [0])), _answer(_letters(p, [2], "b")))
    assert blocked.verdict == "ambiguous"


def test_solver_choosing_another_answer_twice_flags_key_mismatch():
    q = _mcq()
    p = prepare(q, "MCQ_SINGLE")
    blocked, _, _ = decide_pass1(q, "MCQ_SINGLE", p, _answer(_letters(p, [1])), _answer(_letters(p, [1], "b")))
    assert blocked.verdict == "key_mismatch"
    assert "Trọng số âm" in blocked.reason


def test_two_defensible_choices_flag_ambiguity_even_when_the_pick_is_right():
    q = _mcq()
    p = prepare(q, "MCQ_SINGLE")
    a = _answer(_letters(p, [0]), defensible=_letters(p, [0, 3]))
    blocked, _, _ = decide_pass1(q, "MCQ_SINGLE", p, a, _answer(_letters(p, [0], "b")))
    assert blocked.verdict == "ambiguous"


def test_insufficient_source_and_true_false():
    q = TrueFalseQuestion(question="Dijkstra chấp nhận trọng số âm.", is_true=False, explanation="e",
                          evidence_quote=SOURCE)
    p = prepare(q, "TRUE_FALSE")
    blocked, _, _ = decide_pass1(q, "TRUE_FALSE", p, _answer([], insufficient=True), _answer([]))
    assert blocked.verdict == "not_enough_evidence"
    ok, _, _ = decide_pass1(q, "TRUE_FALSE", p, _answer(_letters(p, [1])), _answer(_letters(p, [1], "b")))
    assert ok is None


def test_multi_answer_compares_whole_sets():
    q = MultiAnswerQuestion(question="Chọn các điều kiện.", choices=["A1", "B1", "C1", "D1"],
                            correct_indices=[0, 2], explanation="e", evidence_quote=SOURCE)
    p = prepare(q, "MCQ_MULTI")
    ok, _, _ = decide_pass1(q, "MCQ_MULTI", p, _answer(_letters(p, [0, 2])), _answer(_letters(p, [2, 0], "b")))
    assert ok is None
    bad, _, _ = decide_pass1(q, "MCQ_MULTI", p, _answer(_letters(p, [0])), _answer(_letters(p, [0], "b")))
    assert bad.verdict == "key_mismatch"


def test_fill_blank_alternative_goes_to_the_review():
    q = FillBlankQuestion(question="Dijkstra cần trọng số ____.", accepted_answers=["không âm"],
                          explanation="e", evidence_quote=SOURCE)
    p = prepare(q, "FILL_BLANK")
    assert p.view_b is None
    blocked, _, alternative = decide_pass1(q, "FILL_BLANK", p, _answer(["dương"]), None)
    assert blocked is None and alternative == "dương"
    _, _, same = decide_pass1(q, "FILL_BLANK", p, _answer(["Không âm"]), None)
    assert same is None


def test_short_answer_skips_pass_one():
    assert prepare(SimpleNamespace(question="Q"), "SHORT_ANSWER") is None


def test_judge_warnings_cover_bloom_lo_and_distractors():
    warnings = judge_warnings({
        "assessed_bloom_level": 1,
        "lo_aligned": False,
        "lo_alignment_review": "Hỏi chi tiết phụ.",
        "distractor_review": [
            {"choice": "Đồ thị đầy đủ", "plausible": False, "note": "lạc đề"},
            {"choice": "Trọng số âm", "plausible": True, "matches_rationale": False},
        ],
    }, requested_bloom_level=3)
    assert [w["code"] for w in warnings] == [
        "bloom_mismatch", "lo_misaligned", "implausible_distractor", "distractor_rationale_mismatch",
    ]
    assert judge_warnings(None, 3) == []


# --- 2.2: đọc schema từng câu -------------------------------------------------


def _llm(*replies):
    client = as_llm_client(MagicMock())
    client.generate.side_effect = [Ok(r) for r in replies]
    return client


def test_batch_keeps_valid_items_and_rejects_the_malformed_one_without_repair():
    llm = _llm(
        '{"questions":['
        '{"question":"Q1","choices":["a","b","c","d"],"correct_index":0,"explanation":"e"},'
        '{"question":"Q2","choices":["a","b","c"],"correct_index":0,"explanation":"e"}]}'
    )
    batch = generate_question_batch(
        llm_client=llm, prompt="p", system=None, question_model=CurriculumQuestion,
        schema_name="CurriculumQuestion",
    ).unwrap()
    assert [q.question for q in batch.questions] == ["Q1"]
    assert batch.schema_rejects[0].startswith("schema: choices")
    assert llm.generate.call_count == 1


def test_batch_with_no_valid_item_gets_one_repair():
    llm = _llm(
        '{"questions":[{"question":"Q1","choices":["a","b"],"correct_index":0,"explanation":"e"}]}',
        '{"questions":[{"question":"Q1","choices":["a","b","c","d"],"correct_index":0,"explanation":"e"}]}',
    )
    batch = generate_question_batch(
        llm_client=llm, prompt="p", system=None, question_model=CurriculumQuestion,
        schema_name="CurriculumQuestion",
    ).unwrap()
    assert [q.question for q in batch.questions] == ["Q1"]
    assert llm.generate.call_count == 2


def test_batch_fails_when_the_repair_is_still_invalid():
    bad = '{"questions":[{"question":"Q1","choices":["a"],"correct_index":0,"explanation":"e"}]}'
    result = generate_question_batch(
        llm_client=_llm(bad, bad), prompt="p", system=None, question_model=CurriculumQuestion,
        schema_name="CurriculumQuestion",
    )
    assert result.is_err()


# --- 2.3: sinh bù --------------------------------------------------------------


def _kept(q):
    return Kept(item=q, verification=Verification(
        status="VERIFIED", judge_verdict="supported", judge_reason="ok",
        inconclusive_reason=None, regeneration_attempts=0, regenerations_applied=0,
    ))


def test_pipeline_tops_up_exactly_the_missing_questions_once():
    asked = []

    def generate(n, existing):
        asked.append((n, list(existing)))
        start = 0 if not existing else 10
        return Ok(QuestionBatch(questions=[_mcq(question=f"Câu số {start + i} về đồ thị") for i in range(n)]))

    def refine(questions):
        # Giám khảo loại câu số 1 và 3 của mẻ đầu.
        keep = [q for q in questions if q.question not in ("Câu số 1 về đồ thị", "Câu số 3 về đồ thị")]
        dropped = [q for q in questions if q not in keep]
        return RefineResult(
            kept=[_kept(q) for q in keep],
            rejected=[Rejected(item=q, reason="sai", regeneration_attempts=2) for q in dropped],
        )

    result = run_quiz_pipeline(count=5, generate=generate, refine=refine, log_prefix="t").unwrap()

    assert [n for n, _ in asked] == [5, 2]
    assert asked[1][1] == ["Câu số 0 về đồ thị", "Câu số 2 về đồ thị", "Câu số 4 về đồ thị"]
    assert len(result.kept) == 5
    assert result.topup_requested == 2
    assert [r.reason for r in result.rejected] == ["sai", "sai"]


def test_failed_topup_keeps_what_was_already_verified():
    calls = []

    def generate(n, existing):
        calls.append(n)
        if existing:
            return Err(RuntimeError("quota"))
        return Ok(QuestionBatch(questions=[_mcq()], schema_rejects=["schema: choices: too short"]))

    result = run_quiz_pipeline(
        count=2, generate=generate,
        refine=lambda qs: RefineResult(kept=[_kept(q) for q in qs], rejected=[]),
        log_prefix="t",
    ).unwrap()

    assert calls == [2, 1]
    assert len(result.kept) == 1
    assert [r.reason for r in result.rejected] == ["schema: choices: too short"]


# --- 2.1: ngữ cảnh nguồn -----------------------------------------------------


def test_context_size_grows_with_the_question_count():
    assert [context_top_k(n) for n in (1, 5, 8, 20)] == [5, 5, 8, 10]


def test_local_fallback_respects_top_k_and_keeps_raw_texts():
    store = MagicMock()
    store.list_chunks_for_lo.return_value = Ok([
        StoredChunkMetadata(chunk_id=f"c{i}", document_id="d1", chunk_index=i, page_number=i + 1,
                            content_text=f"Đoạn {i}")
        for i in range(8)
    ])
    ctx = LoContextLoader(metadata_store=store).load_context(
        course_id="c", lo_id="lo", lo_code="L", lo_statement="S", bloom=None, style="quiz",
        source_document_ids=None, top_k=6,
    ).unwrap()
    assert ctx.chunk_ids == [f"c{i}" for i in range(6)]
    assert ctx.texts["c2"] == "Đoạn 2"
    assert ctx.pages["c2"] == 3
    assert ctx.via == "local"
    assert ctx.parts[0].startswith("[1] (chunk_id=c0, page=1)")
