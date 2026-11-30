"""
Tests for worker/use_cases/generate_curriculum_quiz.py.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

from document_chunk.domain.ports.metadata_store import (
    StoredAssessment,
    StoredChapter,
    StoredChunkMetadata,
    StoredCourse,
    StoredLearningOutcome,
)
from document_chunk.shared.result import Err, Ok
from tests.support import (
    KIND_GENERATE,
    KIND_REGENERATE,
    KIND_REVIEW,
    KIND_SOLVE,
    QuizLlm,
    mcq,
)
from worker.use_cases.generate_curriculum_quiz import (
    GenerateCurriculumQuizRequest,
    GenerateCurriculumQuizUseCase,
)
from worker.use_cases.shared.llm_role import LlmRole


class TestGenerateCurriculumQuizRequest:
    def test_defaults(self):
        req = GenerateCurriculumQuizRequest(
            course_id="course-001",
            target_kind="lo",
            target_code="L.O.1.1",
        )
        assert req.course_id == "course-001"
        assert req.target_kind == "lo"
        assert req.target_code == "L.O.1.1"
        assert req.count == 5
        assert req.style == "quiz"
        assert req.bloom_level is None

    def test_full_request(self):
        req = GenerateCurriculumQuizRequest(
            course_id="course-001",
            target_kind="chapter",
            target_code="C01",
            style="midterm",
            bloom_level="apply",
            count=10,
        )
        assert req.target_kind == "chapter"
        assert req.count == 10
        assert req.style == "midterm"
        assert req.bloom_level == "apply"


LO_ID = "course-001:L.O.1.1"
SOURCE = "Trí tuệ nhân tạo là một lĩnh vực của khoa học máy tính."
QUOTE = SOURCE


def _curriculum(store, lo_id=LO_ID, source_text=SOURCE, chunk_id="chunk-001", bloom="understand"):
    store.get_curriculum.return_value = Ok((
        StoredCourse(course_id="course-001", code="CS101", title_vi="Nhập môn AI"),
        [],
        [StoredLearningOutcome(
            lo_id=lo_id,
            course_id="course-001",
            code="L.O.1.1",
            parent_code=None,
            statement_vi="Hiểu khái niệm AI",
            bloom_level=bloom,
        )],
        [],
    ))
    store.list_chunks_for_lo.return_value = Ok([
        StoredChunkMetadata(
            chunk_id=chunk_id,
            document_id="doc-001",
            chunk_index=0,
            heading_path=("Giới thiệu",),
            content_text=source_text,
        )
    ])


def _request(count=1, **extra):
    return GenerateCurriculumQuizRequest(
        course_id="course-001", target_kind="lo", target_code="L.O.1.1", count=count, **extra
    )


def _batch(*questions):
    return {"questions": list(questions)}


def _q(stem, quote=QUOTE, **extra):
    return mcq(stem, ["Lĩnh vực khoa học máy tính", "Một loại phần cứng", "Một ngôn ngữ lập trình",
                      "Một hệ điều hành"], 0, quote, **extra)


class TestGenerateCurriculumQuizUseCase:
    def test_quiz_from_lo(self, mock_metadata_store):
        _curriculum(mock_metadata_store)
        llm = QuizLlm(batches=[_batch(_q("AI là gì?"))])

        result = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock
        ).execute(_request())

        assert result.is_ok()
        resp = result.unwrap()
        assert resp.course_id == "course-001"
        assert resp.lo_id == LO_ID
        assert resp.quiz_count == 1
        assert resp.items[0].verification.status == "VERIFIED"
        # Sinh, tự giải hai thứ tự, chấm: không sửa câu nào.
        assert llm.calls == [KIND_GENERATE, KIND_SOLVE, KIND_SOLVE, KIND_REVIEW]

    def test_quiz_from_chapter(self, mock_metadata_store):
        lo_id = "lo-ch01"
        mock_metadata_store.list_los_by_chapter.return_value = Ok([
            StoredLearningOutcome(
                lo_id=lo_id, course_id="course-001", code="L.O.1.1", parent_code=None,
                statement_vi="Hiểu cơ bản", bloom_level="understand",
            )
        ])
        _curriculum(mock_metadata_store, lo_id=lo_id)
        mock_metadata_store.get_curriculum.return_value = Ok((
            StoredCourse(course_id="course-001", code="CS101", title_vi="Nhập môn AI"),
            [StoredChapter(chapter_id="ch01", course_id="course-001", code="C01", title="Chương 1")],
            [StoredLearningOutcome(
                lo_id=lo_id, course_id="course-001", code="L.O.1.1", parent_code=None,
                statement_vi="Hiểu cơ bản", bloom_level="understand",
            )],
            [],
        ))
        llm = QuizLlm(batches=[_batch(_q("Q?"))])

        result = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock
        ).execute(GenerateCurriculumQuizRequest(
            course_id="course-001", target_kind="chapter", target_code="C01", count=1,
        ))

        assert result.is_ok()

    def test_curriculum_not_found(self, mock_metadata_store, mock_llm_client):
        mock_metadata_store.get_curriculum.return_value = Ok(None)

        use_case = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store,
            llm_client=mock_llm_client,
        )

        result = use_case.execute(
            GenerateCurriculumQuizRequest(
                course_id="course-nonexistent",
                target_kind="lo",
                target_code="L.O.9.9",
            )
        )

        assert result.is_err()

    def test_no_los_for_target(self, mock_metadata_store, mock_llm_client):
        mock_metadata_store.list_los_by_chapter.return_value = Ok([])

        use_case = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store,
            llm_client=mock_llm_client,
        )

        result = use_case.execute(
            GenerateCurriculumQuizRequest(
                course_id="course-001",
                target_kind="chapter",
                target_code="C99",
            )
        )

        assert result.is_err()

    def test_llm_failure_propagates(self, mock_metadata_store, mock_llm_client):
        lo_id = "course-001:L.O.1.1"
        mock_metadata_store.get_curriculum.return_value = Ok((
            StoredCourse(course_id="course-001", code="CS101", title_vi="Nhập môn AI"),
            [],
            [StoredLearningOutcome(
                lo_id=lo_id, course_id="course-001", code="L.O.1.1",
                parent_code=None, statement_vi="Hiểu AI", bloom_level="understand",
            )],
            [],
        ))
        mock_metadata_store.list_chunks_for_lo.return_value = Ok([])
        mock_llm_client.generate.return_value = Err(RuntimeError("LLM timeout"))

        use_case = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store,
            llm_client=mock_llm_client,
        )

        result = use_case.execute(
            GenerateCurriculumQuizRequest(
                course_id="course-001",
                target_kind="lo",
                target_code="L.O.1.1",
            )
        )

        assert result.is_err()

    def test_unknown_target_kind(self, mock_metadata_store, mock_llm_client):
        use_case = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store,
            llm_client=mock_llm_client,
        )

        result = use_case.execute(
            GenerateCurriculumQuizRequest(
                course_id="course-001",
                target_kind="invalid_kind",
                target_code="X",
            )
        )

        assert result.is_err()

    def test_uses_mcp_context_with_document_scope_and_quote_sets_source(self, mock_metadata_store):
        _curriculum(mock_metadata_store)
        context_client = MagicMock()
        context_client.retrieve_quiz_context.return_value = SimpleNamespace(chunks=[
            SimpleNamespace(chunk_id="chunk-other", document_id="doc-mcp", page_number=3,
                            content="Nội dung khác không liên quan tới câu hỏi này."),
            SimpleNamespace(chunk_id="chunk-mcp", document_id="doc-mcp", page_number=7,
                            content="Grounded MCP context: AI là một lĩnh vực của khoa học máy tính."),
        ])
        llm = QuizLlm(batches=[_batch(_q(
            "AI là gì?", quote="AI là một lĩnh vực của khoa học máy tính",
            source_chunk_ids=["hallucinated", "chunk-other"],
        ))])

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock, context_client=context_client,
        ).execute(_request(count=8, source_document_ids=["doc-mcp"])).unwrap()

        # Có danh sách tài liệu vẫn hỏi MCP (lọc theo tài liệu), số đoạn theo số câu.
        kwargs = context_client.retrieve_quiz_context.call_args.kwargs
        assert kwargs["source_document_ids"] == ["doc-mcp"]
        assert kwargs["top_k"] == 8
        assert kwargs["query"].startswith("Hiểu khái niệm AI (")
        mock_metadata_store.list_chunks_for_lo.assert_not_called()
        # Nguồn là đoạn chứa câu trích, không phải id model tự ghi.
        item = resp.items[0]
        assert item.source_chunk_ids == ("chunk-mcp",)
        evidence = item.to_payload()["verification_evidence"]
        assert evidence["evidence_quote_found"] is True
        assert evidence["evidence_quote_page"] == 7
        assert evidence["source_ids_inferred"] is False
        assert any("Grounded MCP context" in prompt for _, prompt in llm.prompts)

    def test_mcp_failure_falls_back_to_local_chunks_of_the_chosen_documents(self, mock_metadata_store):
        _curriculum(mock_metadata_store)
        context_client = MagicMock()
        context_client.retrieve_quiz_context.side_effect = RuntimeError("mcp down")
        llm = QuizLlm(batches=[_batch(_q("AI là gì?"))])

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock, context_client=context_client,
        ).execute(_request(source_document_ids=["doc-001"])).unwrap()

        assert resp.items[0].source_chunk_ids == ("chunk-001",)

    def test_use_case_returns_items_without_writing_quiz_items(self, mock_metadata_store):
        """
        Worker tính, core-api ghi: use case không gọi hàm ghi quiz_items; câu đi về
        core-api trong kết quả CONTENT_GENERATION_RESULT do runner gửi.
        """
        _curriculum(mock_metadata_store)
        llm = QuizLlm(batches=[_batch(_q("AI là gì?"))])

        result = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock,
        ).execute(_request())

        assert result.is_ok()
        assert result.unwrap().quiz_count == 1


class TestVerifyAndRefine:
    """Luật bằng code + câu trích → giám khảo hai lượt → sửa có lý do → sinh bù."""

    def test_verifier_passes_through_when_all_supported(self, mock_metadata_store):
        _curriculum(mock_metadata_store)
        llm = QuizLlm(batches=[_batch(_q("AI là gì?"))])

        result = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock,
        ).execute(_request())

        [item] = result.unwrap().items
        assert item.question == "AI là gì?"
        assert item.verification.status == "VERIFIED"
        assert item.verification.judge_reason == "ok"
        assert item.verification.regeneration_attempts == 0
        assert KIND_REGENERATE not in llm.calls

    def test_reflexion_regenerates_failing_question(self, mock_metadata_store):
        _curriculum(mock_metadata_store)
        llm = QuizLlm(
            batches=[_batch(_q("AI có phải phần cứng không?"))],
            rewrites=[_q("AI thuộc lĩnh vực nào?")],
            review=lambda stem, _: (
                {"verdict": "contradicted", "reason": "Nguồn nói AI là lĩnh vực của KHMT"}
                if stem == "AI có phải phần cứng không?" else {"reason": "matches source"}
            ),
        )

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock,
        ).execute(_request()).unwrap()

        assert llm.calls == [
            KIND_GENERATE, KIND_SOLVE, KIND_SOLVE, KIND_REVIEW,
            KIND_REGENERATE, KIND_SOLVE, KIND_SOLVE, KIND_REVIEW,
        ]
        [item] = resp.items
        assert item.question == "AI thuộc lĩnh vực nào?"
        assert item.verification.status == "VERIFIED"
        assert item.verification.judge_reason == "matches source"
        assert item.verification.regeneration_attempts == 1
        assert [h.verdict for h in item.verification.history] == ["contradicted", "supported"]
        # Prompt sửa nêu đúng lý do, không mặc định "không bám nguồn".
        regen_prompt = next(p for k, p in llm.prompts if k == KIND_REGENERATE)
        assert "Nguồn nói AI là lĩnh vực của KHMT" in regen_prompt
        assert "not properly grounded" not in regen_prompt

    def test_question_without_a_real_quote_is_sent_back_before_the_judge(self, mock_metadata_store):
        _curriculum(mock_metadata_store)
        llm = QuizLlm(
            batches=[_batch(_q("AI là gì?", quote="AI là môn học về robot và phần cứng máy tính."))],
            rewrites=[_q("AI là gì?")],
        )

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock,
        ).execute(_request()).unwrap()

        # Luật bằng code chặn trước: không tốn lần gọi giám khảo cho bản đầu.
        assert llm.calls == [KIND_GENERATE, KIND_REGENERATE, KIND_SOLVE, KIND_SOLVE, KIND_REVIEW]
        [item] = resp.items
        assert [h.verdict for h in item.verification.history] == ["rule_violation", "supported"]

    def test_verifier_error_does_not_block_persistence(self, mock_metadata_store):
        """Giám khảo hỏng thì không kết luận được, không phải loại câu."""
        _curriculum(mock_metadata_store)
        llm = QuizLlm(batches=[_batch(_q("AI là gì?"))], solve=lambda _: "not valid json at all")

        [item] = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock,
        ).execute(_request()).unwrap().items

        assert item.question == "AI là gì?"
        assert item.verification.status == "INCONCLUSIVE"
        assert item.verification.inconclusive_reason == "judge_failed"
        assert item.verification.judge_verdict is None

    def test_verify_exhausts_retries_and_drops_the_question(self, mock_metadata_store):
        """
        Hết lượt sửa mà câu vẫn không đạt thì **không lưu**; mẻ bù không có câu
        nào thay được nên request báo lỗi thay vì lưu một câu đã biết là sai.
        """
        _curriculum(mock_metadata_store)
        llm = QuizLlm(
            batches=[_batch(_q("Q0"))],
            rewrites=[_q("Q1"), _q("Q2")],
            review=lambda stem, _: {"verdict": "contradicted", "reason": "still wrong"},
        )

        result = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock, max_verification_retries=2,
        ).execute(_request())

        assert result.is_err()
        # Hai lượt sửa, rồi đúng một lần sinh bù (kịch bản hết nên mẻ bù lỗi).
        assert llm.calls.count(KIND_REGENERATE) == 2
        assert llm.calls.count(KIND_GENERATE) == 2

    def test_usage_is_logged_for_generate_and_both_judge_passes(self, mock_metadata_store):
        _curriculum(mock_metadata_store)
        llm = QuizLlm(batches=[_batch(_q("AI là gì?"))])

        result = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock, llm_provider="gemini",
        ).execute(_request())

        assert result.is_ok()
        calls = mock_metadata_store.record_llm_usage.call_args_list
        assert [c.kwargs["use_case"] for c in calls] == [
            "quiz_generation", "quiz_judge_solve", "quiz_judge_solve", "quiz_judge_review",
        ]
        assert len({c.kwargs["trace_id"] for c in calls}) == 1
        assert all(c.kwargs["provider"] == "gemini" for c in calls)

    def test_rejected_question_is_counted_and_topped_up(self, mock_metadata_store):
        _curriculum(mock_metadata_store)
        llm = QuizLlm(
            batches=[_batch(_q("Q0"), _q("Q1")), _batch(_q("Q mới"))],
            rewrites=[_q("Q1 sửa"), _q("Q1 sửa lần hai")],
            review=lambda stem, _: (
                {"verdict": "contradicted", "reason": "still wrong"} if stem.startswith("Q1") else {}
            ),
        )

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock,
        ).execute(_request(count=2)).unwrap()

        assert [i.question for i in resp.items] == ["Q0", "Q mới"]
        assert [(r.reason, r.regeneration_attempts) for r in resp.rejected] == [("still wrong", 2)]
        # Mẻ bù xin đúng số câu thiếu và kèm câu đã giữ để model không hỏi lại.
        topup_prompt = [p for k, p in llm.prompts if k == KIND_GENERATE][1]
        assert "Generate 1 multiple-choice" in topup_prompt
        assert "- Q0" in topup_prompt
        usage = [c.kwargs["use_case"] for c in mock_metadata_store.record_llm_usage.call_args_list]
        assert "quiz_generation_topup" in usage

    def test_judge_failing_after_a_rewrite_leaves_the_rewrite_inconclusive(self, mock_metadata_store):
        """Bản sinh lại chưa được chấm thì không được mang kết luận của bản cũ."""
        _curriculum(mock_metadata_store)
        def review(stem, prompt):
            if stem == "Q1":
                return {"verdict": "contradicted", "reason": "sai"}
            return {}

        llm = QuizLlm(
            batches=[_batch(_q("Q0"), _q("Q1"))],
            rewrites=[_q("Q1 sửa")],
            review=review,
        )
        llm.solve = lambda prompt: (
            RuntimeError("judge down") if "Q1 sửa" in prompt else llm._solve_by_key(prompt)
        )

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock,
        ).execute(_request(count=2)).unwrap()

        by_question = {i.question: i.verification for i in resp.items}
        assert by_question["Q0"].status == "VERIFIED"
        assert by_question["Q1 sửa"].status == "INCONCLUSIVE"
        assert by_question["Q1 sửa"].inconclusive_reason == "judge_failed"
        assert by_question["Q1 sửa"].regeneration_attempts == 1

    def test_mcq_with_duplicate_choices_is_dropped_and_counted(self, mock_metadata_store):
        """core-api từ chối cả kết quả nếu một câu sai dạng: lọc trước ở worker."""
        _curriculum(mock_metadata_store)
        dup = mcq("Q1", ["A1", "a1", "C1", "D1"], 0, QUOTE)
        llm = QuizLlm(batches=[_batch(_q("Q0"), dup)])

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock,
        ).execute(_request(count=2)).unwrap()

        assert [i.question for i in resp.items] == ["Q0"]
        assert any("distinct" in r.reason for r in resp.rejected)

    def test_one_malformed_question_does_not_sink_the_batch(self, mock_metadata_store):
        """Kiểm schema từng câu: câu 3 phương án bị loại, không gọi sửa JSON."""
        _curriculum(mock_metadata_store)
        bad = mcq("Q bad", ["A", "B", "C"], 0, QUOTE)
        llm = QuizLlm(batches=[_batch(_q("Q0"), bad, _q("Q2")), _batch(_q("Q3"))])

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock,
        ).execute(_request(count=3)).unwrap()

        assert [i.question for i in resp.items] == ["Q0", "Q2", "Q3"]
        assert any(r.reason.startswith("schema: choices") for r in resp.rejected)
        assert "repair" not in llm.calls

    def test_near_duplicate_questions_keep_only_the_first(self, mock_metadata_store):
        _curriculum(mock_metadata_store)
        llm = QuizLlm(batches=[
            _batch(_q("Trí tuệ nhân tạo thuộc lĩnh vực nào?"), _q("Trí tuệ nhân tạo thuộc lĩnh vực nào ?")),
        ])

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock,
        ).execute(_request(count=2)).unwrap()

        assert len(resp.items) == 1
        assert any(r.reason.startswith("duplicate") for r in resp.rejected)

    def test_rewrite_uses_the_regenerator_model(self, mock_metadata_store):
        _curriculum(mock_metadata_store)
        writer = QuizLlm(
            model_id="writer-x",
            batches=[_batch(_q("Q0"))],
            review=lambda stem, _: {"verdict": "contradicted", "reason": "sai"} if stem == "Q0" else {},
        )
        regenerator = QuizLlm(model_id="regen-z", rewrites=[_q("Q0 sửa")])

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store,
            llm_client=writer.mock,
            regenerator=LlmRole(client=regenerator.mock, provider="deepseek", profile="regen"),
        ).execute(_request()).unwrap()

        assert KIND_REGENERATE not in writer.calls
        assert regenerator.calls == [KIND_REGENERATE]
        regen_rows = [
            c.kwargs for c in mock_metadata_store.record_llm_usage.call_args_list
            if c.kwargs["use_case"] == "quiz_regeneration"
        ]
        assert [(r["model"], r["provider"]) for r in regen_rows] == [("regen-z", "deepseek")]
        evidence = resp.items[0].to_payload()["verification_evidence"]
        assert evidence["regenerator_model"] == "regen-z"

    def test_payload_carries_the_two_pass_verification_record(self, mock_metadata_store):
        lo_id = "11111111-1111-4111-8111-111111111111"
        _curriculum(mock_metadata_store, lo_id=lo_id)
        writer = QuizLlm(model_id="writer-x", batches=[_batch(_q(
            "AI là gì?",
            difficulty="hard",
            lo_alignment_rationale="Hỏi đúng định nghĩa trong LO.",
            distractor_rationales=[{"choice": "Một loại phần cứng", "misconception": "nhầm AI với máy"}],
        ))])
        judge = QuizLlm(
            model_id="judge-y",
            review=lambda stem, _: {
                "reason": "Khớp nguồn",
                "assessed_bloom": "remember",
                "bloom_reason": "Chỉ nhắc lại định nghĩa.",
                "distractors": [{"choice": "Một hệ điều hành", "plausible": False, "note": "lạc đề"}],
            },
        )
        judge.keys = writer.keys  # giám khảo giải theo đáp án của câu writer viết

        resp = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store,
            llm_client=writer.mock,
            verifier=LlmRole(client=judge.mock, provider="gemini", profile="judge"),
        ).execute(_request(bloom_level="apply")).unwrap()

        payload = resp.items[0].to_payload()
        assert payload["verification_status"] == "VERIFIED"
        assert payload["bloom_level"] == 3
        evidence = payload["verification_evidence"]
        assert evidence["criterion"] == "two_pass_judge"
        assert evidence["judge_verdict"] == "supported"
        assert evidence["judge_reason"] == "Khớp nguồn"
        assert evidence["writer_model"] == "writer-x"
        assert evidence["judge_model"] == "judge-y"
        assert evidence["regenerator_model"] == "writer-x"
        assert evidence["judge_is_writer"] is False
        assert evidence["requested_bloom_level"] == 3
        assert evidence["assessed_bloom_level"] == 1
        assert evidence["bloom_matches_request"] is False
        assert evidence["writer_difficulty"] == "hard"
        assert evidence["lo_alignment_rationale"] == "Hỏi đúng định nghĩa trong LO."
        assert evidence["evidence_quote"] == QUOTE
        assert evidence["distractor_rationales"] == [
            {"choice": "Một loại phần cứng", "misconception": "nhầm AI với máy"}
        ]
        assert [r["selected"] for r in evidence["pass1"]["runs"]] == [
            ["Lĩnh vực khoa học máy tính"], ["Lĩnh vực khoa học máy tính"],
        ]
        codes = [w["code"] for w in evidence["warnings"]]
        assert "bloom_mismatch" in codes and "implausible_distractor" in codes
        bloom_warning = next(w for w in evidence["warnings"] if w["code"] == "bloom_mismatch")
        assert bloom_warning["message"] == "Mức Bloom: yêu cầu Vận dụng, giám khảo đánh giá Ghi nhớ."
        assert evidence["source_chunk_ids"] == payload["source_chunk_ids"]
        assert judge.calls == [KIND_SOLVE, KIND_SOLVE, KIND_REVIEW]

    def test_judge_picking_another_answer_sends_the_question_back(self, mock_metadata_store):
        _curriculum(mock_metadata_store)

        def solve(prompt):
            # Giám khảo luôn chọn "Một loại phần cứng", dù xếp ở vị trí nào.
            import re
            answers = []
            questions = prompt.split("Questions:\n", 1)[1]
            for m in re.finditer(r"^\[(\d+)\] \(", questions, re.M):
                block = questions[m.end():].split("\n\n")[0]
                letter = next(l[0] for l in block.split("\n") if l.endswith("Một loại phần cứng"))
                answers.append({"question_index": int(m.group(1)), "selected": [letter],
                                "defensible": [letter]})
            return {"answers": answers}

        llm = QuizLlm(batches=[_batch(_q("Q0"))], solve=solve)

        result = GenerateCurriculumQuizUseCase(
            metadata_store=mock_metadata_store, llm_client=llm.mock, max_verification_retries=0,
        ).execute(_request())

        assert result.is_err()
        assert KIND_REVIEW not in llm.calls  # lượt 2 không chạy cho câu bị gắn cờ ở lượt 1
