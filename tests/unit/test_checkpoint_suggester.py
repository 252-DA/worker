"""Unit tests cho gợi ý checkpoint tự động (5 mẫu thuật toán, LLM và GenerateVideoScriptUseCase)."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

from document_chunk.domain.ports.metadata_store import StoredChunkMetadata
from document_chunk.shared.result import Ok
from tests.support import as_llm_client
from worker.health import suggest_checkpoint_payload
from worker.llm_role import LlmRole
from worker.services.checkpoint_suggester import (
    build_template_checkpoint,
    suggest_scene_checkpoint,
    suggest_script_checkpoints,
)
from worker.use_cases.generate_video_script import (
    GenerateVideoScriptRequest,
    GenerateVideoScriptUseCase,
)


def _valid_narration(words: int = 50) -> str:
    base = (
        "Thuật toán sắp xếp hoạt động bằng cách so sánh và sắp xếp các phần tử "
        "theo thứ tự tăng dần một cách trực quan từng bước để người học dễ nắm bắt"
    )
    toks = base.split()
    out: list[str] = []
    while len(out) < words:
        out.extend(toks)
    return " ".join(out[:words]) + "."


def test_build_template_checkpoint_exact_answers_for_all_five_algorithms():
    # 1. Insertion Sort: [23, 78, 45, 8], focus=2 (key=45) -> chèn về vị trí [1]
    cp_ins = build_template_checkpoint(
        "insertion_sort", {"array": [23, 78, 45, 8], "focus_steps": [2]}
    )
    assert cp_ins is not None
    assert cp_ins["options"][cp_ins["correct_index"]] == "Vị trí [1]"

    # 2. Selection Sort: [29, 10, 14, 37, 13] -> min = 10
    cp_sel = build_template_checkpoint("selection_sort", {"array": [29, 10, 14, 37, 13]})
    assert cp_sel is not None
    assert cp_sel["options"][cp_sel["correct_index"]] == "10"

    # 3. Bubble Sort: [52, 18, 41, 9] -> max = 52 nổi lên cuối [3]
    cp_bub = build_template_checkpoint("bubble_sort", {"array": [52, 18, 41, 9]})
    assert cp_bub is not None
    assert cp_bub["options"][cp_bub["correct_index"]] == "52"

    # 4. Merge Sort: [38, 27, 43, 3, 9, 82] -> left=[27,38,43], right=[3,9,82] -> min(27,3) = 3
    cp_mrg = build_template_checkpoint("merge_sort", {"array": [38, 27, 43, 3, 9, 82]})
    assert cp_mrg is not None
    assert cp_mrg["options"][cp_mrg["correct_index"]] == "3"

    # 5. QuickSort Lomuto: [38, 12, 45, 7, 29, 21] -> pivot=21, <=21 là {12, 7} (2 số) -> vị trí [2]
    cp_qs = build_template_checkpoint("quicksort", {"array": [38, 12, 45, 7, 29, 21]})
    assert cp_qs is not None
    assert len(cp_qs["options"]) == 4
    assert cp_qs["options"][cp_qs["correct_index"]] == "Vị trí [2]"

    assert build_template_checkpoint("unknown", {"array": [1, 2, 3]}) is None


def test_suggest_scene_checkpoint_uses_template_or_llm():
    # MANIM_TEMPLATE trả tức thì không gọi LLM
    tpl_cp, source = suggest_scene_checkpoint(
        scene={
            "title": "Insertion Sort",
            "visual_mode": "MANIM_TEMPLATE",
            "manim_template": "insertion_sort",
            "manim_params": {"array": [23, 78, 45, 8], "focus_steps": [2]},
        },
        llm_client=None,
    )
    assert source == "TEMPLATE"
    assert tpl_cp["options"][tpl_cp["correct_index"]] == "Vị trí [1]"

    # SLIDE_STATIC gọi LLM có cấu trúc
    llm = as_llm_client(MagicMock())
    llm.model_id = "deepseek-chat"
    llm.generate.return_value = Ok(
        json.dumps(
            {
                "question": "Khi pivot chia mảng lệch 0 và n-1 phần tử, độ sâu đệ quy là bao nhiêu?",
                "options": ["O(log n)", "O(n)", "O(1)"],
                "correct_index": 1,
                "explanation": "Mỗi bước chỉ giảm 1 phần tử nên cây đệ quy sâu n.",
            }
        )
    )
    store = MagicMock()
    store.record_llm_usage.return_value = Ok(None)

    ai_cp, ai_src = suggest_scene_checkpoint(
        scene={
            "title": "Trường hợp xấu nhất của QuickSort",
            "bullets": ["Pivot chọn nhầm min/max", "Phân hoạch lệch 0 và n-1"],
            "narration": "Khi chọn pivot xấu, QuickSort suy biến thành O(n^2).",
            "visual_mode": "SLIDE_STATIC",
        },
        topic="QuickSort",
        llm_client=llm,
        metadata_store=store,
        llm_provider="deepseek",
        course_id="c1",
    )
    assert ai_src == "AI"
    assert ai_cp["correct_index"] == 1
    store.record_llm_usage.assert_called_once()


def test_suggest_script_checkpoints_mixes_template_and_ai_on_middle_scenes():
    llm = as_llm_client(MagicMock())
    llm.model_id = "deepseek-chat"
    llm.generate.return_value = Ok(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "scene_index": 2,
                        "checkpoint": {
                            "question": "Làm sao tránh chọn phải pivot xấu?",
                            "options": ["Chọn phần tử đầu", "Median-of-three", "Không cần chọn"],
                            "correct_index": 1,
                            "explanation": "Median-of-three giảm nguy cơ phân hoạch lệch.",
                        },
                    },
                    # AI trả scene_index=0 (ngoài danh sách giữa bài) -> phải bị bỏ qua
                    {
                        "scene_index": 0,
                        "checkpoint": {
                            "question": "Câu không hợp lệ ở cảnh đầu?",
                            "options": ["A", "B"],
                            "correct_index": 0,
                        },
                    },
                ]
            }
        )
    )

    scenes = [
        {"title": "Mở đầu", "narration": "Giới thiệu QuickSort.", "visual_mode": "SLIDE_STATIC"},
        {
            "title": "Phân hoạch Lomuto",
            "narration": "Xem minh họa phân hoạch.",
            "visual_mode": "MANIM_TEMPLATE",
            "manim_template": "quicksort",
            "manim_params": {"array": [38, 12, 45, 7, 29, 21]},
        },
        {
            "title": "Chọn pivot tối ưu",
            "narration": "Kỹ thuật median-of-three.",
            "visual_mode": "SLIDE_STATIC",
        },
        {"title": "Tổng kết", "narration": "Chốt lại bài học.", "visual_mode": "SLIDE_STATIC"},
    ]

    cps = suggest_script_checkpoints(
        scenes=scenes, topic="QuickSort", max_checkpoints=2, llm_client=llm
    )
    assert [c["scene_index"] for c in cps] == [1, 2]
    assert cps[0]["source"] == "TEMPLATE"
    assert cps[0]["checkpoint"]["options"][cps[0]["checkpoint"]["correct_index"]] == "Vị trí [2]"
    assert cps[1]["source"] == "AI"
    assert cps[1]["checkpoint"]["correct_index"] == 1


def test_health_suggest_checkpoint_payload_handles_template_and_errors():
    payload, status = suggest_checkpoint_payload(
        {
            "mode": "scene",
            "scene_index": 1,
            "scene": {
                "visual_mode": "MANIM_TEMPLATE",
                "manim_template": "bubble_sort",
                "manim_params": {"array": [52, 18, 41, 9]},
            },
        }
    )
    assert status == 200
    assert payload["source"] == "TEMPLATE"
    assert payload["scene_index"] == 1
    assert payload["checkpoint"]["options"][payload["checkpoint"]["correct_index"]] == "52"

    err_payload, err_status = suggest_checkpoint_payload({"mode": "bad"})
    assert err_status == 400
    assert "error" in err_payload


def test_generate_video_script_auto_generates_and_enforces_middle_checkpoints():
    store = MagicMock()
    store.get_course.return_value = Ok(None)
    store.list_chunks.return_value = Ok(
        [
            StoredChunkMetadata(
                chunk_id="c1",
                document_id="doc-1",
                chunk_index=0,
                heading_path=("Quicksort",),
                page_number=2,
                content_text="QuickSort chia mảng quanh pivot; trường hợp xấu nhất khi pivot là min/max cho O(n^2).",
            ),
            StoredChunkMetadata(
                chunk_id="c2",
                document_id="doc-1",
                chunk_index=1,
                heading_path=("Optimization",),
                page_number=3,
                content_text="Randomized pivot và median-of-three giúp đạt trung bình O(n log n).",
            ),
        ]
    )
    store.record_llm_usage.return_value = Ok(None)

    valid_cp = lambda q: {
        "question": q,
        "options": ["O(n)", "O(n log n)", "O(n^2)"],
        "correct_index": 2,
        "explanation": "Do phân hoạch lệch 0 và n-1.",
    }
    scenes = [
        {
            "title": "Mở đầu",
            "slide_page": 2,
            "bullets": ["Giới thiệu QuickSort"],
            "narration": _valid_narration(45),
            # Cảnh 0 không được giữ checkpoint khi >= 3 cảnh
            "checkpoint": valid_cp("Câu hỏi ở cảnh mở đầu?"),
        },
        {
            "title": "Trường hợp xấu nhất",
            "slide_page": 2,
            "bullets": ["Pivot lệch hoàn toàn"],
            "narration": _valid_narration(45),
            "checkpoint": valid_cp("Độ phức tạp trường hợp xấu nhất là gì?"),
        },
        {
            "title": "Pivot ngẫu nhiên",
            "slide_page": 3,
            "bullets": ["Tránh lệch cây đệ quy"],
            "narration": _valid_narration(45),
            # Malformed checkpoint -> tự bỏ qua an toàn không làm gãy script
            "checkpoint": {"question": "Lỗi?", "options": ["Chỉ 1 phương án"], "correct_index": 9},
        },
        {
            "title": "Median of three",
            "slide_page": 3,
            "bullets": ["Lấy trung vị đầu-giữa-cuối"],
            "narration": _valid_narration(45),
            "checkpoint": valid_cp("Kỹ thuật nào chọn trung vị 3 phần tử?"),
        },
        {
            "title": "Tổng kết",
            "slide_page": 3,
            "bullets": ["Tóm tắt"],
            "narration": _valid_narration(45),
            # Cảnh cuối không được giữ checkpoint
            "checkpoint": valid_cp("Câu hỏi ở cảnh cuối?"),
        },
    ]

    writer = as_llm_client(MagicMock())
    writer.model_id = "deepseek-chat"
    writer.generate.return_value = Ok(json.dumps({"scenes": scenes}))

    verifier = as_llm_client(MagicMock())
    verifier.model_id = "gemini-2.5-flash"
    verifier.generate.return_value = Ok(
        json.dumps(
            {
                "verdicts": [
                    {"scene_index": i, "verdict": "supported", "reason": "Bám slide."}
                    for i in range(len(scenes))
                ]
            }
        )
    )

    uc = GenerateVideoScriptUseCase(
        metadata_store=store,
        llm_client=writer,
        llm_provider="deepseek",
        verifier=LlmRole(client=verifier, provider="gemini"),
    )
    res = uc.execute(
        GenerateVideoScriptRequest(
            course_id="course-1",
            micro_content_id="mc-1",
            document_id="doc-1",
            page_from=2,
            page_to=3,
            topic_title="QuickSort",
        )
    )
    assert res.is_ok()
    out_scenes = res.unwrap().script["scenes"]
    assert "checkpoint" not in out_scenes[0]
    assert "checkpoint" in out_scenes[1]
    assert "checkpoint" not in out_scenes[2]
    assert "checkpoint" in out_scenes[3]
    assert "checkpoint" not in out_scenes[4]
