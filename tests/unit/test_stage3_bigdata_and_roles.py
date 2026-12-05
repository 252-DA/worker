"""Unit tests cho Chặng 3: 2 mẫu Big Data (Reservoir Sampling & MapReduce) và vai trò cảnh sư phạm."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

from document_chunk.domain.ports.metadata_store import StoredChunkMetadata
from document_chunk.shared.result import Ok
from tests.support import as_llm_client
from worker.llm_role import LlmRole
from worker.services.checkpoint_suggester import build_template_checkpoint
from worker.services.manim_generator import (
    TEMPLATE_REGISTRY,
    format_template_catalog_for_prompt,
    validate_manim_source_code,
)
from worker.services.manim_step_sync import (
    build_template_step_plan,
    synthesize_step_synced_audio,
)
from worker.services.tts_client import MockTtsClient
from worker.use_cases.generate_video_script import (
    GenerateVideoScriptRequest,
    GenerateVideoScriptUseCase,
)


def _valid_narration(words: int = 45) -> str:
    base = (
        "Mình cùng xem cách luồng dữ liệu chạy qua hộp mẫu cố định năm phần tử "
        "để giữ mẫu đại diện công bằng mà không tốn bộ nhớ"
    )
    toks = base.split()
    out: list[str] = []
    while len(out) < words:
        out.extend(toks)
    return " ".join(out[:words]) + "."


def test_bigdata_templates_pass_ast_guard_and_step_counts():
    # Reservoir Sampling: 6 bước (0..5)
    rs_params = {
        "k": 5,
        "theme": "warm",
        "fast_forward": True,
        "step_durations": [2.0, 2.2, 3.0, 1.8, 2.8, 1.6],
    }
    rs_src = TEMPLATE_REGISTRY["reservoir_sampling"](rs_params)
    rs_val = validate_manim_source_code(rs_src)
    assert rs_val.valid, f"reservoir_sampling lỗi AST: {rs_val}"
    assert "class GeneratedScene(MovingCameraScene):" in rs_src
    assert "'#FAF6EE'" in rs_src
    assert "finish_step(5" in rs_src

    rs_steps = build_template_step_plan("reservoir_sampling", rs_params)
    assert rs_steps is not None and len(rs_steps) == 6
    assert rs_steps[2].is_focus is True
    assert rs_steps[3].is_fast_forward is True
    assert rs_steps[4].is_focus is True

    # MapReduce WordCount: 5 bước (0..4)
    mr_params = {
        "lines": ["spark data", "spark stream"],
        "theme": "warm",
        "step_durations": [2.0, 2.2, 2.8, 2.0, 1.6],
    }
    mr_src = TEMPLATE_REGISTRY["mapreduce_flow"](mr_params)
    mr_val = validate_manim_source_code(mr_src)
    assert mr_val.valid, f"mapreduce_flow lỗi AST: {mr_val}"
    assert "class GeneratedScene(MovingCameraScene):" in mr_src
    assert "finish_step(4" in mr_src

    mr_steps = build_template_step_plan("mapreduce_flow", mr_params)
    assert mr_steps is not None and len(mr_steps) == 5
    assert mr_steps[2].is_focus is True

    catalog_text = format_template_catalog_for_prompt()
    assert "reservoir_sampling" in catalog_text
    assert "mapreduce_flow" in catalog_text


def test_bigdata_template_checkpoints_are_exact():
    cp_rs = build_template_checkpoint("reservoir_sampling", {"k": 5})
    assert cp_rs is not None
    assert cp_rs["options"][cp_rs["correct_index"]] == "5/6"

    cp_mr = build_template_checkpoint("mapreduce_flow", {"lines": ["spark data", "spark stream"]})
    assert cp_mr is not None
    assert "spark" in cp_mr["options"][cp_mr["correct_index"]]


def test_bigdata_step_sync_audio_aligns_without_drift(tmp_path: Path):
    tts = MockTtsClient()
    for tpl_name, params, expected_len in (
        ("reservoir_sampling", {"k": 5, "fast_forward": True}, 6),
        ("mapreduce_flow", {"lines": ["spark data", "spark stream"]}, 5),
    ):
        steps = build_template_step_plan(tpl_name, params)
        assert steps is not None and len(steps) == expected_len
        out_mp3 = tmp_path / f"{tpl_name}.mp3"
        sync_res = asyncio.run(
            synthesize_step_synced_audio(
                tts_client=tts,
                steps=steps,
                work_dir=str(tmp_path / f"parts_{tpl_name}"),
                output_audio_path=str(out_mp3),
            )
        )
        assert out_mp3.exists()
        assert len(sync_res.step_durations_seconds) == expected_len
        assert sync_res.max_av_drift_ms <= 120


def test_generate_video_script_parses_role_template_and_prioritizes_predict_checkpoints():
    store = MagicMock()
    store.get_course.return_value = Ok(None)
    store.list_chunks.return_value = Ok(
        [
            StoredChunkMetadata(
                chunk_id="c1",
                document_id="doc-bd",
                chunk_index=0,
                heading_path=("Streaming",),
                page_number=2,
                content_text="Reservoir sampling giữ k phần tử đầu và thay thế với xác suất s/n.",
            ),
            StoredChunkMetadata(
                chunk_id="c2",
                document_id="doc-bd",
                chunk_index=1,
                heading_path=("Proof",),
                page_number=3,
                content_text="Xác suất sống sót s/n nhân n/(n+1) bằng s/(n+1).",
            ),
        ]
    )
    store.record_llm_usage.return_value = Ok(None)

    cp = lambda q: {
        "question": q,
        "options": ["1/6", "1/2", "5/6"],
        "correct_index": 2,
        "explanation": "Giữ với xác suất s/n = 5/6.",
    }
    scenes = [
        {
            "role": "hook",
            "title": "Bài toán luồng tweet",
            "slide_page": 2,
            "bullets": ["Hộp nhớ chỉ có 5 ô"],
            "narration": _valid_narration(45),
            "manim_template": None,
        },
        {
            "role": "explain",
            "title": "Cách lấy mẫu tỉ lệ",
            "slide_page": 2,
            "bullets": ["Giữ 1 trong 10 dễ phình"],
            "narration": _valid_narration(45),
            "checkpoint": cp("Checkpoint phụ không ưu tiên?"),
        },
        {
            "role": "predict",
            "title": "Tweet thứ 6 đi tới",
            "slide_page": 2,
            "bullets": ["Xác suất giữ phần tử 6"],
            "narration": _valid_narration(45),
            "checkpoint": cp("Xác suất giữ tweet thứ 6?"),
        },
        {
            "role": "reveal",
            "title": "Minh họa Reservoir Sampling",
            "slide_page": 3,
            "bullets": ["Thay thế ngẫu nhiên 1 ô"],
            "narration": _valid_narration(45),
            "manim_template": "reservoir_sampling",
            "checkpoint": cp("Checkpoint phụ 2?"),
        },
        {
            "role": "predict",
            "title": "Kiểm chứng công bằng",
            "slide_page": 3,
            "bullets": ["s/n nhân n/(n+1)"],
            "narration": _valid_narration(45),
            "checkpoint": cp("Xác suất sau bước n+1?"),
        },
        {
            "role": "recap",
            "title": "Tổng kết công thức",
            "slide_page": 3,
            "bullets": ["Mọi phần tử xác suất s/n"],
            "narration": _valid_narration(45),
            "manim_template": "non_existent_template",
        },
    ]

    writer = as_llm_client(MagicMock())
    writer.model_id = "gemini-2.5-flash"
    writer.generate.return_value = Ok(json.dumps({"scenes": scenes}))

    verifier = as_llm_client(MagicMock())
    verifier.model_id = "gemini-flash-lite"
    verifier.generate.return_value = Ok(
        json.dumps(
            {
                "verdicts": [
                    {"scene_index": i, "verdict": "supported", "reason": "OK"}
                    for i in range(len(scenes))
                ]
            }
        )
    )

    uc = GenerateVideoScriptUseCase(
        metadata_store=store,
        llm_client=writer,
        llm_provider="gemini",
        verifier=LlmRole(client=verifier, provider="gemini"),
    )
    res = uc.execute(
        GenerateVideoScriptRequest(
            course_id="course-bd",
            micro_content_id="mc-bd",
            document_id="doc-bd",
            page_from=2,
            page_to=3,
            topic_title="Reservoir Sampling",
        )
    )
    assert res.is_ok()
    out_scenes = res.unwrap().script["scenes"]
    assert out_scenes[0]["role"] == "hook"
    assert out_scenes[3]["visual_mode"] == "MANIM_TEMPLATE"
    assert out_scenes[3]["manim_template"] == "reservoir_sampling"
    assert "manim_template" not in out_scenes[5]
    # Ưu tiên giữ 2 checkpoint ở các cảnh role='predict' (index 2 và 4)
    assert "checkpoint" not in out_scenes[1]
    assert "checkpoint" in out_scenes[2]
    assert "checkpoint" not in out_scenes[3]
    assert "checkpoint" in out_scenes[4]


def test_assign_default_scene_roles_fallback_when_llm_omits_role():
    store = MagicMock()
    store.get_course.return_value = Ok(None)
    store.list_chunks.return_value = Ok(
        [
            StoredChunkMetadata(
                chunk_id="c1",
                document_id="doc-fb",
                chunk_index=0,
                heading_path=("MapReduce",),
                page_number=1,
                content_text="MapReduce chia tác vụ thành pha Map, Shuffle và Reduce.",
            ),
        ]
    )
    store.record_llm_usage.return_value = Ok(None)

    cp = {
        "question": "Pha nào gom các cặp cùng khóa?",
        "options": ["Map", "Shuffle", "Split"],
        "correct_index": 1,
        "explanation": "Shuffle gom cùng khóa về cùng reducer.",
    }
    scenes = [
        {"title": "Mở bài MapReduce", "slide_page": 1, "bullets": ["Bài toán word count"], "narration": _valid_narration(45)},
        {"title": "Dự đoán pha gom", "slide_page": 1, "bullets": ["Cùng key về đâu?"], "narration": _valid_narration(45), "checkpoint": cp},
        {"title": "Chạy mô phỏng luồng", "slide_page": 1, "bullets": ["Input -> Map -> Reduce"], "narration": _valid_narration(45), "manim_template": "mapreduce_flow"},
        {"role": "reveal", "title": "Giữ nguyên role LLM chọn", "slide_page": 1, "bullets": ["Không ghi đè role hợp lệ"], "narration": _valid_narration(45)},
        {"title": "Tóm tắt bài học", "slide_page": 1, "bullets": ["3 pha chính"], "narration": _valid_narration(45)},
    ]

    writer = as_llm_client(MagicMock())
    writer.model_id = "gemini-2.5-flash"
    writer.generate.return_value = Ok(json.dumps({"scenes": scenes}))

    verifier = as_llm_client(MagicMock())
    verifier.model_id = "gemini-flash-lite"
    verifier.generate.return_value = Ok(
        json.dumps({"verdicts": [{"scene_index": i, "verdict": "supported", "reason": "OK"} for i in range(len(scenes))]})
    )

    uc = GenerateVideoScriptUseCase(
        metadata_store=store,
        llm_client=writer,
        llm_provider="gemini",
        verifier=LlmRole(client=verifier, provider="gemini"),
    )
    res = uc.execute(
        GenerateVideoScriptRequest(
            course_id="course-fb",
            micro_content_id="mc-fb",
            document_id="doc-fb",
            page_from=1,
            page_to=1,
            topic_title="MapReduce Fallback Roles",
        )
    )
    assert res.is_ok()
    out_scenes = res.unwrap().script["scenes"]
    assert [sc["role"] for sc in out_scenes] == ["hook", "predict", "reveal", "reveal", "recap"]

    # Trường hợp chỉ có 1 cảnh và LLM bỏ sót role -> fallback "explain"
    single_writer = as_llm_client(MagicMock())
    single_writer.model_id = "gemini-2.5-flash"
    single_writer.generate.return_value = Ok(
        json.dumps({"scenes": [{"title": "Cảnh duy nhất", "slide_page": 1, "bullets": ["Ý chính"], "narration": _valid_narration(45)}]})
    )
    single_verifier = as_llm_client(MagicMock())
    single_verifier.model_id = "gemini-flash-lite"
    single_verifier.generate.return_value = Ok(json.dumps({"verdicts": [{"scene_index": 0, "verdict": "supported", "reason": "OK"}]}))
    uc_single = GenerateVideoScriptUseCase(
        metadata_store=store,
        llm_client=single_writer,
        llm_provider="gemini",
        verifier=LlmRole(client=single_verifier, provider="gemini"),
    )
    res_single = uc_single.execute(
        GenerateVideoScriptRequest(
            course_id="course-fb",
            micro_content_id="mc-fb-1",
            document_id="doc-fb",
            page_from=1,
            page_to=1,
            topic_title="Single Scene",
        )
    )
    assert res_single.is_ok()
    assert res_single.unwrap().script["scenes"][0]["role"] == "explain"
