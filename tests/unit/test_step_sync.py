"""Unit tests cho Chặng 2: bảng màu ấm, checkpoint timeline, tốc độ TTS và đồng bộ bước Manim."""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from document_chunk.shared.result import Ok
from tests.support import RecordingResultPublisher
from worker.services.manim_generator import (
    ManimGenerationResult,
    TEMPLATE_REGISTRY,
    validate_manim_source_code,
)
from worker.services.manim_step_sync import (
    build_template_step_plan,
    synthesize_step_synced_audio,
)
from worker.services.micro_content_subtitles import build_webvtt_and_timeline
from worker.services.slide_generator import SlideGenerator
from worker.services.tts_client import MockTtsClient, _sanitize_tts_rate
from worker.services.visual_style import (
    DARK_PALETTE,
    WARM_PALETTE,
    get_visual_palette,
    hex_to_rgb,
    normalize_theme,
)
from worker.use_cases.render_micro_content_video import (
    RenderMicroContentVideoRequest,
    RenderMicroContentVideoUseCase,
)


def _load_source(template_key: str, params: dict) -> str:
    return TEMPLATE_REGISTRY[template_key](params)


def test_visual_style_palettes_and_warm_slide(tmp_path: Path):
    assert normalize_theme(None) == "warm"
    assert normalize_theme("DARK") == "dark"
    assert normalize_theme("unknown-theme") == "warm"
    assert get_visual_palette("warm") == WARM_PALETTE
    assert get_visual_palette("dark") == DARK_PALETTE
    assert hex_to_rgb("#FAF6EE") == (250, 246, 238)

    slide_path = tmp_path / "warm_slide.png"
    out = SlideGenerator().generate_slide(
        title="Sắp xếp chèn",
        bullets=["Duyệt từ phần tử thứ hai", "Chèn khóa vào đúng vị trí"],
        output_path=str(slide_path),
        scene_index=1,
        total_scenes=3,
        theme="warm",
    )
    assert Path(out).exists()
    with Image.open(slide_path) as im:
        assert im.size == (1280, 720)
        # Góc trên cùng là nền kem ấm #FAF6EE
        assert im.getpixel((5, 5)) == (250, 246, 238)


@pytest.mark.parametrize(
    "template_key",
    ["insertion_sort", "merge_sort", "selection_sort", "bubble_sort", "quicksort"],
)
def test_all_five_templates_warm_camera_fast_forward_pass_ast_guard(template_key: str):
    arr = [23, 8, 45, 12, 30]
    steps = build_template_step_plan(template_key, {"array": arr, "fast_forward": True})
    assert steps is not None and len(steps) >= 3

    step_durs = [1.8 for _ in steps]
    src = _load_source(
        template_key,
        {
            "array": arr,
            "theme": "warm",
            "fast_forward": True,
            "focus_steps": [1, 2],
            "step_durations": step_durs,
        },
    )
    validation = validate_manim_source_code(src)
    assert validation.valid, f"{template_key} vi phạm AST Guard: {validation}"
    assert "class GeneratedScene(MovingCameraScene):" in src
    assert "'#FAF6EE'" in src
    assert "FAST_FORWARD = True" in src
    assert "def finish_step(" in src
    assert "def make_legend(" in src
    assert f"step_durs = {step_durs!r}" in src


def test_step_plans_handle_focus_fast_forward_and_bubble_early_break():
    # Bubble Sort trên mảng gần như đã sắp xếp [1, 2, 4, 3]:
    # Lượt 1 có hoán đổi (4, 3) -> [1, 2, 3, 4], lượt 2 không hoán đổi -> dừng sớm!
    bubble_steps = build_template_step_plan(
        "bubble_sort", {"array": [1, 2, 4, 3], "fast_forward": True}
    )
    assert bubble_steps is not None
    # Intro + 2 lượt (lượt 1 có swap, lượt 2 phát hiện đã sắp xếp) + Kết luận = 4 bước
    assert len(bubble_steps) == 4
    assert "Giới thiệu" in bubble_steps[0].label
    assert "Hoàn tất" in bubble_steps[-1].label

    # Insertion Sort [23, 78, 45, 8, 32, 56] có 5 lượt (k=1..5) + Intro + Hoàn tất = 7 bước
    ins_steps = build_template_step_plan(
        "insertion_sort",
        {"array": [23, 78, 45, 8, 32, 56], "focus_steps": [1, 3], "fast_forward": True},
    )
    assert ins_steps is not None
    assert len(ins_steps) == 7
    assert ins_steps[1].is_focus is True
    assert ins_steps[3].is_focus is True
    assert ins_steps[4].is_fast_forward is True
    assert ins_steps[1].rate == "-6%"
    assert ins_steps[4].rate == "+8%"

    # Selection Sort trên mảng độ dài 5 -> Intro + 4 lượt + Hoàn tất = 6 bước
    sel_steps = build_template_step_plan("selection_sort", {"array": [29, 10, 14, 37, 13]})
    assert sel_steps is not None
    assert len(sel_steps) == 6

    # Merge Sort 6 phần tử -> 4 bước mở đầu/chia/trộn + 6 bước đặt từng phần tử + Hoàn tất = 11 bước
    merge_steps = build_template_step_plan("merge_sort", {"array": [38, 27, 43, 3, 9, 82]})
    assert merge_steps is not None
    assert len(merge_steps) == 11

    # Quicksort 6 phần tử -> các phân hoạch có nhiều hơn 1 phần tử + intro + kết luận >= 4 bước
    qs_steps = build_template_step_plan("quicksort", {"array": [38, 12, 45, 7, 29, 21]})
    assert qs_steps is not None
    assert len(qs_steps) >= 4
    assert "Giới thiệu" in qs_steps[0].label
    assert "Hoàn tất" in qs_steps[-1].label

    assert build_template_step_plan("unknown_algo", {"array": [1, 2, 3]}) is None


def test_tts_rate_sanitizer_and_mock_client_duration_scaling(tmp_path: Path):
    assert _sanitize_tts_rate(None) == "+0%"
    assert _sanitize_tts_rate("-10%") == "-10%"
    assert _sanitize_tts_rate("15%") == "+15%"
    assert _sanitize_tts_rate("-99%") == "-25%"
    assert _sanitize_tts_rate("+80%") == "+25%"
    assert _sanitize_tts_rate("bad") == "+0%"

    tts = MockTtsClient()
    text = "Đây là câu giải thích thuật toán sắp xếp chèn từng bước một."
    d_slow = asyncio.run(tts.synthesize(text, str(tmp_path / "slow.mp3"), rate="-20%"))
    d_norm = asyncio.run(tts.synthesize(text, str(tmp_path / "norm.mp3"), rate="+0%"))
    d_fast = asyncio.run(tts.synthesize(text, str(tmp_path / "fast.mp3"), rate="+20%"))

    assert d_slow > d_norm > d_fast


def test_synthesize_step_synced_audio_produces_aligned_steps_and_cues(tmp_path: Path):
    steps = build_template_step_plan(
        "insertion_sort",
        {"array": [23, 78, 45, 8], "focus_steps": [2], "fast_forward": True},
    )
    assert steps is not None and len(steps) == 5

    tts = MockTtsClient()
    out_mp3 = tmp_path / "synced.mp3"
    result = asyncio.run(
        synthesize_step_synced_audio(
            tts_client=tts,
            steps=steps,
            work_dir=str(tmp_path / "parts"),
            output_audio_path=str(out_mp3),
        )
    )
    assert out_mp3.exists()
    assert len(result.step_durations_seconds) == len(steps)
    assert len(result.step_timings) == len(steps)
    assert result.total_duration_seconds > 0
    assert result.max_av_drift_ms <= 120
    assert len(result.cues) >= len(steps)
    # Cues tăng dần không chồng lấn ngược
    for i in range(1, len(result.cues)):
        assert result.cues[i].start_ms >= result.cues[i - 1].start_ms


def test_build_webvtt_and_timeline_preserves_valid_checkpoint_only():
    scenes = [
        {
            "title": "Cảnh 1",
            "narration": "Nội dung 1",
            "checkpoint": {
                "question": "Phần tử nào nhỏ nhất?",
                "options": ["8", "23", "45"],
                "correct_index": 0,
                "explanation": "8 nhỏ nhất trong đoạn còn lại.",
            },
        },
        {
            "title": "Cảnh 2",
            "narration": "Nội dung 2",
            "checkpoint": {
                "question": "Câu lỗi index",
                "options": ["A", "B"],
                "correct_index": 9,
            },
        },
    ]
    _, _, timeline = build_webvtt_and_timeline(scenes, [4000, 4000], [[], []])
    assert timeline[0]["checkpoint"] == {
        "question": "Phần tử nào nhỏ nhất?",
        "options": ["8", "23", "45"],
        "correct_index": 0,
        "explanation": "8 nhỏ nhất trong đoạn còn lại.",
    }
    assert "checkpoint" not in timeline[1]


def test_render_use_case_wires_step_durations_warm_theme_and_checkpoint():
    publisher = RecordingResultPublisher()
    file_storage = MagicMock()
    file_storage.upload.return_value = Ok("micro-content/c/m/ai-r.mp4")

    tts = MockTtsClient()
    slide_gen = SlideGenerator()

    captured_requests = []

    async def fake_generate_clip(req, out_path):
        captured_requests.append(req)
        Path(out_path).write_bytes(b"fake-manim-clip")
        return ManimGenerationResult(
            success=True,
            clip_path=out_path,
            tier_used="TEMPLATE",
            attempts=1,
            duration_seconds=req.target_duration_seconds,
        )

    manim_gen = MagicMock()
    manim_gen.generate_scene_clip = AsyncMock(side_effect=fake_generate_clip)

    async def fake_compose(scenes, work_dir, output_mp4_path):
        Path(output_mp4_path).write_bytes(b"final-mp4")
        return float(sum(s.duration_seconds for s in scenes))

    composer = MagicMock()
    composer.compose_video = AsyncMock(side_effect=fake_compose)

    use_case = RenderMicroContentVideoUseCase(
        result_publisher=publisher,
        file_storage=file_storage,
        tts_client=tts,
        slide_generator=slide_gen,
        video_composer=composer,
        manim_generator=manim_gen,
    )

    script = {
        "theme": "warm",
        "scenes": [
            {
                "title": "Minh họa Insertion Sort",
                "bullets": ["So sánh và dịch chuyển", "Chèn khóa vào vị trí đúng"],
                "narration": "Cùng xem thuật toán Insertion Sort hoạt động.",
                "visual_mode": "MANIM_TEMPLATE",
                "manim_template": "insertion_sort",
                "manim_params": {"array": [23, 78, 45, 8], "fast_forward": True},
                "checkpoint": {
                    "question": "Khi key = 8, số phần tử dịch phải là bao nhiêu?",
                    "options": ["1", "2", "3"],
                    "correct_index": 2,
                    "explanation": "Cả 23, 45 và 78 đều lớn hơn 8.",
                },
            }
        ],
    }

    req = RenderMicroContentVideoRequest(
        micro_content_id="22222222-2222-4222-8222-222222222222",
        course_id="33333333-3333-4333-8333-333333333333",
        asset_id="55555555-5555-4555-8555-555555555555",
        render_id="66666666-6666-4666-8666-666666666666",
        script=script,
        source_event_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaac1",
    )

    res = asyncio.run(use_case.execute(req))
    assert res.is_ok()
    assert len(captured_requests) == 1
    manim_req = captured_requests[0]
    assert manim_req.template_params is not None
    assert manim_req.template_params["theme"] == "warm"
    assert manim_req.template_params["fast_forward"] is True
    assert len(manim_req.template_params["step_durations"]) == 5

    assert len(publisher.envelopes) == 1
    payload = publisher.envelopes[0]["payload"]
    assert payload["status"] == "READY"
    assert payload["scene_timeline"][0]["checkpoint"]["correct_index"] == 2
