import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

worker_dir = Path("/app/worker")
packages_ai_dir = Path("/app/packages-ai/src")
ai_sdk_dir = Path("/app/ai-sdk/src")
for p in (worker_dir, packages_ai_dir, ai_sdk_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from document_chunk.shared.result import Ok
from worker.use_cases.render_micro_content_video import (
    RenderMicroContentVideoRequest,
    RenderMicroContentVideoUseCase,
)


class DummyPublisher:
    def __init__(self):
        self.envelopes = []

    async def publish(self, kind, payload, *, result_id, source_event_id=None):
        self.envelopes.append({"kind": kind, "payload": payload, "result_id": result_id})
        return "msg-123"


async def test_fallback_when_manim_clip_missing():
    print("[TEST 1] Kiểm tra cơ chế Fallback khi clip Manim không tồn tại...")

    file_storage = MagicMock()
    file_storage.upload.return_value = Ok("test-video.mp4")
    file_storage.download.return_value = Ok(None)

    tts_client = MagicMock()
    tts_client.synthesize = AsyncMock(return_value=4.0)

    slide_gen = MagicMock()
    slide_gen.generate_slide.return_value = "slide.png"

    async def fake_compose(scenes, work_dir, output_mp4_path):
        Path(output_mp4_path).write_bytes(b"mp4-data")
        return 8.0

    video_composer = MagicMock()
    video_composer.compose_video = AsyncMock(side_effect=fake_compose)
    video_composer.compose_video_with_timeline = AsyncMock(
        return_value=MagicMock(duration_seconds=8.0, scene_durations_seconds=[4.0, 4.0])
    )

    publisher = DummyPublisher()

    use_case = RenderMicroContentVideoUseCase(
        result_publisher=publisher,
        file_storage=file_storage,
        tts_client=tts_client,
        slide_generator=slide_gen,
        video_composer=video_composer,
    )

    # Kịch bản 2 cảnh: Cảnh 1 Slide tĩnh, Cảnh 2 MANIM_CUSTOM nhưng clip không tồn tại
    script = {
        "scenes": [
            {
                "title": "Cảnh 1: Khái niệm",
                "narration": "Nguyên lý chèn trực tiếp.",
                "visual_mode": "SLIDE_STATIC"
            },
            {
                "title": "Cảnh 2: Hoạt họa mảng",
                "narration": "Mô phỏng chèn phần tử.",
                "visual_mode": "MANIM_CUSTOM",
                "manim_clip_key": "non_existent_key_12345.mp4"
            }
        ]
    }

    req = RenderMicroContentVideoRequest(
        micro_content_id="22222222-2222-4222-8222-222222222222",
        course_id="33333333-3333-4333-8333-333333333333",
        asset_id="55555555-5555-4555-8555-555555555555",
        render_id="66666666-6666-4666-8666-666666666666",
        script=script,
    )

    res = await use_case.execute(req)
    assert res.is_ok(), f"Render thất bại: {res.error}"
    data = res.unwrap()

    print(f"  + Render hoàn tất: {data.video_object_key}")
    print(f"  + fallback_used:   {data.fallback_used}")
    print(f"  + fallback_reason: {data.fallback_reason}")
    print(f"  + fallbacks list:  {data.fallbacks}")

    assert data.fallback_used is True, "Phải ghi nhận fallback_used = True"
    assert len(data.fallbacks) == 1, "Phải có đúng 1 cảnh fallback"
    assert data.fallbacks[0]["scene_index"] == 1
    assert data.fallbacks[0]["fallback_mode"] == "SLIDE_STATIC"
    print("  -> PASSED: Cơ chế Fallback hoạt động hoàn hảo, hệ thống an toàn 100%!")


async def test_google_tts_fallback_is_recorded_in_fallbacks(tmp_path: Path):
    import sys
    from worker.services import tts_client as tts_mod
    from worker.services.tts_client import EdgeTtsClient, SynthesisResult

    async def fake_fail(*args, **kwargs):
        raise RuntimeError("NoAudioReceived")

    class FakeCommunicate:
        def __init__(self, *args, **kwargs):
            pass

        async def stream(self):
            raise RuntimeError("NoAudioReceived")
            yield {}

    fake_edge_mod = MagicMock(Communicate=FakeCommunicate)
    old_mod = sys.modules.get("edge_tts")
    sys.modules["edge_tts"] = fake_edge_mod
    try:
        orig_fetch = tts_mod._fetch_google_tts_mp3
        tts_mod._fetch_google_tts_mp3 = lambda text, lang="vi": b"FAKE_MP3"
        try:
            client = EdgeTtsClient(allow_fallback=False, allow_google_fallback=True, max_retries_per_voice=1)
            client._measure_duration = AsyncMock(return_value=3.2)  # type: ignore[method-assign]
            synth = await client.synthesize_with_cues("Nội dung test", str(tmp_path / "a.mp3"))
        finally:
            tts_mod._fetch_google_tts_mp3 = orig_fetch
    finally:
        if old_mod is None:
            sys.modules.pop("edge_tts", None)
        else:
            sys.modules["edge_tts"] = old_mod

    assert isinstance(synth, SynthesisResult)
    assert synth.fallback_used is True
    assert synth.provider == "google_translate_tts"

    file_storage = MagicMock()
    file_storage.upload.return_value = Ok("test-video.mp4")

    class DummyTtsClient:
        async def synthesize_with_cues(self, text: str, output_path: str, voice: str = "vi-VN-HoaiMyNeural"):
            return synth

        async def synthesize(self, text: str, output_path: str, voice: str = "vi-VN-HoaiMyNeural") -> float:
            return synth.duration_seconds

    class DummySlideGenerator:
        width = 1280
        height = 720

        def generate_slide(self, title: str, bullets, output_path: str, **kwargs) -> str:
            Path(output_path).write_bytes(b"PNG")
            return output_path

    class DummyComposer:
        async def compose_video_with_timeline(self, scenes, work_dir: str, output_mp4_path: str):
            Path(output_mp4_path).write_bytes(b"mp4-data")
            return MagicMock(duration_seconds=3.6, scene_durations_seconds=[3.6])

    publisher = DummyPublisher()
    use_case = RenderMicroContentVideoUseCase(
        result_publisher=publisher,
        file_storage=file_storage,
        tts_client=DummyTtsClient(),  # type: ignore[arg-type]
        slide_generator=DummySlideGenerator(),  # type: ignore[arg-type]
        video_composer=DummyComposer(),  # type: ignore[arg-type]
    )
    req = RenderMicroContentVideoRequest(
        micro_content_id="22222222-2222-4222-8222-222222222222",
        course_id="33333333-3333-4333-8333-333333333333",
        asset_id="55555555-5555-4555-8555-555555555555",
        render_id="66666666-6666-4666-8666-666666666666",
        script={"scenes": [{"title": "Cảnh 1", "narration": "Nội dung test", "visual_mode": "SLIDE_STATIC"}]},
    )
    res = await use_case.execute(req)
    assert res.is_ok()
    data = res.unwrap()
    assert data.fallback_used is True
    assert data.fallbacks and data.fallbacks[0]["error_category"] == "TTS_FALLBACK"
    assert data.fallbacks[0]["fallback_mode"] == "TTS_GOOGLE_TRANSLATE_TTS"


if __name__ == "__main__":
    asyncio.run(test_fallback_when_manim_clip_missing())
