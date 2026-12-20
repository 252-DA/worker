"""Gợi ý tự động Điểm dừng dự đoán giữa video (In-Video Checkpoint) từ template hoặc LLM."""
from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from document_chunk.application.services.structured_output import generate_structured_payload
from document_chunk.domain.ports.llm_client import ILLMClient, LLMUsage
from document_chunk.shared.logger import get_logger
from worker.prompts._common import json_system
from worker.services.manim_generator import (
    _sanitize_focus_steps,
    _sanitize_int_array,
    pick_insertion_focus_passes,
    sanitize_mapreduce_lines,
    sanitize_reservoir_params,
)

logger = get_logger(__name__)

_DEFAULT_TEMPLATE_ARRAYS: dict[str, list[int]] = {
    "insertion_sort": [23, 78, 45, 8, 32, 56],
    "straight_insertion_sort": [23, 78, 45, 8, 32, 56],
    "merge_sort": [38, 27, 43, 3, 9, 82],
    "selection_sort": [29, 10, 14, 37, 13, 8],
    "bubble_sort": [52, 18, 41, 9, 33, 24],
    "quicksort": [38, 12, 45, 7, 29, 21],
    "quick_sort": [38, 12, 45, 7, 29, 21],
}


def _strip_md(text: str) -> str:
    cleaned = re.sub(r"https?://\S+", "", text or "")
    cleaned = re.sub(r"[*_`#>]+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class _CheckpointSchema(BaseModel):
    question: str
    options: list[str]
    correct_index: int = 0
    explanation: str = ""

    @field_validator("question")
    @classmethod
    def _clean_question(cls, value: str) -> str:
        q = _strip_md(value)
        if not q:
            raise ValueError("question must not be empty")
        return q[:300]

    @field_validator("options")
    @classmethod
    def _clean_options(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for raw in values:
            item = _strip_md(str(raw or ""))[:200]
            if item and item not in seen:
                seen.add(item)
                out.append(item)
        if len(out) < 2:
            raise ValueError("checkpoint must have at least 2 distinct options")
        return out[:4]

    @field_validator("explanation")
    @classmethod
    def _clean_explanation(cls, value: str) -> str:
        return _strip_md(value)[:400]

    @model_validator(mode="after")
    def _check_index(self) -> "_CheckpointSchema":
        if not (0 <= self.correct_index < len(self.options)):
            raise ValueError("correct_index out of range")
        return self


class _IndexedCheckpointSchema(BaseModel):
    scene_index: int = Field(ge=0)
    checkpoint: _CheckpointSchema


class _BatchCheckpointPayload(BaseModel):
    checkpoints: list[_IndexedCheckpointSchema] = Field(min_length=1, max_length=4)


def _to_cp_dict(cp: _CheckpointSchema) -> dict[str, Any]:
    out: dict[str, Any] = {
        "question": cp.question,
        "options": list(cp.options),
        "correct_index": int(cp.correct_index),
    }
    if cp.explanation:
        out["explanation"] = cp.explanation
    return out


def _pick_distinct_index_options(correct_idx: int, n: int, *, language: str = "vi") -> tuple[list[str], int]:
    is_en = str(language or "vi").strip().lower().startswith("en")
    candidates = [correct_idx]
    for offset in (1, -1, 2, -2, 3, -3):
        if len(candidates) >= 4:
            break
        c = correct_idx + offset
        if 0 <= c < n and c not in candidates:
            candidates.append(c)
    for idx in range(n):
        if len(candidates) >= 4:
            break
        if idx not in candidates:
            candidates.append(idx)
    ordered = sorted(candidates)
    prefix = "Index" if is_en else "Vị trí"
    options = [f"{prefix} [{i}]" for i in ordered]
    return options, ordered.index(correct_idx)


def _pick_distinct_value_options(correct_val: int, arr: list[int]) -> tuple[list[str], int]:
    vals: list[int] = [correct_val]
    for x in arr:
        if x not in vals:
            vals.append(x)
        if len(vals) == 4:
            break
    probe = correct_val + 1
    while len(vals) < 3:
        if probe not in vals:
            vals.append(probe)
        probe += 1
    ordered = sorted(vals)
    options = [str(v) for v in ordered]
    return options, ordered.index(correct_val)


def build_template_checkpoint(
    template_name: str | None,
    params: dict[str, Any] | None = None,
    *,
    language: str | None = None,
) -> dict[str, Any] | None:
    """Sinh câu hỏi dự đoán chính xác 100% theo trạng thái dữ liệu cho 7 mẫu thuật toán/luồng."""
    key = str(template_name or "").strip().lower()
    clean_params = params if isinstance(params, dict) else {}
    eff_lang = str(language or clean_params.get("language") or "vi").strip().lower()
    is_en = eff_lang.startswith("en")

    if key in ("reservoir_sampling", "stream_sampling"):
        k, stream_items, _ = sanitize_reservoir_params(clean_params)
        next_lbl = stream_items[k]
        opts = [f"1/{k + 1}", "1/2", f"{k}/{k + 1}", f"1/{k}"]
        if is_en:
            return {
                "question": f"When item {next_lbl} (the {k + 1}th item in the stream) reaches a reservoir of size {k}, what probability keeps the sample fair?",
                "options": opts,
                "correct_index": 2,
                "explanation": f"To give all n = {k + 1} items equal probability {k}/{k + 1}, keep item {k + 1} with probability {k}/{k + 1} and replace a random slot.",
            }
        return {
            "question": f"Khi phần tử {next_lbl} (thứ {k + 1} trong luồng) đi tới hộp mẫu kích thước {k}, xác suất giữ lại phần tử này là bao nhiêu để mẫu vẫn công bằng?",
            "options": opts,
            "correct_index": 2,
            "explanation": f"Để mọi phần tử trong n = {k + 1} phần tử đều có xác suất nằm trong hộp bằng {k}/{k + 1}, ta giữ phần tử thứ {k + 1} với xác suất {k}/{k + 1} rồi thay thế ngẫu nhiên 1 ô trong hộp.",
        }

    if key in ("mapreduce_flow", "mapreduce"):
        lines = sanitize_mapreduce_lines(clean_params)
        counts: dict[str, int] = {}
        for ln in lines:
            for w in ln.split():
                counts[w] = counts.get(w, 0) + 1
        words_sorted = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        hot_word, hot_cnt = words_sorted[0] if words_sorted else ("spark", 2)
        correct_ans = f"{hot_word}: { [1] * hot_cnt }"
        distractors = [f"{w}: { [1] * c }" for w, c in words_sorted[1:3]]
        while len(distractors) < 2:
            distractors.append(f"{hot_word}: {[1]}")
        fallback_opt = (
            "Merge all words into a single combined list"
            if is_en
            else "Tổng hợp tất cả các từ thành 1 danh sách chung"
        )
        opts = [distractors[0], correct_ans, fallback_opt]
        if len(distractors) > 1 and distractors[1] not in opts:
            opts.append(distractors[1])
        if is_en:
            return {
                "question": f"During Shuffle on input {lines}, how is the most frequent key ('{hot_word}') grouped before Reduce?",
                "options": opts[:4],
                "correct_index": 1,
                "explanation": f"Shuffle groups every (key, value) pair sharing key '{hot_word}' ({hot_cnt} occurrences) together for Reduce to sum.",
            }
        return {
            "question": f"Ở bước Shuffle với đầu vào {lines}, khóa xuất hiện nhiều nhất ('{hot_word}') được gom thành nhóm nào trước khi sang Reduce?",
            "options": opts[:4],
            "correct_index": 1,
            "explanation": f"Shuffle gom các cặp (khóa, giá trị) có cùng khóa '{hot_word}' ({hot_cnt} lần) về cùng một nút để Reduce cộng tổng.",
        }

    if key not in _DEFAULT_TEMPLATE_ARRAYS:
        return None
    arr = _sanitize_int_array(clean_params.get("array"), default=_DEFAULT_TEMPLATE_ARRAYS[key])
    n = len(arr)

    if key in ("insertion_sort", "straight_insertion_sort"):
        focus_set = _sanitize_focus_steps(clean_params.get("focus_steps")) or pick_insertion_focus_passes(arr)
        focus_pass = min(focus_set) if focus_set else 1
        focus_pass = max(1, min(n - 1, focus_pass))
        sim = list(arr)
        target_idx = focus_pass
        key_val = sim[focus_pass]
        shifts = 0
        for cur in range(1, focus_pass + 1):
            k_val = sim[cur]
            w = cur - 1
            cur_shifts = 0
            while w >= 0 and sim[w] > k_val:
                sim[w + 1] = sim[w]
                cur_shifts += 1
                w -= 1
            sim[w + 1] = k_val
            if cur == focus_pass:
                key_val = k_val
                target_idx = w + 1
                shifts = cur_shifts
        options, correct_index = _pick_distinct_index_options(target_idx, n, language=eff_lang)
        if is_en:
            explanation = (
                f"In pass {focus_pass}, key {key_val} is smaller than {shifts} preceding element(s), shifting them right and inserting at index [{target_idx}]."
                if shifts > 0
                else f"In pass {focus_pass}, no preceding element is larger than {key_val}, so it stays at index [{target_idx}]."
            )
            return {
                "question": f"In Insertion Sort on {arr}, when inspecting key = {key_val} in pass {focus_pass}, at which index is it inserted?",
                "options": options,
                "correct_index": correct_index,
                "explanation": explanation,
            }
        explanation = (
            f"Ở lượt {focus_pass}, khóa {key_val} nhỏ hơn {shifts} phần tử đứng trước nên dời chúng sang phải và chèn vào vị trí [{target_idx}]."
            if shifts > 0
            else f"Ở lượt {focus_pass}, phần tử đứng trước không lớn hơn {key_val} nên {key_val} giữ nguyên ở vị trí [{target_idx}]."
        )
        return {
            "question": f"Trong Insertion Sort trên mảng {arr}, khi xét key = {key_val} ở lượt {focus_pass}, phần tử này sẽ được chèn vào chỉ số nào?",
            "options": options,
            "correct_index": correct_index,
            "explanation": explanation,
        }

    if key == "selection_sort":
        min_idx = min(range(n), key=lambda i: arr[i])
        min_val = arr[min_idx]
        options, correct_index = _pick_distinct_value_options(min_val, arr)
        if is_en:
            return {
                "question": f"On the first pass of Selection Sort over {arr}, which minimum value is selected to move to index [0]?",
                "options": options,
                "correct_index": correct_index,
                "explanation": f"Scanning {arr}, the smallest value is {min_val} at index [{min_idx}], so it swaps to index [0].",
            }
        return {
            "question": f"Ở lượt đầu tiên của Selection Sort trên mảng {arr}, giá trị nào nhỏ nhất được chọn để đưa về vị trí [0]?",
            "options": options,
            "correct_index": correct_index,
            "explanation": f"Quét toàn bộ mảng {arr}, phần tử nhỏ nhất là {min_val} tại chỉ số [{min_idx}], nên ta đổi nó về vị trí [0].",
        }

    if key == "bubble_sort":
        max_val = max(arr)
        sim = list(arr)
        swaps = 0
        for j in range(n - 1):
            if sim[j] > sim[j + 1]:
                sim[j], sim[j + 1] = sim[j + 1], sim[j]
                swaps += 1
        options, correct_index = _pick_distinct_value_options(max_val, arr)
        if is_en:
            return {
                "question": f"After the first pass of Bubble Sort on {arr}, which element bubbles up to the final index [{n - 1}]?",
                "options": options,
                "correct_index": correct_index,
                "explanation": f"After {swaps} adjacent swaps in pass 1, the maximum value {max_val} reaches index [{n - 1}].",
            }
        return {
            "question": f"Sau lượt duyệt đầu tiên của Bubble Sort trên mảng {arr}, phần tử nào sẽ nổi lên đúng vị trí cuối [{n - 1}]?",
            "options": options,
            "correct_index": correct_index,
            "explanation": f"Qua {swaps} lần đổi chỗ cặp kề nhau ở lượt 1, phần tử lớn nhất là {max_val} được đẩy về vị trí cuối [{n - 1}].",
        }

    if key == "merge_sort":
        mid = n // 2
        left_vals = sorted(arr[:mid])
        right_vals = sorted(arr[mid:])
        lv, rv = left_vals[0], right_vals[0]
        first_pick = min(lv, rv)
        pool = [first_pick, lv, rv]
        if len(left_vals) > 1:
            pool.append(left_vals[1])
        if len(right_vals) > 1:
            pool.append(right_vals[1])
        pool.extend(arr)
        options, correct_index = _pick_distinct_value_options(first_pick, pool)
        if is_en:
            return {
                "question": f"When merging the sorted halves {left_vals} and {right_vals} in Merge Sort, which value enters the output array first?",
                "options": options,
                "correct_index": correct_index,
                "explanation": f"Comparing the fronts {lv} (left) and {rv} (right), the smaller value {first_pick} is chosen first.",
            }
        return {
            "question": f"Khi trộn hai nửa đã sắp xếp {left_vals} và {right_vals} trong Merge Sort, giá trị nào được đưa xuống mảng kết quả đầu tiên?",
            "options": options,
            "correct_index": correct_index,
            "explanation": f"So sánh hai đầu {lv} (nửa trái) và {rv} (nửa phải): số nhỏ hơn là {first_pick} được chọn trước.",
        }

    # quicksort / quick_sort (Lomuto)
    pivot_val = arr[-1]
    p_idx = sum(1 for x in arr[:-1] if x <= pivot_val)
    options, correct_index = _pick_distinct_index_options(p_idx, n, language=eff_lang)
    le_count = p_idx
    if is_en:
        return {
            "question": f"In QuickSort Lomuto partition on {arr} (pivot = {pivot_val} at the end), at which index does the pivot land after the first partition?",
            "options": options,
            "correct_index": correct_index,
            "explanation": f"{le_count} element(s) <= {pivot_val} move left, placing pivot {pivot_val} at final index [{p_idx}].",
        }
    return {
        "question": f"Với QuickSort phân hoạch Lomuto trên mảng {arr} (chọn pivot = {pivot_val} ở cuối), sau phân hoạch đầu tiên pivot đứng ở chỉ số nào?",
        "options": options,
        "correct_index": correct_index,
        "explanation": f"Có {le_count} phần tử nhỏ hơn hoặc bằng {pivot_val} được dồn sang trái, nên pivot {pivot_val} nằm đúng tại vị trí [{p_idx}].",
    }


def _record_usage(
    metadata_store: Any,
    *,
    llm_client: ILLMClient,
    llm_provider: str,
    use_case: str,
    status: str,
    latency_ms: int,
    trace_id: str,
    course_id: str | None,
    usage: LLMUsage,
) -> None:
    if metadata_store is None:
        return
    model_id = (
        getattr(llm_client, "model_id", None)
        or getattr(llm_client, "_model", None)
        or "unknown"
    )
    try:
        res = metadata_store.record_llm_usage(
            provider=llm_provider,
            model=str(model_id),
            use_case=use_case,
            status=status,
            course_id=course_id,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=latency_ms,
            trace_id=trace_id,
        )
        if hasattr(res, "is_err") and res.is_err():
            logger.warning("checkpoint_suggester.usage_log_failed", error=str(res.error))
    except Exception as exc:
        logger.warning("checkpoint_suggester.usage_log_exception", error=str(exc))


def _scene_prompt_block(idx: int, scene: dict[str, Any]) -> str:
    title = str(scene.get("title") or f"Cảnh {idx + 1}").strip()
    bullets = scene.get("bullets") if isinstance(scene.get("bullets"), list) else []
    narration = str(scene.get("narration") or "").strip()
    return (
        f"[Cảnh index={idx}] Tiêu đề: {title}\n"
        f"Ý chính: {json.dumps([str(b) for b in bullets], ensure_ascii=False)}\n"
        f"Lời giảng: {narration}"
    )


def suggest_scene_checkpoint(
    *,
    scene: dict[str, Any],
    topic: str = "",
    llm_client: ILLMClient | None = None,
    metadata_store: Any = None,
    llm_provider: str = "unknown",
    course_id: str | None = None,
    prefer_llm: bool = False,
    language: str = "vi",
) -> tuple[dict[str, Any], str]:
    """Gợi ý checkpoint cho 1 cảnh cụ thể. Ưu tiên template thuật toán nếu khớp, ngược lại gọi LLM."""
    is_en = str(language or "vi").strip().lower().startswith("en")
    visual_mode = str(scene.get("visual_mode") or "SLIDE_STATIC").strip().upper()
    if visual_mode == "MANIM_TEMPLATE" and not prefer_llm:
        tpl_cp = build_template_checkpoint(
            scene.get("manim_template"),
            scene.get("manim_params") if isinstance(scene.get("manim_params"), dict) else None,
            language="en" if is_en else "vi",
        )
        if tpl_cp is not None:
            return tpl_cp, "TEMPLATE"

    if llm_client is None:
        raise ValueError("Chưa cấu hình mô hình AI để gợi ý điểm dừng cho cảnh slide.")

    if is_en:
        topic_line = f"Lesson topic: {topic.strip()}\n" if topic and topic.strip() else ""
        user_prompt = (
            f"{topic_line}"
            "Create **1 ungraded In-Video Prediction Checkpoint** placed at the end of this lecture scene so "
            "learners predict or check comprehension before continuing.\n\n"
            f"{_scene_prompt_block(0, scene)}\n\n"
            "REQUIREMENTS:\n"
            "- Write 100% in natural, concise English (even if the scene text contains Vietnamese).\n"
            "- Ground the question strictly in this scene's concepts—do NOT introduce external facts.\n"
            "- Provide 3 or 4 distinct concise options and exactly 1 best answer (`correct_index` 0-based).\n"
            "- `explanation`: 1–2 concise sentences explaining why the answer is right.\n\n"
            'Return STRICT JSON: {"question":"...","options":["...","...","..."],"correct_index":0,"explanation":"..."}'
        )
        sys_prompt = json_system(
            "You are an English-speaking university lecturer creating a concise in-video prediction checkpoint strictly grounded in the scene content."
        )
    else:
        topic_line = f"Chủ đề bài học: {topic.strip()}\n" if topic and topic.strip() else ""
        user_prompt = (
            f"{topic_line}"
            "Hãy tạo **1 Điểm dừng dự đoán (In-Video Checkpoint)** gắn ngay cuối cảnh bài giảng sau để "
            "người học tự suy đoán hoặc kiểm tra nhanh hiểu bài trước khi xem tiếp (không tính điểm).\n\n"
            f"{_scene_prompt_block(0, scene)}\n\n"
            "YÊU CẦU:\n"
            "- Viết hoàn toàn bằng tiếng Việt có dấu đầy đủ chuẩn UTF-8 (giữ thuật ngữ chuyên ngành/ký hiệu kỹ thuật).\n"
            "- Câu hỏi gắn trực tiếp với ý vừa giảng hoặc gợi mở bước suy luận tiếp theo, KHÔNG hỏi ngoài nội dung cảnh.\n"
            "- 3 hoặc 4 phương án ngắn gọn, khác nhau rõ ràng, chỉ 1 đáp án đúng nhất (`correct_index` 0-based).\n"
            "- `explanation`: 1–2 câu giải thích ngắn gọn lý do đúng ngay khi người học chọn xong.\n\n"
            'Trả về ĐÚNG JSON: {"question":"...","options":["...","...","..."],"correct_index":0,"explanation":"..."}'
        )
        sys_prompt = json_system(
            "You are a Vietnamese university lecturer creating a concise in-video prediction checkpoint strictly grounded in the scene content."
        )
    started = time.monotonic()
    trace_id = str(uuid.uuid4())
    total_usage = LLMUsage()

    def _on_usage(u: LLMUsage) -> None:
        nonlocal total_usage
        total_usage = total_usage + u

    res = generate_structured_payload(
        llm_client=llm_client,
        prompt=user_prompt,
        system=sys_prompt,
        schema_model=_CheckpointSchema,
        repair_schema_name="SceneCheckpoint",
        on_usage=_on_usage,
    )
    _record_usage(
        metadata_store,
        llm_client=llm_client,
        llm_provider=llm_provider,
        use_case="checkpoint_suggestion",
        status="OK" if res.is_ok() else "ERROR",
        latency_ms=int((time.monotonic() - started) * 1000),
        trace_id=trace_id,
        course_id=course_id,
        usage=total_usage,
    )
    if res.is_err():
        raise ValueError(f"AI gợi ý điểm dừng thất bại: {res.error}")
    return _to_cp_dict(res.unwrap()), "AI"


def suggest_script_checkpoints(
    *,
    scenes: list[dict[str, Any]],
    topic: str = "",
    max_checkpoints: int = 2,
    llm_client: ILLMClient | None = None,
    metadata_store: Any = None,
    llm_provider: str = "unknown",
    course_id: str | None = None,
    language: str = "vi",
) -> list[dict[str, Any]]:
    """
    Gợi ý tự động 1–2 điểm dừng dự đoán cho toàn bộ kịch bản (tính cả video đã render sẵn).
    Ưu tiên các cảnh giữa bài; dùng logic thuật toán cho `MANIM_TEMPLATE` và gọi LLM cho cảnh slide.
    """
    is_en = str(language or "vi").strip().lower().startswith("en")
    n = len(scenes)
    cap = max(1, min(3, int(max_checkpoints or 2)))
    if n <= 1:
        return []
    candidate_indices = [0] if n == 2 else list(range(1, n - 1))

    results: dict[int, dict[str, Any]] = {}
    llm_candidates: list[int] = []

    for idx in candidate_indices:
        sc = scenes[idx] if isinstance(scenes[idx], dict) else {}
        visual_mode = str(sc.get("visual_mode") or "SLIDE_STATIC").strip().upper()
        if visual_mode == "MANIM_TEMPLATE" and len(results) < cap:
            tpl_cp = build_template_checkpoint(
                sc.get("manim_template"),
                sc.get("manim_params") if isinstance(sc.get("manim_params"), dict) else None,
                language="en" if is_en else "vi",
            )
            if tpl_cp is not None:
                results[idx] = {
                    "scene_index": idx,
                    "checkpoint": tpl_cp,
                    "source": "TEMPLATE",
                }
                continue
        llm_candidates.append(idx)

    remaining = cap - len(results)
    if remaining > 0 and llm_candidates:
        if llm_client is None:
            if not results:
                raise ValueError("Chưa cấu hình mô hình AI để gợi ý điểm dừng cho kịch bản.")
        else:
            # Nếu chỉ có 1 slot và có cảnh ở giữa hơn, vẫn gửi các cảnh ứng viên để AI chọn cảnh phù hợp nhất
            scenes_block = "\n\n".join(
                _scene_prompt_block(idx, scenes[idx]) for idx in llm_candidates
            )
            valid_idx_str = ", ".join(str(i) for i in llm_candidates)
            if is_en:
                topic_line = f"Lesson topic: {topic.strip()}\n" if topic and topic.strip() else ""
                user_prompt = (
                    f"{topic_line}"
                    f"Mid-lesson candidate scenes (choose `scene_index` strictly from [{valid_idx_str}]):\n\n"
                    f"{scenes_block}\n\n"
                    f"REQUIREMENTS: Choose the {min(remaining, len(llm_candidates))} most informative scene(s) for "
                    "ungraded In-Video Prediction Checkpoints.\n"
                    "- Write ALL fields (`question`, `options`, `explanation`) in 100% natural English.\n"
                    "- Include `question`, 3–4 distinct concise `options`, 0-based `correct_index`, and 1–2 sentence `explanation`.\n"
                    "- Stay strictly grounded in the scene content without adding external facts.\n\n"
                    'Return STRICT JSON: {"checkpoints":[{"scene_index":1,"checkpoint":{"question":"...","options":["...","...","..."],"correct_index":0,"explanation":"..."}}]}'
                )
                sys_prompt = json_system(
                    "You are an English-speaking university lecturer selecting optimal mid-video prediction checkpoints grounded in the lecture script."
                )
            else:
                topic_line = f"Chủ đề bài học: {topic.strip()}\n" if topic and topic.strip() else ""
                user_prompt = (
                    f"{topic_line}"
                    f"Kịch bản có các cảnh giữa bài sau (chỉ được chọn `scene_index` trong [{valid_idx_str}]):\n\n"
                    f"{scenes_block}\n\n"
                    f"YÊU CẦU: Chọn đúng {min(remaining, len(llm_candidates))} cảnh quan trọng nhất để đặt "
                    "Điểm dừng dự đoán (In-Video Checkpoint — không tính điểm).\n"
                    "- Mỗi checkpoint viết bằng tiếng Việt có dấu đầy đủ chuẩn UTF-8, giữ nguyên thuật ngữ/ký hiệu từ cảnh.\n"
                    "- Gồm `question`, 3–4 `options` ngắn gọn khác nhau, `correct_index` (0-based), `explanation` 1–2 câu.\n"
                    "- Bám sát nội dung cảnh, KHÔNG bịa thêm số liệu/kiến thức ngoài kịch bản.\n\n"
                    'Trả về ĐÚNG JSON: {"checkpoints":[{"scene_index":1,"checkpoint":{"question":"...","options":["...","...","..."],"correct_index":0,"explanation":"..."}}]}'
                )
                sys_prompt = json_system(
                    "You are a Vietnamese university lecturer selecting optimal mid-video prediction checkpoints grounded in the lecture script."
                )
            started = time.monotonic()
            trace_id = str(uuid.uuid4())
            total_usage = LLMUsage()

            def _on_usage(u: LLMUsage) -> None:
                nonlocal total_usage
                total_usage = total_usage + u

            res = generate_structured_payload(
                llm_client=llm_client,
                prompt=user_prompt,
                system=sys_prompt,
                schema_model=_BatchCheckpointPayload,
                repair_schema_name="BatchSceneCheckpoints",
                on_usage=_on_usage,
            )
            _record_usage(
                metadata_store,
                llm_client=llm_client,
                llm_provider=llm_provider,
                use_case="checkpoint_suggestion",
                status="OK" if res.is_ok() else "ERROR",
                latency_ms=int((time.monotonic() - started) * 1000),
                trace_id=trace_id,
                course_id=course_id,
                usage=total_usage,
            )
            if res.is_err():
                if not results:
                    raise ValueError(f"AI gợi ý điểm dừng thất bại: {res.error}")
            else:
                allowed_set = set(llm_candidates)
                added = 0
                for item in res.unwrap().checkpoints:
                    if item.scene_index in allowed_set and item.scene_index not in results:
                        results[item.scene_index] = {
                            "scene_index": item.scene_index,
                            "checkpoint": _to_cp_dict(item.checkpoint),
                            "source": "AI",
                        }
                        added += 1
                        if added >= remaining:
                            break

    return [results[idx] for idx in sorted(results)]
