"""Đồng bộ lời giảng và hoạt họa theo từng bước cho 5 mẫu thuật toán Manim."""
from __future__ import annotations

import asyncio
import inspect
import os
import shutil
from dataclasses import dataclass
from typing import Any

from document_chunk.shared.logger import get_logger
from worker.services.manim_generator import (
    _sanitize_focus_steps,
    _sanitize_int_array,
    pick_insertion_focus_passes,
    sanitize_mapreduce_lines,
    sanitize_reservoir_params,
)
from worker.services.micro_content_subtitles import (
    SubtitleCue,
    build_proportional_cues,
    normalize_for_tts,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class AnimationStep:
    step_index: int
    label: str
    narration: str
    rate: str = "+0%"
    pause_before_ms: int = 0
    is_focus: bool = False
    is_fast_forward: bool = False


@dataclass(frozen=True)
class StepSyncAudioResult:
    audio_path: str
    total_duration_seconds: float
    cues: list[SubtitleCue]
    step_durations_seconds: list[float]
    step_timings: list[dict[str, Any]]
    max_av_drift_ms: int
    combined_narration: str
    tts_fallback_used: bool = False
    tts_fallback_reason: str | None = None
    tts_fallback_provider: str | None = None


def _arr_text(arr: list[int]) -> str:
    return ", ".join(str(x) for x in arr)


def _insertion_sort_steps(arr: list[int], params: dict[str, Any]) -> list[AnimationStep]:
    is_en = str(params.get("language") or "vi").strip().lower().startswith("en")
    focus_set = _sanitize_focus_steps(params.get("focus_steps")) or pick_insertion_focus_passes(arr)
    fast_forward = bool(params.get("fast_forward", True))
    max_focus = max(focus_set) if focus_set else 1

    steps: list[AnimationStep] = [
        AnimationStep(
            step_index=0,
            label="Initial array" if is_en else "Giới thiệu mảng ban đầu",
            narration=(
                (
                    f"Let's trace Straight Insertion Sort on the array {_arr_text(arr)}. "
                    f"The first element {arr[0]} starts as the sorted prefix."
                )
                if is_en
                else (
                    f"Mình cùng theo dõi Straight Insertion Sort trên mảng {_arr_text(arr)}. "
                    f"Phần tử đầu tiên {arr[0]} tạm coi là vùng đã sắp xếp."
                )
            ),
            rate="+0%",
        )
    ]

    sim = list(arr)
    for current in range(1, len(sim)):
        key_val = sim[current]
        w = current - 1
        shifts = 0
        while w >= 0 and sim[w] > key_val:
            sim[w + 1] = sim[w]
            shifts += 1
            w -= 1
        target_idx = w + 1
        sim[target_idx] = key_val

        is_focus = current in focus_set
        is_ff = fast_forward and (not is_focus) and (current > max_focus)
        if is_en:
            if is_focus:
                if shifts == 0:
                    text = f"In pass {current}, we inspect {key_val}. Since it is not smaller than the previous element, it stays at index {target_idx}."
                elif target_idx == 0:
                    text = (
                        f"Key pass {current}: {key_val} is smaller than all {shifts} sorted elements, "
                        f"so we shift them right and insert {key_val} at index 0."
                    )
                else:
                    text = (
                        f"In pass {current}, lift {key_val} as the key. We compare and shift {shifts} larger values right "
                        f"to insert {key_val} at index {target_idx}."
                    )
            elif is_ff:
                text = (
                    f"Fast-forward pass {current}: move {key_val} to index {target_idx}."
                    if shifts > 0
                    else f"Fast-forward pass {current}: keep {key_val} at index {target_idx}."
                )
            else:
                text = (
                    f"Pass {current}: insert {key_val} at index {target_idx}."
                    if shifts > 0
                    else f"Pass {current}: keep {key_val} at index {target_idx}."
                )
            lbl = f"Pass {current} (key={key_val})"
        else:
            if is_focus:
                if shifts == 0:
                    text = (
                        f"Ở lượt {current}, ta xét {key_val}. Vì {key_val} không nhỏ hơn phần tử trước nên đứng yên ở vị trí {target_idx}."
                    )
                elif target_idx == 0:
                    text = (
                        f"Chú ý bước trọng tâm ở lượt {current}: số {key_val} nhỏ hơn cả {shifts} phần tử đã xếp, "
                        f"nên ta dời chúng sang phải và chèn {key_val} về ngay đầu mảng."
                    )
                else:
                    text = (
                        f"Ở lượt {current}, nhấc {key_val} lên làm biến tạm. Ta so sánh và dời {shifts} số lớn hơn sang phải để chèn {key_val} vào vị trí {target_idx}."
                    )
            elif is_ff:
                text = (
                    f"Tua nhanh lượt {current}: đưa {key_val} sang vị trí {target_idx}."
                    if shifts > 0
                    else f"Tua nhanh lượt {current}: giữ nguyên {key_val} tại vị trí {target_idx}."
                )
            else:
                text = (
                    f"Lượt {current}: chèn {key_val} về vị trí {target_idx}."
                    if shifts > 0
                    else f"Lượt {current}: {key_val} giữ nguyên ở vị trí {target_idx}."
                )
            lbl = f"Lượt {current} (key={key_val})"

        steps.append(
            AnimationStep(
                step_index=current,
                label=lbl,
                narration=text,
                rate="-6%" if is_focus else ("+8%" if is_ff else "+0%"),
                pause_before_ms=260 if is_focus else 0,
                is_focus=is_focus,
                is_fast_forward=is_ff,
            )
        )

    steps.append(
        AnimationStep(
            step_index=len(arr),
            label="Sorted complete" if is_en else "Hoàn tất sắp xếp",
            narration=(
                f"Done! The entire array is now sorted in ascending order: {_arr_text(sim)}."
                if is_en
                else f"Hoàn tất! Toàn bộ mảng đã được sắp xếp tăng dần thành {_arr_text(sim)}."
            ),
            rate="-4%",
            pause_before_ms=180,
        )
    )
    return steps


def _selection_sort_steps(arr: list[int], params: dict[str, Any]) -> list[AnimationStep]:
    is_en = str(params.get("language") or "vi").strip().lower().startswith("en")
    default_focus = {1, 2} if len(arr) >= 4 else {1}
    focus_set = _sanitize_focus_steps(params.get("focus_steps")) or default_focus
    fast_forward = bool(params.get("fast_forward", True))
    max_focus = max(focus_set) if focus_set else 1

    steps: list[AnimationStep] = [
        AnimationStep(
            step_index=0,
            label="Selection Sort overview" if is_en else "Giới thiệu Selection Sort",
            narration=(
                f"With Selection Sort on {_arr_text(arr)}, each pass scans the unsorted region to pick the minimum element."
                if is_en
                else f"Với Selection Sort trên mảng {_arr_text(arr)}, ở mỗi lượt bạn sẽ quét đoạn chưa xếp để tìm đúng phần tử nhỏ nhất."
            ),
        )
    ]

    sim = list(arr)
    for i in range(len(sim) - 1):
        pass_num = i + 1
        min_idx = i
        for j in range(i + 1, len(sim)):
            if sim[j] < sim[min_idx]:
                min_idx = j
        min_val = sim[min_idx]
        swapped = min_idx != i
        if swapped:
            sim[i], sim[min_idx] = sim[min_idx], sim[i]

        is_focus = pass_num in focus_set
        is_ff = fast_forward and (not is_focus) and (pass_num > max_focus)
        if is_en:
            if is_focus:
                text = (
                    f"Key pass {pass_num}: scanning from index {i}, the minimum is {min_val} at index {min_idx}, so we swap it to the front."
                    if swapped
                    else f"Pass {pass_num}: {min_val} at index {i} is already the minimum, so we lock it in place."
                )
            elif is_ff:
                text = (
                    f"Fast-forward pass {pass_num}: place {min_val} at index {i}."
                    if swapped
                    else f"Fast-forward pass {pass_num}: keep {min_val} at index {i}."
                )
            else:
                text = f"Pass {pass_num}: place minimum {min_val} at index {i}."
            lbl = f"Pass {pass_num} (min={min_val})"
        else:
            if is_focus:
                if swapped:
                    text = (
                        f"Lượt {pass_num} trọng tâm: quét từ vị trí {i} ta tìm thấy nhỏ nhất là {min_val} tại ô {min_idx}, rồi đổi chỗ nó về đầu đoạn chưa xếp."
                    )
                else:
                    text = (
                        f"Lượt {pass_num}: giá trị {min_val} ở vị trí {i} đã nhỏ nhất sẵn rồi, nên ta khóa ngay làm vùng đã sắp xếp."
                    )
            elif is_ff:
                text = (
                    f"Tua nhanh lượt {pass_num}: chọn {min_val} đưa về vị trí {i}."
                    if swapped
                    else f"Tua nhanh lượt {pass_num}: giữ nguyên {min_val} ở vị trí {i}."
                )
            else:
                text = f"Lượt {pass_num}: đặt phần tử nhỏ nhất {min_val} vào vị trí {i}."
            lbl = f"Lượt {pass_num} (min={min_val})"

        steps.append(
            AnimationStep(
                step_index=pass_num,
                label=lbl,
                narration=text,
                rate="-6%" if is_focus else ("+8%" if is_ff else "+0%"),
                pause_before_ms=240 if is_focus else 0,
                is_focus=is_focus,
                is_fast_forward=is_ff,
            )
        )

    steps.append(
        AnimationStep(
            step_index=len(arr),
            label="Selection Sort complete" if is_en else "Kết thúc Selection Sort",
            narration=(
                f"Finished! Selection Sort performs at most n minus 1 swaps to produce {_arr_text(sim)}."
                if is_en
                else f"Xong rồi! Selection Sort chỉ tốn tối đa n trừ 1 lần hoán đổi để thu được dãy {_arr_text(sim)}."
            ),
            rate="-4%",
            pause_before_ms=180,
        )
    )
    return steps


def _bubble_sort_steps(arr: list[int], params: dict[str, Any]) -> list[AnimationStep]:
    is_en = str(params.get("language") or "vi").strip().lower().startswith("en")
    default_focus = {1, 2} if len(arr) >= 4 else {1}
    focus_set = _sanitize_focus_steps(params.get("focus_steps")) or default_focus
    fast_forward = bool(params.get("fast_forward", True))
    max_focus = max(focus_set) if focus_set else 1

    steps: list[AnimationStep] = [
        AnimationStep(
            step_index=0,
            label="Bubble Sort overview" if is_en else "Giới thiệu Bubble Sort",
            narration=(
                f"Watch Bubble Sort on {_arr_text(arr)}. Adjacent pairs are compared to bubble the largest value to the end."
                if is_en
                else f"Hãy quan sát Bubble Sort trên mảng {_arr_text(arr)}. Các cặp liền kề được so sánh để đẩy dần số lớn nhất nổi về cuối."
            ),
        )
    ]

    sim = list(arr)
    n = len(sim)
    step_k = 0
    for p in range(n - 1):
        step_k += 1
        swaps = 0
        for j in range(n - 1 - p):
            if sim[j] > sim[j + 1]:
                sim[j], sim[j + 1] = sim[j + 1], sim[j]
                swaps += 1
        locked_val = sim[n - 1 - p]
        is_focus = step_k in focus_set
        is_ff = fast_forward and (not is_focus) and (step_k > max_focus)

        if is_en:
            if swaps == 0:
                text = f"Pass {p + 1}: no inverted pairs remain, so the algorithm stops early."
            elif is_focus:
                text = f"In pass {p + 1}, we scan adjacent pairs with {swaps} swaps, bubbling {locked_val} to its final spot."
            elif is_ff:
                text = f"Fast-forward pass {p + 1}: lock {locked_val} at the end."
            else:
                text = f"Pass {p + 1}: lock {locked_val} at the end."
            lbl = f"Pass {p + 1}"
        else:
            if swaps == 0:
                text = f"Lượt {p + 1}: không còn cặp nào nghịch thứ tự, thuật toán dừng sớm ngay tại đây."
            elif is_focus:
                text = (
                    f"Ở lượt {p + 1}, ta duyệt cặp kề nhau với {swaps} lần hoán đổi, đẩy số lớn nhất là {locked_val} về đúng vị trí cuối."
                )
            elif is_ff:
                text = f"Tua nhanh lượt {p + 1}: nổi tiếp phần tử {locked_val} về cuối đoạn."
            else:
                text = f"Lượt {p + 1}: cố định xong {locked_val} ở cuối đoạn."
            lbl = f"Lượt {p + 1}"

        steps.append(
            AnimationStep(
                step_index=step_k,
                label=lbl,
                narration=text,
                rate="-6%" if is_focus else ("+8%" if is_ff else "+0%"),
                pause_before_ms=220 if is_focus else 0,
                is_focus=is_focus,
                is_fast_forward=is_ff,
            )
        )
        if swaps == 0:
            break

    steps.append(
        AnimationStep(
            step_index=step_k + 1,
            label="Bubble Sort complete" if is_en else "Hoàn tất Bubble Sort",
            narration=(
                f"Done! The sorted array is {_arr_text(sim)}."
                if is_en
                else f"Hoàn tất! Mảng kết quả là {_arr_text(sim)}."
            ),
            rate="-4%",
            pause_before_ms=160,
        )
    )
    return steps


def _merge_sort_steps(arr: list[int], params: dict[str, Any]) -> list[AnimationStep]:
    is_en = str(params.get("language") or "vi").strip().lower().startswith("en")
    fast_forward = bool(params.get("fast_forward", True))
    n = len(arr)
    mid = n // 2
    left_vals = sorted(arr[:mid])
    right_vals = sorted(arr[mid:])

    steps: list[AnimationStep] = [
        AnimationStep(
            step_index=0,
            label="Merge Sort overview" if is_en else "Giới thiệu Merge Sort",
            narration=(
                f"Let's see Merge Sort apply Divide and Conquer to {n} elements: {_arr_text(arr)}."
                if is_en
                else f"Mình cùng xem Merge Sort áp dụng Chia để trị cho mảng {n} phần tử: {_arr_text(arr)}."
            ),
        ),
        AnimationStep(
            step_index=1,
            label="Recursive split" if is_en else "Giai đoạn chia đệ quy",
            narration=(
                "First, we recursively split the array in half until each piece has only one element."
                if is_en
                else "Đầu tiên, ta chia đôi mảng liên tiếp qua từng tầng cho đến khi mỗi mảnh chỉ còn 1 phần tử."
            ),
            rate="-4%",
        ),
        AnimationStep(
            step_index=2,
            label="Bottom-up merge" if is_en else "Trộn từ dưới lên",
            narration=(
                "Next, we merge small pairs bottom-up to produce a sorted left half and right half."
                if is_en
                else "Tiếp theo, trộn từng cặp mảnh nhỏ từ dưới lên để tạo thành nửa trái và nửa phải đã sắp xếp."
            ),
            rate="-4%",
        ),
        AnimationStep(
            step_index=3,
            label="Two-pointer merge setup" if is_en else "Chuẩn bị trộn 2 con trỏ",
            narration=(
                (
                    f"Here is the key step: pointers i and j start at the left half {_arr_text(left_vals)} "
                    f"and right half {_arr_text(right_vals)} to pick the smaller element into the result."
                )
                if is_en
                else (
                    f"Đây là bước then chốt: hai con trỏ i và j đứng ở đầu nửa trái {_arr_text(left_vals)} "
                    f"và nửa phải {_arr_text(right_vals)} để chọn số nhỏ hơn đưa xuống mảng kết quả."
                )
            ),
            rate="-6%",
            pause_before_ms=260,
            is_focus=True,
        ),
    ]

    i, j, k = 0, 0, 0
    while i < len(left_vals) and j < len(right_vals):
        lv, rv = left_vals[i], right_vals[j]
        is_focus = k in (0, 1)
        is_ff = fast_forward and not is_focus
        if lv <= rv:
            chosen = lv
            cmp_phrase = f"{lv} is less than or equal to {rv}" if is_en else f"{lv} nhỏ hơn hoặc bằng {rv}"
            i += 1
        else:
            chosen = rv
            cmp_phrase = f"{rv} is less than {lv}" if is_en else f"{rv} nhỏ hơn {lv}"
            j += 1

        if is_en:
            text = (
                f"Compare the fronts: since {cmp_phrase}, we place {chosen} into the result."
                if is_focus
                else (f"Fast-forward: pick {chosen}." if is_ff else f"Compare and pick {chosen}.")
            )
            lbl = f"Merge element {k + 1}"
        else:
            if is_focus:
                text = f"So sánh hai đầu: vì {cmp_phrase}, nên ta chọn {chosen} đặt xuống ô kết quả."
            elif is_ff:
                text = f"Tua nhanh: chọn tiếp {chosen}."
            else:
                text = f"So sánh và chọn {chosen}."
            lbl = f"Trộn phần tử {k + 1}"
        steps.append(
            AnimationStep(
                step_index=4 + k,
                label=lbl,
                narration=text,
                rate="-6%" if is_focus else ("+8%" if is_ff else "+0%"),
                pause_before_ms=200 if is_focus else 0,
                is_focus=is_focus,
                is_fast_forward=is_ff,
            )
        )
        k += 1

    while i < len(left_vals):
        lv = left_vals[i]
        steps.append(
            AnimationStep(
                step_index=4 + k,
                label=f"Copy remaining left ({lv})" if is_en else f"Chép phần còn lại bên trái ({lv})",
                narration=(
                    f"Right half is exhausted, so copy {lv} from the left half."
                    if is_en
                    else f"Nửa phải đã hết, chép tiếp {lv} từ nửa trái xuống kết quả."
                ),
                rate="+6%" if fast_forward else "+0%",
                is_fast_forward=fast_forward,
            )
        )
        i += 1
        k += 1

    while j < len(right_vals):
        rv = right_vals[j]
        steps.append(
            AnimationStep(
                step_index=4 + k,
                label=f"Copy remaining right ({rv})" if is_en else f"Chép phần còn lại bên phải ({rv})",
                narration=(
                    f"Left half is exhausted, so copy {rv} from the right half."
                    if is_en
                    else f"Nửa trái đã hết, chép tiếp {rv} từ nửa phải xuống kết quả."
                ),
                rate="+6%" if fast_forward else "+0%",
                is_fast_forward=fast_forward,
            )
        )
        j += 1
        k += 1

    steps.append(
        AnimationStep(
            step_index=4 + n,
            label="Merge Sort complete" if is_en else "Hoàn tất Merge Sort",
            narration=(
                f"Done! Merge Sort runs in O of n log n time, yielding {_arr_text(sorted(arr))}."
                if is_en
                else f"Hoàn tất! Merge Sort luôn giữ độ phức tạp O n log n, mảng kết quả là {_arr_text(sorted(arr))}."
            ),
            rate="-4%",
            pause_before_ms=180,
        )
    )
    return steps


def _quicksort_steps(arr: list[int], params: dict[str, Any]) -> list[AnimationStep]:
    is_en = str(params.get("language") or "vi").strip().lower().startswith("en")
    focus_set = _sanitize_focus_steps(params.get("focus_steps")) or {1}
    fast_forward = bool(params.get("fast_forward", True))
    max_focus = max(focus_set) if focus_set else 1

    steps: list[AnimationStep] = [
        AnimationStep(
            step_index=0,
            label="QuickSort Lomuto overview" if is_en else "Giới thiệu QuickSort Lomuto",
            narration=(
                (
                    f"Let's trace QuickSort using Lomuto partition on {_arr_text(arr)}. "
                    f"For each subarray, the last element is chosen as the pivot."
                )
                if is_en
                else (
                    f"Hãy xem QuickSort theo phân hoạch Lomuto trên mảng {_arr_text(arr)}. "
                    f"Ở mỗi đoạn, phần tử cuối cùng được chọn làm chốt pivot."
                )
            ),
        )
    ]

    sim = list(arr)
    step_k = 0

    def trace(lo: int, hi: int) -> None:
        nonlocal step_k
        if lo >= hi:
            return
        step_k += 1
        cur_step = step_k
        pivot_val = sim[hi]
        i = lo - 1
        for j in range(lo, hi):
            if sim[j] <= pivot_val:
                i += 1
                sim[i], sim[j] = sim[j], sim[i]
        p_idx = i + 1
        sim[p_idx], sim[hi] = sim[hi], sim[p_idx]

        is_focus = cur_step in focus_set
        is_ff = fast_forward and (not is_focus) and (cur_step > max_focus)
        if is_en:
            if is_focus:
                text = (
                    f"Key partition on indices {lo} to {hi}: pivot is {pivot_val}. "
                    f"Values less than or equal to {pivot_val} move left, locking {pivot_val} at index {p_idx}."
                )
            elif is_ff:
                text = f"Fast-forward partition {lo} to {hi}: place pivot {pivot_val} at index {p_idx}."
            else:
                text = f"Partition {lo} to {hi}: pivot {pivot_val} lands at index {p_idx}."
            lbl = f"Partition [{lo}..{hi}] (pivot={pivot_val})"
        else:
            if is_focus:
                text = (
                    f"Phân hoạch trọng tâm đoạn từ {lo} đến {hi}: chọn chốt pivot là {pivot_val}. "
                    f"Các số nhỏ hơn hoặc bằng {pivot_val} được dồn sang trái, đưa {pivot_val} về đúng vị trí {p_idx}."
                )
            elif is_ff:
                text = f"Tua nhanh phân hoạch đoạn {lo} đến {hi}: đặt pivot {pivot_val} vào vị trí {p_idx}."
            else:
                text = f"Phân hoạch đoạn {lo} đến {hi}: pivot {pivot_val} đứng vào vị trí {p_idx}."
            lbl = f"Phân hoạch [{lo}..{hi}] (pivot={pivot_val})"

        steps.append(
            AnimationStep(
                step_index=cur_step,
                label=lbl,
                narration=text,
                rate="-6%" if is_focus else ("+8%" if is_ff else "+0%"),
                pause_before_ms=260 if is_focus else 0,
                is_focus=is_focus,
                is_fast_forward=is_ff,
            )
        )
        trace(lo, p_idx - 1)
        trace(p_idx + 1, hi)

    trace(0, len(sim) - 1)
    steps.append(
        AnimationStep(
            step_index=step_k + 1,
            label="QuickSort complete" if is_en else "Hoàn tất QuickSort",
            narration=(
                f"Done! The sorted array is {_arr_text(sim)}."
                if is_en
                else f"Hoàn tất! Mảng đã được sắp xếp thành {_arr_text(sim)}."
            ),
            rate="-4%",
            pause_before_ms=180,
        )
    )
    return steps


def _reservoir_sampling_steps(params: dict[str, Any]) -> list[AnimationStep]:
    is_en = str(params.get("language") or "vi").strip().lower().startswith("en")
    k, stream_items, _ = sanitize_reservoir_params(params)
    next_lbl = stream_items[k]
    fast_forward = bool(params.get("fast_forward", True))
    if is_en:
        return [
            AnimationStep(
                step_index=0,
                label="Stream & reservoir overview",
                narration=(
                    f"Thousands of items stream past us, yet memory holds only {k} slots. "
                    f"How do we ensure these {k} items form a fair sample of the whole stream?"
                ),
                rate="+0%",
            ),
            AnimationStep(
                step_index=1,
                label=f"Fill first {k} items",
                narration=f"With Reservoir Sampling, we keep all of the first {k} incoming items in our {k} slots.",
                rate="+0%",
            ),
            AnimationStep(
                step_index=2,
                label=f"Item {k + 1} & odds {k}/{k + 1}",
                narration=(
                    f"Key step: item {next_lbl} is the {k + 1}th item arriving. "
                    f"We keep it with probability {k} over {k + 1}, replacing a random existing slot if kept."
                ),
                rate="-6%",
                pause_before_ms=260,
                is_focus=True,
            ),
            AnimationStep(
                step_index=3,
                label="Fast-forward n = 100, 1000",
                narration=(
                    f"As n grows to 100 then 1000, the probability {k} over n shrinks so later items enter less often, yet never drops to zero."
                ),
                rate="+8%" if fast_forward else "+0%",
                is_fast_forward=fast_forward,
            ),
            AnimationStep(
                step_index=4,
                label="Proof s/n × n/(n+1)",
                narration=(
                    f"Track an existing item in the box: its chance of being inside is {k} over n, "
                    f"times its survival chance n over n plus 1, giving exactly {k} over n plus 1."
                ),
                rate="-6%",
                pause_before_ms=240,
                is_focus=True,
            ),
            AnimationStep(
                step_index=5,
                label="Fairness takeaway",
                narration=f"Thus every item in the stream shares the exact same chance, {k} over n.",
                rate="-4%",
                pause_before_ms=160,
            ),
        ]
    return [
        AnimationStep(
            step_index=0,
            label="Giới thiệu luồng & hộp mẫu",
            narration=(
                f"Mỗi giây có rất nhiều dữ liệu chạy qua, nhưng bộ nhớ của mình chỉ giữ đúng {k} ô. "
                f"Làm sao để {k} phần tử giữ lại là mẫu công bằng của cả luồng?"
            ),
            rate="+0%",
        ),
        AnimationStep(
            step_index=1,
            label=f"Lấp đầy {k} phần tử đầu",
            narration=f"Với Reservoir Sampling, {k} phần tử đầu tiên khi mới chạy vào luồng mình giữ hết vào {k} ô.",
            rate="+0%",
        ),
        AnimationStep(
            step_index=2,
            label=f"Phần tử {k + 1} & xác suất {k}/{k + 1}",
            narration=(
                f"Chú ý bước trọng tâm: phần tử {next_lbl} là phần tử thứ {k + 1} vừa tới. "
                f"Ta giữ nó với xác suất {k} phần {k + 1}, và nếu giữ thì thay ngẫu nhiên một ô trong hộp."
            ),
            rate="-6%",
            pause_before_ms=260,
            is_focus=True,
        ),
        AnimationStep(
            step_index=3,
            label="Tua nhanh n = 100, 1000",
            narration=(
                f"Khi n tăng nhanh lên 100 rồi 1000, xác suất {k} trên n thu nhỏ dần khiến phần tử mới càng về sau càng khó vào hộp hơn, nhưng không bao giờ bằng 0."
            ),
            rate="+8%" if fast_forward else "+0%",
            is_fast_forward=fast_forward,
        ),
        AnimationStep(
            step_index=4,
            label="Chứng minh s/n × n/(n+1)",
            narration=(
                f"Theo dõi một phần tử cũ trong hộp: xác suất đang có mặt là {k} phần n, "
                f"nhân với xác suất sống sót qua lượt n cộng 1 là n trên n cộng 1, đúng bằng {k} trên n cộng 1."
            ),
            rate="-6%",
            pause_before_ms=240,
            is_focus=True,
        ),
        AnimationStep(
            step_index=5,
            label="Chốt ý công bằng",
            narration=f"Nhờ vậy, mọi phần tử trong luồng đều có cơ hội như nhau đúng bằng {k} trên n.",
            rate="-4%",
            pause_before_ms=160,
        ),
    ]


def _mapreduce_flow_steps(params: dict[str, Any]) -> list[AnimationStep]:
    is_en = str(params.get("language") or "vi").strip().lower().startswith("en")
    lines = sanitize_mapreduce_lines(params)
    counts: dict[str, int] = {}
    for ln in lines:
        for w in ln.split():
            counts[w] = counts.get(w, 0) + 1
    hot_word, hot_cnt = max(counts.items(), key=lambda kv: (kv[1], kv[0])) if counts else ("spark", 2)
    if is_en:
        return [
            AnimationStep(
                step_index=0,
                label="1. Input Splits",
                narration=f"We start with {len(lines)} input splits to count the frequency of each word.",
                rate="+0%",
            ),
            AnimationStep(
                step_index=1,
                label="2. Map Phase",
                narration="In the Map phase, each line is split into word-and-1 pairs marking each occurrence.",
                rate="+0%",
            ),
            AnimationStep(
                step_index=2,
                label="3. Shuffle Phase",
                narration=(
                    f"Key step Shuffle: every pair sharing the same key, such as {hot_word}, "
                    f"is grouped together before summing."
                ),
                rate="-6%",
                pause_before_ms=260,
                is_focus=True,
            ),
            AnimationStep(
                step_index=3,
                label="4. Reduce Phase",
                narration=f"In Reduce, each group simply sums its list of ones, showing {hot_word} appears {hot_cnt} times.",
                rate="+0%",
            ),
            AnimationStep(
                step_index=4,
                label="MapReduce Complete",
                narration="To recap, data flows sequentially through Input, Map pairs, Shuffle by key, and Reduce aggregation.",
                rate="-4%",
                pause_before_ms=160,
            ),
        ]
    return [
        AnimationStep(
            step_index=0,
            label="1. Input Splits",
            narration=f"Mình bắt đầu với {len(lines)} mảnh dữ liệu đầu vào cần đếm tần suất từng từ.",
            rate="+0%",
        ),
        AnimationStep(
            step_index=1,
            label="2. Giai đoạn Map",
            narration="Ở bước Map, mỗi dòng được tách thành từng cặp từ và số 1 để đánh dấu một lần xuất hiện.",
            rate="+0%",
        ),
        AnimationStep(
            step_index=2,
            label="3. Giai đoạn Shuffle",
            narration=(
                f"Chú ý bước trọng tâm Shuffle: toàn bộ các cặp có cùng khóa như từ {hot_word} "
                f"được gom chung về một nhóm trước khi tính tổng."
            ),
            rate="-6%",
            pause_before_ms=260,
            is_focus=True,
        ),
        AnimationStep(
            step_index=3,
            label="4. Giai đoạn Reduce",
            narration=f"Sang bước Reduce, mỗi nhóm chỉ việc cộng dồn danh sách số 1 để ra kết quả cuối, ví dụ {hot_word} xuất hiện {hot_cnt} lần.",
            rate="+0%",
        ),
        AnimationStep(
            step_index=4,
            label="Hoàn tất MapReduce",
            narration="Tóm lại, dòng dữ liệu đi tuần tự qua Input, Map tách cặp, Shuffle gom cùng khóa và Reduce cộng tổng.",
            rate="-4%",
            pause_before_ms=160,
        ),
    ]


_DEFAULT_ARRAYS = {
    "insertion_sort": [23, 78, 45, 8, 32, 56],
    "straight_insertion_sort": [23, 78, 45, 8, 32, 56],
    "merge_sort": [38, 27, 43, 3, 9, 82],
    "selection_sort": [29, 10, 14, 37, 13, 8],
    "bubble_sort": [52, 18, 41, 9, 33, 24],
    "quicksort": [38, 12, 45, 7, 29, 21],
    "quick_sort": [38, 12, 45, 7, 29, 21],
}


def build_template_step_plan(
    template_name: str | None,
    params: dict[str, Any] | None = None,
) -> list[AnimationStep] | None:
    """Trả về danh sách bước khớp 1-1 với hoạt họa của template để đồng bộ lời và hình."""
    key = (template_name or "").strip().lower()
    clean_params = dict(params or {})
    if key in ("reservoir_sampling", "stream_sampling"):
        return _reservoir_sampling_steps(clean_params)
    if key in ("mapreduce_flow", "mapreduce"):
        return _mapreduce_flow_steps(clean_params)
    if key not in _DEFAULT_ARRAYS:
        return None
    arr = _sanitize_int_array(clean_params.get("array"), default=_DEFAULT_ARRAYS[key])
    if key in ("insertion_sort", "straight_insertion_sort"):
        return _insertion_sort_steps(arr, clean_params)
    if key == "selection_sort":
        return _selection_sort_steps(arr, clean_params)
    if key == "bubble_sort":
        return _bubble_sort_steps(arr, clean_params)
    if key == "merge_sort":
        return _merge_sort_steps(arr, clean_params)
    if key in ("quicksort", "quick_sort"):
        return _quicksort_steps(arr, clean_params)
    return None


async def _probe_duration(path: str, fallback: float) -> float:
    if not shutil.which("ffprobe"):
        return fallback
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode == 0 and stdout.strip():
            val = float(stdout.decode().strip())
            if val > 0:
                return round(val, 3)
    except Exception:
        pass
    return fallback


async def _pad_step_to_wav(
    raw_audio_path: str,
    out_wav_path: str,
    pause_before_ms: int,
    tail_pad_sec: float = 0.14,
) -> float | None:
    if not shutil.which("ffmpeg"):
        return None
    filters: list[str] = ["aresample=24000", "aformat=channel_layouts=mono"]
    if pause_before_ms > 0:
        filters.append(f"adelay={pause_before_ms}:all=1")
    if tail_pad_sec > 0:
        filters.append(f"apad=pad_dur={tail_pad_sec:.3f}")
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-y",
        "-i",
        raw_audio_path,
        "-af",
        ",".join(filters),
        "-c:a",
        "pcm_s16le",
        out_wav_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    await proc.communicate()
    if proc.returncode != 0 or not os.path.exists(out_wav_path):
        return None
    return await _probe_duration(out_wav_path, 0.0)


async def synthesize_step_synced_audio(
    *,
    tts_client: Any,
    steps: list[AnimationStep],
    work_dir: str,
    output_audio_path: str,
    voice: str = "vi-VN-HoaiMyNeural",
) -> StepSyncAudioResult:
    """
    Sinh giọng đọc riêng cho từng bước, chèn khoảng lặng nhấn ý, ghép thành 1 file
    âm thanh thống nhất và trả về `step_durations_seconds` để Manim khớp 1-1.
    """
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_audio_path)), exist_ok=True)

    use_cue_tts = inspect.iscoroutinefunction(
        getattr(type(tts_client), "synthesize_with_cues", None)
    ) or inspect.iscoroutinefunction(getattr(tts_client, "synthesize_with_cues", None))
    tts_sig_src = tts_client.synthesize_with_cues if use_cue_tts else tts_client.synthesize
    supports_rate = "rate" in inspect.signature(tts_sig_src).parameters

    step_durations: list[float] = []
    step_timings: list[dict[str, Any]] = []
    all_cues: list[SubtitleCue] = []
    padded_wavs: list[str] = []
    raw_files: list[str] = []
    offset_ms = 0
    tts_fallback_used = False
    tts_fallback_reason: str | None = None
    tts_fallback_provider: str | None = None

    for step in steps:
        raw_step_path = os.path.join(work_dir, f"raw_step_{step.step_index:02d}.mp3")
        wav_step_path = os.path.join(work_dir, f"pad_step_{step.step_index:02d}.wav")
        text = normalize_for_tts(step.narration) or step.narration

        if use_cue_tts:
            kwargs: dict[str, Any] = {"text": text, "output_path": raw_step_path, "voice": voice}
            if supports_rate:
                kwargs["rate"] = step.rate
            tts_res = await tts_client.synthesize_with_cues(**kwargs)
            raw_dur = float(tts_res.duration_seconds)
            raw_cues = list(tts_res.cues)
            if getattr(tts_res, "fallback_used", False):
                tts_fallback_used = True
                tts_fallback_provider = str(getattr(tts_res, "provider", "fallback") or "fallback").upper()
                tts_fallback_reason = getattr(tts_res, "fallback_reason", None) or tts_fallback_reason
        else:
            kwargs = {"text": text, "output_path": raw_step_path, "voice": voice}
            if supports_rate:
                kwargs["rate"] = step.rate
            raw_dur = float(await tts_client.synthesize(**kwargs))
            raw_cues = []

        if not os.path.exists(raw_step_path):
            with open(raw_step_path, "wb") as f:
                f.write(b"")
        raw_files.append(raw_step_path)

        tail_pad_sec = 0.16 if step.is_focus else 0.12
        padded_dur = await _pad_step_to_wav(
            raw_step_path, wav_step_path, step.pause_before_ms, tail_pad_sec=tail_pad_sec
        )
        if padded_dur and padded_dur > 0:
            step_dur_sec = round(padded_dur, 3)
            padded_wavs.append(wav_step_path)
        else:
            step_dur_sec = round(max(0.6, raw_dur + step.pause_before_ms / 1000.0 + tail_pad_sec), 3)

        step_ms = max(400, round(step_dur_sec * 1000))
        step_durations.append(step_dur_sec)

        if not raw_cues:
            raw_cues = build_proportional_cues(text, max(300, round(raw_dur * 1000)))
        speech_start_ms = offset_ms + step.pause_before_ms
        step_end_ms = offset_ms + step_ms
        for c in raw_cues:
            c_start = min(step_end_ms - 50, speech_start_ms + max(0, c.start_ms))
            c_end = min(step_end_ms, max(c_start + 50, speech_start_ms + c.end_ms))
            all_cues.append(SubtitleCue(start_ms=c_start, end_ms=c_end, text=c.text))

        step_timings.append(
            {
                "step_index": step.step_index,
                "label": step.label,
                "start_ms": offset_ms,
                "end_ms": step_end_ms,
                "duration_ms": step_ms,
                "rate": step.rate,
                "is_focus": step.is_focus,
                "is_fast_forward": step.is_fast_forward,
            }
        )
        offset_ms = step_end_ms

    # Ghép các đoạn âm thanh theo từng bước thành 1 file thống nhất
    concat_ok = False
    if padded_wavs and len(padded_wavs) == len(steps) and shutil.which("ffmpeg"):
        concat_list = os.path.join(work_dir, "step_audio_concat.txt")
        with open(concat_list, "w", encoding="utf-8") as f:
            for wp in padded_wavs:
                safe_p = wp.replace("\\", "/")
                f.write(f"file '{safe_p}'\n")
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_list,
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            output_audio_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()
        concat_ok = proc.returncode == 0 and os.path.exists(output_audio_path)

    if not concat_ok:
        with open(output_audio_path, "wb") as out_f:
            for rf in raw_files:
                if os.path.exists(rf):
                    with open(rf, "rb") as src_f:
                        out_f.write(src_f.read())

    total_duration = round(sum(step_durations), 3)
    if concat_ok:
        probed_total = await _probe_duration(output_audio_path, total_duration)
        if probed_total > 0:
            total_duration = probed_total

    # Kiểm tra độ lệch nghe–nhìn bằng code: chênh lệch giữa tổng audio bước và tổng step_durations
    max_av_drift_ms = abs(round((total_duration - sum(step_durations)) * 1000))
    combined_narration = " ".join(s.narration for s in steps)

    logger.info(
        "manim_step_sync.synthesized",
        step_count=len(steps),
        total_duration=total_duration,
        max_av_drift_ms=max_av_drift_ms,
    )
    return StepSyncAudioResult(
        audio_path=output_audio_path,
        total_duration_seconds=total_duration,
        cues=all_cues,
        step_durations_seconds=step_durations,
        step_timings=step_timings,
        max_av_drift_ms=max_av_drift_ms,
        combined_narration=combined_narration,
        tts_fallback_used=tts_fallback_used,
        tts_fallback_reason=tts_fallback_reason,
        tts_fallback_provider=tts_fallback_provider,
    )
