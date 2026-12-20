"""
Bước 1.5 — Engine sinh hoạt họa Manim tự động (2 tầng an toàn):
- Tầng 1 (Parameterized Templates): Sinh code Manim tất định cho các thuật toán
  kinh điển (Insertion Sort, Merge Sort) theo tham số JSON trích xuất từ slide.
- Tầng 2 (MANIM_AUTO Agent): Gọi LLM (Gemini / ILLMClient) sinh code Manim tổng
  quát cho thuật toán/khái niệm mới, kết hợp AST Security Guard và vòng lặp tự
  sửa lỗi (Coder <-> Error Fixer, tối đa 3 lần thử) trong tiến trình cô lập.
- Nếu thất bại sau số lần thử cho phép, trả về ManimGenerationResult(success=False)
  để RenderMicroContentVideoUseCase kích hoạt cơ chế Fallback an toàn về Slide tĩnh.
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from document_chunk.domain.ports.llm_client import ILLMClient, LLMUsage
from document_chunk.shared.logger import get_logger
from document_chunk.shared.result import Err, Ok, Result
from worker.services.visual_style import get_visual_palette, normalize_theme

logger = get_logger(__name__)

# Tập module được phép import trong code Manim do LLM sinh ra
ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "manim",
        "numpy",
        "math",
        "random",
        "typing",
        "itertools",
        "collections",
        "dataclasses",
        "functools",
    }
)

# Các hàm builtin nguy hiểm bị cấm tuyệt đối
FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
    }
)

# Tên thuộc tính module hệ thống và định danh reflection nguy hiểm bị cấm
FORBIDDEN_ATTR_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "pathlib",
        "socket",
        "urllib",
        "http",
        "builtins",
    }
)

FORBIDDEN_AST_NAMES: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
    }
)

# Các lớp LaTeX bị cấm vì container worker không cài texlive
FORBIDDEN_TEX_NAMES: frozenset[str] = frozenset(
    {
        "MathTex",
        "Tex",
        "SingleStringMathTex",
        "TexTemplate",
        "BulletedList",
    }
)

MANIM_PROMPT_VERSION = "v4"

MANIM_SYSTEM_PROMPT = """Bạn là chuyên gia lập trình hoạt họa sư phạm bằng Manim Community (v0.18–v0.22).
Nhiệm vụ: Viết MỘT file Python Manim độc lập minh họa rõ ràng, trực quan nội dung cảnh bài giảng.

QUY TẮC BẮT BUỘC (VI PHẠM SẼ BỊ TỪ CHỐI):
1. CHỈ import từ: `from manim import *`, `import numpy as np`, `import math`. CẤM import `os`, `sys`, `subprocess`, `pathlib`, `manim.*` nội bộ.
2. CẤM TUYỆT ĐỐI dùng `MathTex`, `Tex`, `TexTemplate`, `BulletedList` (môi trường không có LaTeX). Chỉ dùng `Text(...)` cho mọi chữ, số và ký hiệu toán học (dùng Unicode như ≤, ≥, →, ×, O(n log n); tránh emoji).
3. Bảng màu ấm trung lập theo vai trò ngữ nghĩa (Plass 2014 / Brom 2018):
   - Nền kem ấm: `self.camera.background_color = "#FAF6EE"`
   - Mặc định (Default): fill `#FFF7ED`, stroke `#C9B49A`, chữ `#1C1917`
   - Phần tử đang xét (Active): fill `#FEF3C7`, stroke `#D97706`
   - Điểm nhấn / So sánh (Highlight): fill `#E0F2FE`, stroke `#0284C7`
   - Kết quả / Đích (Confirmed): fill `#DCFCE7`, stroke `#15803D`
   - Phần bị loại / Nền (Dimmed): fill `#F5F5F4`, stroke `#D6D3D1` (giảm opacity khoảng `0.45` khi cần làm mờ phần không còn xét)
   - Điểm nhấn banner: `#C2410C`, chữ phụ `#57534E`, bo góc `corner_radius=0.18`
4. QUY TẮC VGROUP KHÔNG LỆCH TỌA ĐỘ:
   - Mỗi khối nhãn/ô là `cell = VGroup(RoundedRectangle(...), Text(...))`.
   - TUYỆT ĐỐI KHÔNG gọi `cell.animate.move_to(...)` và `cell[0].animate.set_fill(...)` trong CÙNG MỘT lệnh `self.play(...)` (Manim sẽ giữ nguyên hộp con ở vị trí cũ gây lệch khỏi chữ).
   - Hãy gọi `cell[0].set_fill(...).set_stroke(...)` TRƯỚC lệnh `self.play(cell.animate.move_to(...))` hoặc tách thành 2 lệnh `self.play` riêng biệt.
5. Bám sát chủ đề & nhịp độ sư phạm có điểm nhấn:
   - Chỉ trực quan hóa đúng cấu trúc dữ liệu, biến số và thao tác xuất hiện trong chủ đề bài học (`lesson_topic`) và nội dung cảnh; tuyệt đối không tự bịa thêm thao tác hoán đổi phần tử nếu nội dung cảnh không mô tả việc đổi chỗ.
   - Chọn hình thái minh họa phù hợp tự nhiên với nội dung (ví dụ: dãy ô/con trỏ, nút/mũi tên, phương trình/đồ thị, hoặc luồng trạng thái) và giữ chú thích màu ngắn gọn khớp đúng ngữ nghĩa cảnh ở cạnh dưới khung hình.
   - Không chạy mọi bước đều tăm tắp: dừng lâu và phóng to nhẹ (`MovingCameraScene`) hoặc dùng `Circumscribe`/`Indicate` ở 1–2 bước trọng tâm; dùng `rate_func=smooth` cho chuyển động mượt.
6. Bố cục an toàn 16:9 (khung 1280x720) & CHỐNG TRÀN CHỮ KHỎI HỘP:
   - Tiêu đề ở cạnh trên (`to_edge(UP, buff=0.35)`), `font_size` từ 30–34 (nếu `title.width > 12.0` thì gọi `title.scale_to_fit_width(12.0)`).
   - Giá trị ngắn trong ô/nút dùng `font_size` từ 26–32; dòng giải thích / banner / chú thích dùng `font_size` từ 20–24, súc tích (`<= 55` ký tự mỗi dòng, hoặc tách thành 2 dòng bằng `\n`).
   - Với hộp banner / thẻ chú thích: tạo `txt = Text(...)` TRƯỚC, giới hạn bề ngang (`if txt.width > 11.4: txt.scale_to_fit_width(11.4)`), rồi mới bọc bằng `SurroundingRectangle(txt, buff=0.22, corner_radius=0.18, ...)` HOẶC tính `RoundedRectangle(width=min(12.2, txt.width + 0.55), height=txt.height + 0.36, ...)`.
   - Khi đặt `txt` vào bên trong bất kỳ hộp cố định `box` (`RoundedRectangle`/`Rectangle`) nào, BẮT BUỘC co chữ lọt gọn trong hộp trước khi căn giữa:
     `if txt.width > box.width - 0.28: txt.scale_to_fit_width(box.width - 0.28)`
     `if txt.height > box.height - 0.20: txt.scale_to_fit_height(box.height - 0.20)`
   - Không để chữ chồng đè lên nhau hoặc tràn khỏi viền khung hình; dùng `FadeTransform` khi đổi dòng trạng thái.
7. Thời lượng mục tiêu: Tổng `run_time` của các `self.play(...)` và `self.wait(...)` phải xấp xỉ thời lượng audio mục tiêu (sai lệch trong ±15%). Mọi lệnh `self.play(...)` PHẢI có ít nhất 1 animation; nếu unpack danh sách (`self.play(*anims, ...)`) thì BẮT BUỘC kiểm tra `if anims:` trước; khi chỉ cần dừng hình hãy dùng `self.wait(...)`, tuyệt đối không gọi `self.play()` rỗng.
8. Định nghĩa duy nhất một lớp kế thừa `MovingCameraScene` hoặc `Scene` tên là `GeneratedScene`.
9. CHỈ trả về code Python trong duy nhất một khối ```python ... ```, không giải thích dài dòng bên ngoài.
"""


class SimpleLLMClient(Protocol):
    def generate(self, prompt: str, system: str | None = None) -> Result[str, Exception]: ...


class EnvGeminiLLMClient:
    """
    Legacy fallback cho script độc lập hoặc test chưa đi qua ai-sdk catalog.
    Luồng chính của worker phải dùng TaskRoles(MANIM_CODEGEN) trong container.py.
    """

    def __init__(self, api_key: str, model: str | None = None) -> None:
        self._api_key = api_key.strip()
        self._model = (model or os.getenv("MANIM_LLM_MODEL") or "gemini-2.5-flash").strip()

    def generate(self, prompt: str, system: str | None = None) -> Result[str, Exception]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:generateContent?key={self._api_key}"
        )
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                candidates = data.get("candidates") or []
                if not candidates:
                    return Err(RuntimeError("Gemini trả về danh sách candidates rỗng"))
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "".join(str(p.get("text") or "") for p in parts)
                return Ok(text)
        except Exception as exc:
            return Err(exc)


def build_default_manim_llm_client() -> SimpleLLMClient | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    return EnvGeminiLLMClient(api_key=api_key)


@dataclass(frozen=True)
class ManimGenerationRequest:
    title: str
    narration: str
    bullets: list[str] = field(default_factory=list)
    target_duration_seconds: float = 15.0
    visual_mode: str = "MANIM_AUTO"
    template_name: str | None = None
    template_params: dict[str, Any] | None = None
    custom_source_code: str | None = None
    max_attempts: int = 3
    timeout_seconds: int = 180
    resolution: tuple[int, int] = (1280, 720)
    fps: int = 25
    course_id: str | None = None
    language: str = "vi"
    lesson_topic: str | None = None


@dataclass(frozen=True)
class ManimGenerationResult:
    success: bool
    clip_path: str | None = None
    source_code: str | None = None
    tier_used: str = "NONE"  # "TEMPLATE" | "AUTO_LOCKED_PREVIEW" | "AUTO_LLM" | "CUSTOM" | "NONE"
    attempts: int = 0
    error: str | None = None
    error_category: str | None = None
    duration_seconds: float | None = None


@dataclass(frozen=True)
class CodeValidationResult:
    valid: bool
    scene_class_name: str | None = None
    error: str | None = None
    error_category: str | None = None


def extract_python_code(raw_text: str) -> str:
    """Trích xuất mã Python từ khối markdown ```python ... ``` hoặc trả về text đã strip."""
    if not raw_text:
        return ""
    match = re.search(r"```(?:python)?\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def _build_sandbox_env(tmp_dir: str) -> dict[str, str]:
    """
    Tạo môi trường biến tối thiểu cho tiến trình con chạy Manim.
    Loại bỏ toàn bộ secret (SQL__DSN, REDIS__PASSWORD, API keys...) và trỏ
    HOME/TMP/cache vào thư mục tạm cô lập.
    """
    cache_dir = os.path.join(tmp_dir, ".cache")
    config_dir = os.path.join(tmp_dir, ".config")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": tmp_dir,
        "TMPDIR": tmp_dir,
        "TMP": tmp_dir,
        "TEMP": tmp_dir,
        "XDG_CACHE_HOME": cache_dir,
        "XDG_CONFIG_HOME": config_dir,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "NO_COLOR": "1",
        "TERM": "dumb",
    }
    for key in (
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "FONTCONFIG_PATH",
        "FONTCONFIG_FILE",
        "SYSTEMROOT",
        "WINDIR",
    ):
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def validate_manim_source_code(code: str) -> CodeValidationResult:
    """
    Kiểm tra an toàn tĩnh (AST Guard) trước khi chạy Manim trong subprocess.
    Đây chỉ là lớp báo lỗi sớm cho giảng viên — không coi là rào bảo mật
    thay thế cô lập tiến trình/container:
    1. Kiểm tra cú pháp Python hợp lệ.
    2. Chặn import ngoài whitelist (chỉ cho 'manim' cấp cao nhất, không cho submodule nội bộ như manim.utils).
    3. Chặn gọi hàm nguy hiểm, định danh reflection và truy cập thuộc tính dunder (__...__) / module hệ thống.
    4. Chặn MathTex / Tex (không có LaTeX trong container).
    5. Xác nhận tồn tại ít nhất 1 lớp kế thừa Scene và trả về tên lớp đó.
    """
    if not code or not code.strip():
        return CodeValidationResult(
            valid=False,
            error="Mã nguồn Manim trống",
            error_category="EMPTY_CODE",
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return CodeValidationResult(
            valid=False,
            error=f"SyntaxError tại dòng {exc.lineno}: {exc.msg}",
            error_category="SYNTAX_ERROR",
        )

    scene_classes: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_IMPORTS or (root_pkg == "manim" and alias.name != "manim"):
                    return CodeValidationResult(
                        valid=False,
                        error=f"Import bị cấm vì lý do bảo mật: '{alias.name}'",
                        error_category="AST_SECURITY_VIOLATION",
                    )
        elif isinstance(node, ast.ImportFrom):
            mod_full = node.module or ""
            mod = mod_full.split(".")[0]
            if node.level > 0 or mod not in ALLOWED_IMPORTS or (mod == "manim" and mod_full != "manim"):
                return CodeValidationResult(
                    valid=False,
                    error=f"Import bị cấm vì lý do bảo mật: 'from {node.module} import ...'",
                    error_category="AST_SECURITY_VIOLATION",
                )
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_AST_NAMES:
                return CodeValidationResult(
                    valid=False,
                    error=f"Định danh bị cấm vì lý do bảo mật: '{node.id}'",
                    error_category="AST_SECURITY_VIOLATION",
                )
        elif isinstance(node, ast.Attribute):
            attr = node.attr or ""
            if attr.startswith("__") and attr.endswith("__"):
                return CodeValidationResult(
                    valid=False,
                    error=f"Truy cập thuộc tính nội bộ bị cấm vì lý do bảo mật: '.{attr}'",
                    error_category="AST_SECURITY_VIOLATION",
                )
            if attr in FORBIDDEN_ATTR_MODULES:
                return CodeValidationResult(
                    valid=False,
                    error=f"Truy cập thuộc tính module hệ thống bị cấm vì lý do bảo mật: '.{attr}'",
                    error_category="AST_SECURITY_VIOLATION",
                )
        elif isinstance(node, ast.Call):
            func_name: str | None = None
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr

            if func_name in FORBIDDEN_CALLS:
                return CodeValidationResult(
                    valid=False,
                    error=f"Lời gọi hàm bị cấm vì lý do bảo mật: '{func_name}()'",
                    error_category="AST_SECURITY_VIOLATION",
                )
            if func_name in FORBIDDEN_TEX_NAMES:
                return CodeValidationResult(
                    valid=False,
                    error=(
                        f"Không được sử dụng '{func_name}' (môi trường không cài LaTeX/texlive). "
                        "Hãy thay bằng Text(...) với ký tự Unicode."
                    ),
                    error_category="LATEX_FORBIDDEN",
                )
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "play"
                and len(node.args) == 0
            ):
                return CodeValidationResult(
                    valid=False,
                    error=(
                        f"Dòng {getattr(node, 'lineno', '?')}: gọi '.play()' không có animation nào; "
                        "hãy truyền ít nhất 1 animation hoặc dùng self.wait(...)."
                    ),
                    error_category="LOGIC_ERROR",
                )
        elif isinstance(node, ast.ClassDef):
            for base in node.bases:
                base_name = (
                    base.id
                    if isinstance(base, ast.Name)
                    else base.attr
                    if isinstance(base, ast.Attribute)
                    else ""
                )
                if base_name in ("Scene", "MovingCameraScene", "ThreeDScene", "ZoomedScene"):
                    scene_classes.append(node.name)

    if not scene_classes:
        return CodeValidationResult(
            valid=False,
            error="Không tìm thấy lớp kế thừa Scene (ví dụ: class GeneratedScene(Scene):).",
            error_category="MISSING_SCENE_CLASS",
        )

    chosen = "GeneratedScene" if "GeneratedScene" in scene_classes else scene_classes[0]
    return CodeValidationResult(valid=True, scene_class_name=chosen)


def _extract_concise_manim_error(
    stderr_text: str,
    stdout_text: str,
    max_chars: int = 1800,
) -> str:
    """Giữ cả khung dòng lỗi trong generated_scene.py lẫn thông báo Exception cuối cùng."""
    combined = (stderr_text or stdout_text or "").strip()
    if not combined or len(combined) <= max_chars:
        return combined

    marker = "generated_scene.py"
    idx = combined.find(marker)
    if idx == -1:
        return combined[-max_chars:]

    half = (max_chars - 5) // 2
    head_start = max(0, idx - 120)
    head_end = min(len(combined), head_start + half)
    head = combined[head_start:head_end].rstrip()
    tail = combined[-half:].lstrip()
    if head_end >= len(combined) - half:
        return combined[-max_chars:]
    return f"{head}\n...\n{tail}"


def classify_runtime_error(stderr_text: str) -> str:
    """Phân loại lỗi thực thi Manim phục vụ Error Analysis ở Chương 5."""
    low = (stderr_text or "").lower()
    if "latex" in low or "dvisvgm" in low or "pdflatex" in low:
        return "LATEX_FORBIDDEN"
    if "attributeerror" in low or "typeerror" in low or "got an unexpected keyword" in low:
        return "MANIM_API_ERROR"
    if "nameerror" in low or "unboundlocalerror" in low:
        return "NAME_ERROR"
    if "indexerror" in low or "keyerror" in low or "valueerror" in low:
        return "LOGIC_ERROR"
    if "syntaxerror" in low or "indentationerror" in low:
        return "SYNTAX_ERROR"
    if "no module named 'manim'" in low or "no module named \"manim\"" in low:
        return "MANIM_UNAVAILABLE"
    return "RUNTIME_ERROR"


# =============================================================================
# TẦNG 1: PARAMETERIZED TEMPLATES (TẤT ĐỊNH, AN TOÀN 100%)
# =============================================================================

def _sanitize_int_array(raw: Any, default: list[int], min_len: int = 3, max_len: int = 8) -> list[int]:
    if isinstance(raw, list):
        cleaned: list[int] = []
        for item in raw:
            try:
                cleaned.append(int(item))
            except (TypeError, ValueError):
                continue
        if min_len <= len(cleaned) <= max_len:
            return cleaned
    return list(default)


def _sanitize_pace(raw: Any, default: float = 1.0) -> float:
    """Hệ số nhịp độ hoạt họa (1.0 = chậm vừa dễ hiểu, >1.0 = rất chậm, <1.0 = nhanh hơn)."""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return round(max(0.5, min(2.0, val)), 2)


def _sanitize_focus_steps(raw: Any) -> set[int] | None:
    if not isinstance(raw, (list, tuple, set)):
        return None
    out: set[int] = set()
    for item in raw:
        try:
            idx = int(item)
            if idx >= 1:
                out.add(idx)
        except (TypeError, ValueError):
            continue
    return out or None


def _sanitize_step_durations(raw: Any) -> list[float] | None:
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    cleaned: list[float] = []
    for item in raw:
        try:
            cleaned.append(round(max(0.6, float(item)), 3))
        except (TypeError, ValueError):
            return None
    return cleaned


def pick_insertion_focus_passes(arr: list[int]) -> set[int]:
    """Chọn tự động 1–2 lượt then chốt (lượt dời đầu tiên & lượt chèn về đầu mảng hoặc dời nhiều nhất)."""
    sim = list(arr)
    first_shift: int | None = None
    to_head: int | None = None
    max_shifts_pass: tuple[int, int] = (0, 1)
    for cur in range(1, len(sim)):
        key = sim[cur]
        w = cur - 1
        shifts = 0
        while w >= 0 and sim[w] > key:
            sim[w + 1] = sim[w]
            shifts += 1
            w -= 1
        sim[w + 1] = key
        if shifts > 0 and first_shift is None:
            first_shift = cur
        if w + 1 == 0 and shifts >= 1 and to_head is None and cur != first_shift:
            to_head = cur
        if shifts > max_shifts_pass[0]:
            max_shifts_pass = (shifts, cur)
    focus: set[int] = set()
    if first_shift is not None:
        focus.add(first_shift)
    if to_head is not None:
        focus.add(to_head)
    elif max_shifts_pass[0] > 0:
        focus.add(max_shifts_pass[1])
    if not focus and len(arr) > 1:
        focus.add(1)
    return focus


def _template_preamble(
    *,
    arr: list[int],
    pace: float,
    params: dict[str, Any],
    default_focus: set[int],
) -> str:
    pal = get_visual_palette(normalize_theme(params.get("theme")))
    explicit_focus = _sanitize_focus_steps(params.get("focus_steps"))
    focus_list = sorted(explicit_focus if explicit_focus is not None else default_focus)
    fast_forward = bool(params.get("fast_forward", True))
    step_durs = _sanitize_step_durations(params.get("step_durations"))

    return f'''from manim import *
import numpy as np


class GeneratedScene(MovingCameraScene):
    def construct(self):
        self.camera.background_color = {pal.bg_canvas!r}
        BG_DEFAULT = {pal.bg_default!r}
        STROKE_DEFAULT = {pal.stroke_default!r}
        BG_ACTIVE = {pal.bg_active!r}
        STROKE_ACTIVE = {pal.stroke_active!r}
        BG_COMPARE = {pal.bg_compare!r}
        STROKE_COMPARE = {pal.stroke_compare!r}
        BG_LEFT = {pal.bg_compare!r}
        STROKE_LEFT = {pal.stroke_compare!r}
        BG_RIGHT = {pal.bg_right!r}
        STROKE_RIGHT = {pal.stroke_right!r}
        BG_SORTED = {pal.bg_sorted!r}
        STROKE_SORTED = {pal.stroke_sorted!r}
        TEXT_PRIMARY = {pal.text_primary!r}
        TEXT_WHITE = TEXT_PRIMARY
        TEXT_MUTED = {pal.text_muted!r}
        ACCENT_BANNER = {pal.accent_banner!r}
        PILL_BG = {pal.pill_bg!r}
        CORNER_R = {pal.corner_radius!r}

        P = {pace!r}
        values = {arr!r}
        n = len(values)
        FOCUS_SET = set({focus_list!r})
        FAST_FORWARD = {fast_forward!r}
        step_durs = {step_durs!r}

        orig_cam_w = float(self.camera.frame.width)
        orig_cam_c = np.array(self.camera.frame.get_center(), dtype=float)
        step_elapsed = 0.0

        def play_t(*anims, run_time=0.8, **kwargs):
            nonlocal step_elapsed
            rt = max(0.08, float(run_time))
            if not anims:
                wait_t(rt)
                return
            self.play(*anims, run_time=rt, **kwargs)
            step_elapsed += rt

        def wait_t(dur):
            nonlocal step_elapsed
            w = max(0.0, float(dur))
            if w >= 0.04:
                self.wait(w)
                step_elapsed += w

        def step_scale(k, est_dur, base_scale):
            if step_durs and k < len(step_durs) and est_dur > 0.05:
                return min(base_scale, max(0.20, (float(step_durs[k]) * 0.86) / est_dur))
            return base_scale

        def finish_step(k, default_wait=0.35):
            nonlocal step_elapsed
            if step_durs and k < len(step_durs):
                rem = float(step_durs[k]) - step_elapsed
                if rem >= 0.04:
                    self.wait(rem)
            elif default_wait >= 0.04:
                self.wait(default_wait)
            step_elapsed = 0.0

        def make_legend(mid_label="So sánh"):
            items = [
                (BG_ACTIVE, STROKE_ACTIVE, "Đang xét"),
                (BG_COMPARE, STROKE_COMPARE, mid_label),
                (BG_SORTED, STROKE_SORTED, "Đã xếp"),
            ]
            grp = VGroup()
            for fc, sc, lb in items:
                sw = RoundedRectangle(width=0.28, height=0.28, corner_radius=0.06, fill_color=fc, fill_opacity=1.0, stroke_color=sc, stroke_width=2.2)
                tx = Text(lb, font_size=18, weight=BOLD, color=TEXT_MUTED)
                grp.add(VGroup(sw, tx).arrange(RIGHT, buff=0.1))
            grp.arrange(RIGHT, buff=0.45)
            return grp.to_edge(DOWN, buff=0.22)

        def zoom_focus(pos, factor=0.85, rt=0.42):
            target = np.array([pos[0] * 0.55, pos[1] * 0.35, 0.0])
            play_t(self.camera.frame.animate.set(width=orig_cam_w * factor).move_to(target), run_time=rt, rate_func=smooth)

        def zoom_reset(rt=0.38):
            play_t(self.camera.frame.animate.set(width=orig_cam_w).move_to(orig_cam_c), run_time=rt, rate_func=smooth)
'''


def render_insertion_sort_template(params: dict[str, Any] | None = None) -> str:
    """Sinh code Manim tham số hóa ĐẦY ĐỦ cho Straight Insertion Sort (bảng màu ấm, nhịp có điểm nhấn, đồng bộ bước)."""
    params = params or {}
    arr = _sanitize_int_array(params.get("array"), default=[23, 78, 45, 8, 32, 56])
    title_text = str(params.get("title") or "Straight Insertion Sort — Array Trace")[:60]
    pace = _sanitize_pace(params.get("pace"), default=1.0)
    default_focus = pick_insertion_focus_passes(arr)
    prelude = _template_preamble(arr=arr, pace=pace, params=params, default_focus=default_focus)

    return prelude + f'''
        box_w = min(1.25, 9.0 / max(n, 1))
        box_h = box_w
        gap = 0.28
        step_x = box_w + gap
        start_x = -((n - 1) * step_x) / 2.0
        base_y = -0.35
        temp_y = base_y + box_h + 0.72

        def slot_pos(idx: int) -> np.ndarray:
            return np.array([start_x + idx * step_x, base_y, 0.0])

        title = Text({title_text!r}, font_size=34, weight=BOLD, color=TEXT_PRIMARY).to_edge(UP, buff=0.32)
        if title.width > 12.0:
            title.scale_to_fit_width(12.0)

        def make_banner(txt: str, col: str = ACCENT_BANNER):
            b = Text(txt, font_size=24, weight=BOLD, color=col).next_to(title, DOWN, buff=0.22)
            if b.width > 12.0:
                b.scale_to_fit_width(12.0)
            return b

        banner = make_banner(f"Mảng đầu vào: {{values}}  (phần tử [0] đã ở vùng sắp xếp)")
        legend = make_legend("Đang so sánh")

        cells = []
        idx_labels = VGroup()
        num_fz = 34 if n <= 6 else 28
        for i, v in enumerate(values):
            rect = RoundedRectangle(
                width=box_w, height=box_h, corner_radius=CORNER_R,
                fill_color=BG_DEFAULT, fill_opacity=1.0,
                stroke_color=STROKE_DEFAULT, stroke_width=2.8,
            )
            num = Text(str(v), font_size=num_fz, weight=BOLD, color=TEXT_PRIMARY)
            cell = VGroup(rect, num).move_to(slot_pos(i))
            cells.append(cell)
            lbl = Text(str(i), font_size=20, color=TEXT_MUTED).next_to(slot_pos(i), DOWN, buff=box_h / 2 + 0.18)
            idx_labels.add(lbl)

        s0 = step_scale(0, 1.4 * P, P)
        play_t(FadeIn(title), FadeIn(banner), FadeIn(VGroup(*cells)), FadeIn(idx_labels), FadeIn(legend), run_time=1.0 * s0, rate_func=smooth)
        cells[0][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
        finish_step(0, 0.6 * P)

        arr_state = list(values)
        max_focus = max(FOCUS_SET) if FOCUS_SET else 1
        for current in range(1, n):
            is_focus = current in FOCUS_SET
            is_ff = FAST_FORWARD and (not is_focus) and (current > max_focus)
            base_s = 1.15 * P if is_focus else (0.42 * P if is_ff else 0.85 * P)

            sim_w = current - 1
            sim_shifts = 0
            while sim_w >= 0 and arr_state[sim_w] > arr_state[current]:
                sim_shifts += 1
                sim_w -= 1
            est_dur = (2.8 + 1.2 * sim_shifts + (1.2 if is_focus else 0.0)) * base_s
            sc = step_scale(current, est_dur, base_s)

            key_val = arr_state[current]
            key_cell = cells[current]
            prefix = "[Trọng tâm] " if is_focus else ("[Tua nhanh] " if is_ff else "")
            b_pick = make_banner(f"{{prefix}}Lượt {{current}}: nhấc temp = {{key_val}} tại vị trí [{{current}}]", STROKE_ACTIVE)

            key_cell[0].set_fill(BG_ACTIVE).set_stroke(STROKE_ACTIVE, width=4.0)
            temp_tag = Text("temp", font_size=20, weight=BOLD, color=STROKE_ACTIVE)
            temp_tag.next_to(np.array([slot_pos(current)[0], temp_y, 0.0]), UP, buff=box_h / 2 + 0.08)

            if is_focus and not step_durs:
                zoom_focus(slot_pos(current), factor=0.88, rt=0.38 * sc)

            # Báo trước nhẹ trước khi nhấc phần tử lên
            play_t(key_cell.animate.shift(UP * 0.14), run_time=0.24 * sc, rate_func=there_and_back)
            play_t(
                FadeTransform(banner, b_pick),
                key_cell.animate.move_to(np.array([slot_pos(current)[0], temp_y, 0.0])),
                FadeIn(temp_tag),
                run_time=0.72 * sc,
                rate_func=smooth,
            )
            banner = b_pick
            if is_focus:
                play_t(Circumscribe(key_cell, color=STROKE_ACTIVE, buff=0.06), run_time=0.45 * sc)
            wait_t((0.45 if is_focus else 0.22) * sc)

            walker = current - 1
            while walker >= 0 and arr_state[walker] > key_val:
                w_val = arr_state[walker]
                w_cell = cells[walker]
                w_cell[0].set_fill(BG_COMPARE).set_stroke(STROKE_COMPARE, width=3.8)
                if not is_ff:
                    b_shift = make_banner(
                        f"{{prefix}}So sánh {{w_val}} > temp ({{key_val}}) → dời {{w_val}} sang phải [{{walker + 1}}]",
                        STROKE_COMPARE,
                    )
                    play_t(FadeTransform(banner, b_shift), run_time=0.35 * sc)
                    banner = b_shift
                    wait_t(0.22 * sc)

                arr_state[walker + 1] = w_val
                cells[walker + 1] = w_cell
                w_cell[0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
                play_t(
                    w_cell.animate.move_to(slot_pos(walker + 1)),
                    key_cell.animate.move_to(np.array([slot_pos(walker)[0], temp_y, 0.0])),
                    temp_tag.animate.next_to(np.array([slot_pos(walker)[0], temp_y, 0.0]), UP, buff=box_h / 2 + 0.08),
                    run_time=(0.68 if is_focus else 0.48) * sc,
                    rate_func=smooth,
                )
                walker -= 1

            target_idx = walker + 1
            arr_state[target_idx] = key_val
            cells[target_idx] = key_cell

            b_ins = make_banner(f"{{prefix}}Chèn temp = {{key_val}} vào vị trí [{{target_idx}}] → {{arr_state}}", STROKE_SORTED)
            key_cell[0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
            play_t(
                FadeTransform(banner, b_ins),
                key_cell.animate.move_to(slot_pos(target_idx)),
                FadeOut(temp_tag),
                run_time=0.72 * sc,
                rate_func=smooth,
            )
            banner = b_ins
            if is_focus and not step_durs:
                zoom_reset(rt=0.35 * sc)
            finish_step(current, (0.65 if is_focus else 0.30) * P)

        s_end = step_scale(n, 1.8 * P, P)
        b_done = make_banner(f"Hoàn tất Straight Insertion Sort: {{arr_state}}", STROKE_SORTED)
        play_t(FadeTransform(banner, b_done), run_time=0.55 * s_end)
        play_t(*[Indicate(c, color=STROKE_SORTED, scale_factor=1.06) for c in cells], run_time=0.7 * s_end)
        finish_step(n, 1.4 * P)
'''


def render_merge_sort_template(params: dict[str, Any] | None = None) -> str:
    """Sinh code Manim tham số hóa ĐẦY ĐỦ cho Merge Sort (Divide & Conquer, bảng màu ấm, đồng bộ 2 con trỏ)."""
    params = params or {}
    arr = _sanitize_int_array(params.get("array"), default=[38, 27, 43, 3, 9, 82])
    title_text = str(params.get("title") or "Merge Sort — Full Divide & Conquer Trace")[:60]
    pace = _sanitize_pace(params.get("pace"), default=1.0)
    prelude = _template_preamble(arr=arr, pace=pace, params=params, default_focus={1, 2})

    return prelude + f'''
        box_w = 0.80 if n <= 6 else 0.70
        box_h = 0.66 if n <= 6 else 0.60
        inner_gap = 0.06
        font_sz = 24 if n <= 6 else 21

        def make_cell(val, fill_c=BG_DEFAULT, stroke_c=STROKE_DEFAULT, w=box_w, h=box_h, fz=font_sz):
            rect = RoundedRectangle(
                width=w, height=h, corner_radius=CORNER_R * 0.75,
                fill_color=fill_c, fill_opacity=1.0,
                stroke_color=stroke_c, stroke_width=2.6,
            )
            txt = Text(str(val), font_size=fz, weight=BOLD, color=TEXT_PRIMARY)
            return VGroup(rect, txt)

        def make_row(vals, center_x, y_pos, fill_c=BG_DEFAULT, stroke_c=STROKE_DEFAULT, w=box_w, h=box_h, gap=inner_gap, fz=font_sz):
            grp = VGroup()
            step = w + gap
            sx = center_x - ((len(vals) - 1) * step) / 2.0
            for i, v in enumerate(vals):
                cell = make_cell(v, fill_c=fill_c, stroke_c=stroke_c, w=w, h=h, fz=fz)
                cell.move_to(np.array([sx + i * step, y_pos, 0.0]))
                grp.add(cell)
            return grp

        title = Text({title_text!r}, font_size=32, weight=BOLD, color=TEXT_PRIMARY).to_edge(UP, buff=0.28)
        if title.width > 12.2:
            title.scale_to_fit_width(12.2)

        def make_banner(text_str, color=ACCENT_BANNER):
            b = Text(text_str, font_size=23, weight=BOLD, color=color).next_to(title, DOWN, buff=0.18)
            if b.width > 12.2:
                b.scale_to_fit_width(12.2)
            return b

        def make_pill(text_str, stroke_c=STROKE_DEFAULT, text_c=TEXT_PRIMARY):
            t = Text(text_str, font_size=20, weight=BOLD, color=text_c)
            if t.width > 11.4:
                t.scale_to_fit_width(11.4)
            bg = RoundedRectangle(
                width=t.width + 0.55, height=0.48, corner_radius=0.14,
                fill_color=PILL_BG, fill_opacity=0.95,
                stroke_color=stroke_c, stroke_width=2.2,
            )
            return VGroup(bg, t).to_edge(DOWN, buff=0.58)

        def build_tree(sub_vals, depth=0, side="root"):
            node = {{
                "vals": list(sub_vals),
                "sorted_vals": sorted(sub_vals),
                "depth": depth,
                "side": side,
                "left": None,
                "right": None,
            }}
            if len(sub_vals) > 1:
                mid = len(sub_vals) // 2
                node["left"] = build_tree(sub_vals[:mid], depth + 1, "left" if depth == 0 else side)
                node["right"] = build_tree(sub_vals[mid:], depth + 1, "right" if depth == 0 else side)
            return node

        root = build_tree(values)

        def get_max_depth(node):
            if not node["left"] and not node["right"]:
                return node["depth"]
            return max(get_max_depth(node["left"]), get_max_depth(node["right"]))

        max_d = get_max_depth(root)
        y_top = 1.48
        y_bot = -1.35 if max_d >= 3 else -1.05
        level_y = [
            y_top - (y_top - y_bot) * (d / max(max_d, 1))
            for d in range(max_d + 1)
        ]

        leaves = []

        def collect_leaves(node):
            if not node["left"] and not node["right"]:
                leaves.append(node)
                return
            collect_leaves(node["left"])
            collect_leaves(node["right"])

        collect_leaves(root)
        leaf_step = min(1.55, 11.2 / max(len(leaves), 1))
        leaf_start_x = -((len(leaves) - 1) * leaf_step) / 2.0
        for idx, lf in enumerate(leaves):
            lf["x"] = leaf_start_x + idx * leaf_step

        def assign_internal_x(node):
            if not node["left"] and not node["right"]:
                return node["x"]
            lx = assign_internal_x(node["left"])
            rx = assign_internal_x(node["right"])
            node["x"] = (lx + rx) / 2.0
            return node["x"]

        assign_internal_x(root)

        nodes_by_depth = {{d: [] for d in range(max_d + 1)}}

        def collect_by_depth(node):
            nodes_by_depth[node["depth"]].append(node)
            if node["left"]:
                collect_by_depth(node["left"])
            if node["right"]:
                collect_by_depth(node["right"])

        collect_by_depth(root)

        for d in range(1, max_d + 1):
            row_nodes = nodes_by_depth[d]
            for k in range(1, len(row_nodes)):
                prev_n = row_nodes[k - 1]
                curr_n = row_nodes[k]
                prev_w = len(prev_n["vals"]) * (box_w + inner_gap)
                curr_w = len(curr_n["vals"]) * (box_w + inner_gap)
                min_dist = (prev_w + curr_w) / 2.0 + 0.28
                if curr_n["x"] - prev_n["x"] < min_dist:
                    shift = (min_dist - (curr_n["x"] - prev_n["x"])) / 2.0
                    prev_n["x"] -= shift
                    curr_n["x"] += shift

        banner = make_banner(f"Bước 1 (Chia để trị): Mảng {{values}} (n = {{n}})", STROKE_LEFT)
        pill = make_pill(f"Đầu vào: {{values}}")
        legend = make_legend("Nửa trái")

        root["mob"] = make_row(root["vals"], root["x"], level_y[0])
        s0 = step_scale(0, 1.4 * P, P)
        play_t(FadeIn(title), FadeIn(banner), FadeIn(root["mob"]), FadeIn(pill), FadeIn(legend), run_time=1.1 * s0)
        finish_step(0, 0.65 * P)

        # Bước 1: Chia đệ quy các tầng tới Base Case (len == 1)
        s1 = step_scale(1, (1.25 * max_d + 1.2) * P, P)
        tree_arrows = VGroup()
        for d in range(1, max_d + 1):
            anims = []
            level_groups_str = []
            for parent in nodes_by_depth[d - 1]:
                if not parent["left"] or not parent["right"]:
                    continue
                for child in (parent["left"], parent["right"]):
                    fc = BG_LEFT if child["side"] == "left" else BG_RIGHT
                    sc = STROKE_LEFT if child["side"] == "left" else STROKE_RIGHT
                    child["mob"] = make_row(child["vals"], child["x"], level_y[d], fill_c=fc, stroke_c=sc)
                    arr_edge = Arrow(
                        parent["mob"].get_bottom(),
                        child["mob"].get_top(),
                        color=sc, stroke_width=2.4, max_tip_length_to_length_ratio=0.18, buff=0.08,
                    )
                    tree_arrows.add(arr_edge)
                    anims.extend([GrowArrow(arr_edge), FadeIn(child["mob"], shift=DOWN * 0.14)])
                    level_groups_str.append(str(child["vals"]))

            b_div = make_banner(f"Chia tầng {{d}}: " + "  |  ".join(level_groups_str), STROKE_ACTIVE)
            play_t(FadeTransform(banner, b_div), *anims, run_time=1.0 * s1)
            banner = b_div
            wait_t(0.35 * s1)

        b_base = make_banner("Đạt trường hợp cơ sở: mỗi mảng 1 phần tử mặc nhiên đã sắp xếp!", STROKE_SORTED)
        for lf in leaves:
            lf["mob"][0][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.0)
        play_t(
            FadeTransform(banner, b_base),
            *[Indicate(lf["mob"], color=STROKE_SORTED, scale_factor=1.08) for lf in leaves],
            run_time=0.85 * s1,
        )
        banner = b_base
        finish_step(1, 0.7 * P)

        # Bước 2: Bottom-Up Merge tới tầng 1
        s2 = step_scale(2, (1.5 * max(1, max_d - 1)) * P, P)
        for d in range(max_d - 1, 0, -1):
            merge_targets = [nd for nd in nodes_by_depth[d] if nd["left"] and nd["right"]]
            if not merge_targets:
                continue
            parts_desc = []
            anims = []
            for nd in merge_targets:
                fc = BG_LEFT if nd["side"] == "left" else BG_RIGHT
                sc = STROKE_LEFT if nd["side"] == "left" else STROKE_RIGHT
                sorted_mob = make_row(nd["sorted_vals"], nd["x"], level_y[d], fill_c=fc, stroke_c=sc)
                for c in sorted_mob:
                    c[0].set_stroke(STROKE_SORTED, width=3.0)
                anims.append(ReplacementTransform(nd["mob"], sorted_mob))
                nd["mob"] = sorted_mob
                parts_desc.append(f"{{nd['left']['sorted_vals']}}+{{nd['right']['sorted_vals']}}→{{nd['sorted_vals']}}")

            b_up = make_banner(f"Trộn từ dưới lên (Tầng {{d}}): " + "  |  ".join(parts_desc), STROKE_SORTED)
            p_up = make_pill("Đã trộn: " + "  |  ".join(str(nd["sorted_vals"]) for nd in merge_targets), stroke_c=STROKE_SORTED)
            play_t(FadeTransform(banner, b_up), FadeTransform(pill, p_up), *anims, run_time=1.15 * s2)
            banner, pill = b_up, p_up
            wait_t(0.45 * s2)
        finish_step(2, 0.65 * P)

        # Bước 3: Chuyển sang sân khấu 2 con trỏ i, j
        left_half = root["left"]
        right_half = root["right"]
        left_vals = left_half["sorted_vals"]
        right_vals = right_half["sorted_vals"]

        fade_out_mobs = [root["mob"], tree_arrows]
        for d in range(2, max_d + 1):
            for nd in nodes_by_depth[d]:
                fade_out_mobs.append(nd["mob"])

        stage_w = min(1.08, 8.8 / max(n, 1))
        stage_h = 0.88
        stage_gap = 0.16
        stage_fz = 30 if n <= 6 else 24

        left_stage = make_row(left_vals, -3.15, 0.78, fill_c=BG_LEFT, stroke_c=STROKE_LEFT, w=stage_w, h=stage_h, gap=stage_gap, fz=stage_fz)
        right_stage = make_row(right_vals, 3.15, 0.78, fill_c=BG_RIGHT, stroke_c=STROKE_RIGHT, w=stage_w, h=stage_h, gap=stage_gap, fz=stage_fz)
        left_tag = Text("Nửa trái đã xếp", font_size=20, weight=BOLD, color=STROKE_LEFT).next_to(left_stage, UP, buff=0.52)
        right_tag = Text("Nửa phải đã xếp", font_size=20, weight=BOLD, color=STROKE_RIGHT).next_to(right_stage, UP, buff=0.52)

        res_step = stage_w + stage_gap
        res_sx = -((n - 1) * res_step) / 2.0
        res_y = -0.95

        def res_slot_pos(idx):
            return np.array([res_sx + idx * res_step, res_y, 0.0])

        empty_slots = VGroup()
        for k in range(n):
            slot = DashedVMobject(
                RoundedRectangle(width=stage_w, height=stage_h, corner_radius=CORNER_R * 0.75, stroke_color=TEXT_MUTED, stroke_width=2.0),
                num_dashes=16,
            ).move_to(res_slot_pos(k))
            empty_slots.add(slot)

        s3 = step_scale(3, 1.8 * P, P)
        b_final_intro = make_banner("[Trọng tâm] Trộn 2 con trỏ (i, j): so sánh đầu hai nửa và chọn số nhỏ hơn", STROKE_SORTED)
        p_final_intro = make_pill(f"Trái = {{left_vals}}   vs   Phải = {{right_vals}}", stroke_c=STROKE_LEFT)

        play_t(
            *[FadeOut(m) for m in fade_out_mobs],
            ReplacementTransform(left_half["mob"], left_stage),
            ReplacementTransform(right_half["mob"], right_stage),
            FadeIn(left_tag), FadeIn(right_tag), FadeIn(empty_slots),
            FadeTransform(banner, b_final_intro),
            FadeTransform(pill, p_final_intro),
            run_time=1.15 * s3,
        )
        banner, pill = b_final_intro, p_final_intro

        ptr_i = Text("i", font_size=24, weight=BOLD, color=STROKE_ACTIVE).next_to(left_stage[0], UP, buff=0.10)
        ptr_j = Text("j", font_size=24, weight=BOLD, color=STROKE_COMPARE).next_to(right_stage[0], UP, buff=0.10)
        play_t(FadeIn(ptr_i), FadeIn(ptr_j), run_time=0.45 * s3)
        finish_step(3, 0.5 * P)

        # Bước 4..4+n-1: Từng phần tử được chọn vào mảng kết quả
        i_idx, j_idx, k_idx = 0, 0, 0
        merged_cells = []
        merged_nums = []

        while i_idx < len(left_vals) and j_idx < len(right_vals):
            step_num = 4 + k_idx
            is_focus = k_idx in (0, 1)
            is_ff = FAST_FORWARD and (not is_focus)
            base_s = 1.1 * P if is_focus else (0.48 * P if is_ff else 0.85 * P)
            sk = step_scale(step_num, 2.0 * base_s, base_s)

            lv, rv = left_vals[i_idx], right_vals[j_idx]
            lc, rc = left_stage[i_idx], right_stage[j_idx]

            lc[0].set_stroke(STROKE_ACTIVE, width=4.0)
            rc[0].set_stroke(STROKE_ACTIVE, width=4.0)

            tag_txt = "[Trọng tâm] " if is_focus else ("[Tua nhanh] " if is_ff else "")
            if lv <= rv:
                b_cmp = make_banner(f"{{tag_txt}}L[{{i_idx}}] = {{lv}} ≤ R[{{j_idx}}] = {{rv}} → chọn {{lv}}", STROKE_ACTIVE)
                play_t(FadeTransform(banner, b_cmp), run_time=0.42 * sk)
                banner = b_cmp
                if is_focus:
                    play_t(Circumscribe(lc, color=STROKE_ACTIVE, buff=0.05), run_time=0.38 * sk)

                rc[0].set_stroke(STROKE_RIGHT, width=2.6)
                lc[0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
                play_t(lc.animate.shift(UP * 0.12), run_time=0.18 * sk, rate_func=there_and_back)
                move_anims = [lc.animate.move_to(res_slot_pos(k_idx))]
                i_idx += 1
                if i_idx < len(left_vals):
                    move_anims.append(ptr_i.animate.next_to(left_stage[i_idx], UP, buff=0.10))
                else:
                    move_anims.append(FadeOut(ptr_i))
                merged_cells.append(lc)
                merged_nums.append(lv)
            else:
                b_cmp = make_banner(f"{{tag_txt}}L[{{i_idx}}] = {{lv}} > R[{{j_idx}}] = {{rv}} → chọn {{rv}}", STROKE_ACTIVE)
                play_t(FadeTransform(banner, b_cmp), run_time=0.42 * sk)
                banner = b_cmp
                if is_focus:
                    play_t(Circumscribe(rc, color=STROKE_ACTIVE, buff=0.05), run_time=0.38 * sk)

                lc[0].set_stroke(STROKE_LEFT, width=2.6)
                rc[0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
                play_t(rc.animate.shift(UP * 0.12), run_time=0.18 * sk, rate_func=there_and_back)
                move_anims = [rc.animate.move_to(res_slot_pos(k_idx))]
                j_idx += 1
                if j_idx < len(right_vals):
                    move_anims.append(ptr_j.animate.next_to(right_stage[j_idx], UP, buff=0.10))
                else:
                    move_anims.append(FadeOut(ptr_j))
                merged_cells.append(rc)
                merged_nums.append(rv)

            p_step = make_pill(f"Đã trộn [{{k_idx + 1}}/{{n}}]: {{merged_nums}}", stroke_c=STROKE_SORTED)
            play_t(*move_anims, FadeTransform(pill, p_step), run_time=0.75 * sk, rate_func=smooth)
            pill = p_step
            finish_step(step_num, (0.45 if is_focus else 0.22) * P)
            k_idx += 1

        while i_idx < len(left_vals):
            step_num = 4 + k_idx
            sk = step_scale(step_num, 1.3 * P, 0.7 * P if FAST_FORWARD else P)
            lv = left_vals[i_idx]
            lc = left_stage[i_idx]
            b_rem = make_banner(f"Nửa phải hết → chép phần tử còn lại bên trái: {{lv}}", STROKE_SORTED)
            lc[0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
            move_anims = [FadeTransform(banner, b_rem), lc.animate.move_to(res_slot_pos(k_idx))]
            i_idx += 1
            if i_idx < len(left_vals):
                move_anims.append(ptr_i.animate.next_to(left_stage[i_idx], UP, buff=0.10))
            else:
                move_anims.append(FadeOut(ptr_i))
            merged_cells.append(lc)
            merged_nums.append(lv)
            p_step = make_pill(f"Đã trộn [{{k_idx + 1}}/{{n}}]: {{merged_nums}}", stroke_c=STROKE_SORTED)
            play_t(*move_anims, FadeTransform(pill, p_step), run_time=0.72 * sk, rate_func=smooth)
            banner, pill = b_rem, p_step
            finish_step(step_num, 0.28 * P)
            k_idx += 1

        while j_idx < len(right_vals):
            step_num = 4 + k_idx
            sk = step_scale(step_num, 1.3 * P, 0.7 * P if FAST_FORWARD else P)
            rv = right_vals[j_idx]
            rc = right_stage[j_idx]
            b_rem = make_banner(f"Nửa trái hết → chép phần tử còn lại bên phải: {{rv}}", STROKE_SORTED)
            rc[0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
            move_anims = [FadeTransform(banner, b_rem), rc.animate.move_to(res_slot_pos(k_idx))]
            j_idx += 1
            if j_idx < len(right_vals):
                move_anims.append(ptr_j.animate.next_to(right_stage[j_idx], UP, buff=0.10))
            else:
                move_anims.append(FadeOut(ptr_j))
            merged_cells.append(rc)
            merged_nums.append(rv)
            p_step = make_pill(f"Đã trộn [{{k_idx + 1}}/{{n}}]: {{merged_nums}}", stroke_c=STROKE_SORTED)
            play_t(*move_anims, FadeTransform(pill, p_step), run_time=0.72 * sk, rate_func=smooth)
            banner, pill = b_rem, p_step
            finish_step(step_num, 0.28 * P)
            k_idx += 1

        outro_k = 4 + n
        s_end = step_scale(outro_k, 1.9 * P, P)
        b_done = make_banner("Hoàn tất Merge Sort! Độ phức tạp luôn là O(n log n)", STROKE_SORTED)
        p_done = make_pill(f"Kết quả: {{merged_nums}}", stroke_c=STROKE_SORTED)
        play_t(
            FadeOut(empty_slots), FadeOut(left_tag), FadeOut(right_tag),
            FadeTransform(banner, b_done),
            FadeTransform(pill, p_done),
            run_time=0.65 * s_end,
        )
        play_t(*[Indicate(c, color=STROKE_SORTED, scale_factor=1.06) for c in merged_cells], run_time=0.7 * s_end)
        finish_step(outro_k, 1.4 * P)
'''


def render_selection_sort_template(params: dict[str, Any] | None = None) -> str:
    """Sinh code Manim tham số hóa ĐẦY ĐỦ cho Selection Sort (bảng màu ấm, nhịp có điểm nhấn, đồng bộ bước)."""
    params = params or {}
    arr = _sanitize_int_array(params.get("array"), default=[29, 10, 14, 37, 13, 8])
    title_text = str(params.get("title") or "Selection Sort — Full Algorithm Trace")[:60]
    pace = _sanitize_pace(params.get("pace"), default=1.0)
    default_focus = {1, 2} if len(arr) >= 4 else {1}
    prelude = _template_preamble(arr=arr, pace=pace, params=params, default_focus=default_focus)

    return prelude + f'''
        box_w = min(1.22, 8.8 / max(n, 1))
        box_h = box_w
        gap = 0.25
        step_x = box_w + gap
        start_x = -((n - 1) * step_x) / 2.0
        base_y = -0.15

        def slot_pos(idx):
            return np.array([start_x + idx * step_x, base_y, 0.0])

        title = Text({title_text!r}, font_size=34, weight=BOLD, color=TEXT_PRIMARY).to_edge(UP, buff=0.32)
        if title.width > 12.2:
            title.scale_to_fit_width(12.2)

        def make_banner(txt, col=STROKE_COMPARE):
            b = Text(txt, font_size=24, weight=BOLD, color=col).next_to(title, DOWN, buff=0.22)
            if b.width > 12.2:
                b.scale_to_fit_width(12.2)
            return b

        cells = []
        idx_labels = VGroup()
        num_fz = 32 if n <= 6 else 26
        for i, v in enumerate(values):
            rect = RoundedRectangle(width=box_w, height=box_h, corner_radius=CORNER_R, fill_color=BG_DEFAULT, fill_opacity=1.0, stroke_color=STROKE_DEFAULT, stroke_width=2.8)
            num = Text(str(v), font_size=num_fz, weight=BOLD, color=TEXT_PRIMARY)
            cells.append(VGroup(rect, num).move_to(slot_pos(i)))
            idx_labels.add(Text(str(i), font_size=20, color=TEXT_MUTED).next_to(slot_pos(i), DOWN, buff=box_h / 2 + 0.18))

        banner = make_banner(f"Mảng đầu vào: {{values}} → mỗi lượt chọn phần tử nhỏ nhất", ACCENT_BANNER)
        legend = make_legend("Đang quét")
        s0 = step_scale(0, 1.4 * P, P)
        play_t(FadeIn(title), FadeIn(banner), FadeIn(VGroup(*cells)), FadeIn(idx_labels), FadeIn(legend), run_time=1.0 * s0)
        finish_step(0, 0.6 * P)

        arr_state = list(values)
        max_focus = max(FOCUS_SET) if FOCUS_SET else 1
        for i in range(n - 1):
            pass_num = i + 1
            is_focus = pass_num in FOCUS_SET
            is_ff = FAST_FORWARD and (not is_focus) and (pass_num > max_focus)
            base_s = 1.1 * P if is_focus else (0.42 * P if is_ff else 0.85 * P)
            est_dur = (2.6 + (n - 1 - i) * (0.45 if is_ff else 0.75)) * base_s
            sc = step_scale(pass_num, est_dur, base_s)

            min_idx = i
            cells[min_idx][0].set_fill(BG_ACTIVE).set_stroke(STROKE_ACTIVE, width=4.0)
            min_tag = Text("min", font_size=20, weight=BOLD, color=STROKE_ACTIVE).next_to(slot_pos(min_idx), UP, buff=box_h / 2 + 0.14)
            tag_txt = "[Trọng tâm] " if is_focus else ("[Tua nhanh] " if is_ff else "")
            b_pass = make_banner(f"{{tag_txt}}Lượt {{pass_num}}: Quét [{{i}}..{{n - 1}}] → min tạm = {{arr_state[min_idx]}}", STROKE_ACTIVE)
            play_t(FadeTransform(banner, b_pass), FadeIn(min_tag), run_time=0.52 * sc)
            banner = b_pass

            for j in range(i + 1, n):
                cells[j][0].set_fill(BG_COMPARE).set_stroke(STROKE_COMPARE, width=3.5)
                wait_t((0.26 if is_focus else 0.12) * sc)
                if arr_state[j] < arr_state[min_idx]:
                    cells[min_idx][0].set_fill(BG_DEFAULT).set_stroke(STROKE_DEFAULT, width=2.8)
                    min_idx = j
                    cells[min_idx][0].set_fill(BG_ACTIVE).set_stroke(STROKE_ACTIVE, width=4.0)
                    b_new = make_banner(f"{{tag_txt}}Cập nhật min mới = {{arr_state[min_idx]}} tại [{{min_idx}}]", STROKE_ACTIVE)
                    play_t(
                        FadeTransform(banner, b_new),
                        min_tag.animate.next_to(slot_pos(min_idx), UP, buff=box_h / 2 + 0.14),
                        Indicate(cells[min_idx], color=STROKE_ACTIVE),
                        run_time=0.52 * sc,
                    )
                    banner = b_new
                else:
                    cells[j][0].set_fill(BG_DEFAULT).set_stroke(STROKE_DEFAULT, width=2.8)

            if min_idx != i:
                if is_focus and not step_durs:
                    zoom_focus((slot_pos(i) + slot_pos(min_idx)) / 2.0, factor=0.86, rt=0.35 * sc)
                b_sw = make_banner(f"{{tag_txt}}Đổi chỗ [{{i}}] ({{arr_state[i]}}) ↔ min [{{min_idx}}] ({{arr_state[min_idx]}})", STROKE_SORTED)
                play_t(cells[i].animate.shift(UP * 0.14), cells[min_idx].animate.shift(UP * 0.14), run_time=0.22 * sc, rate_func=there_and_back)
                arr_state[i], arr_state[min_idx] = arr_state[min_idx], arr_state[i]
                cells[i], cells[min_idx] = cells[min_idx], cells[i]
                cells[i][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
                play_t(
                    FadeTransform(banner, b_sw),
                    FadeOut(min_tag),
                    cells[i].animate(path_arc=-0.75).move_to(slot_pos(i)),
                    cells[min_idx].animate(path_arc=-0.75).move_to(slot_pos(min_idx)),
                    run_time=0.85 * sc,
                    rate_func=smooth,
                )
                banner = b_sw
                if is_focus and not step_durs:
                    zoom_reset(rt=0.32 * sc)
            else:
                cells[i][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
                b_keep = make_banner(f"{{tag_txt}}[{{i}}] ({{arr_state[i]}}) đã nhỏ nhất → giữ nguyên", STROKE_SORTED)
                play_t(FadeTransform(banner, b_keep), FadeOut(min_tag), run_time=0.5 * sc)
                banner = b_keep
            finish_step(pass_num, (0.6 if is_focus else 0.25) * P)

        s_end = step_scale(n, 1.8 * P, P)
        cells[n - 1][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
        b_done = make_banner(f"Hoàn tất Selection Sort — O(n^2) so sánh, O(n) hoán đổi: {{arr_state}}", STROKE_SORTED)
        play_t(FadeTransform(banner, b_done), run_time=0.55 * s_end)
        play_t(*[Indicate(c, color=STROKE_SORTED, scale_factor=1.06) for c in cells], run_time=0.7 * s_end)
        finish_step(n, 1.4 * P)
'''


def render_bubble_sort_template(params: dict[str, Any] | None = None) -> str:
    """Sinh code Manim tham số hóa ĐẦY ĐỦ cho Bubble Sort (bảng màu ấm, nhịp có điểm nhấn, đồng bộ bước)."""
    params = params or {}
    arr = _sanitize_int_array(params.get("array"), default=[52, 18, 41, 9, 33, 24])
    title_text = str(params.get("title") or "Bubble Sort — Full Algorithm Trace")[:60]
    pace = _sanitize_pace(params.get("pace"), default=1.0)
    default_focus = {1, 2} if len(arr) >= 4 else {1}
    prelude = _template_preamble(arr=arr, pace=pace, params=params, default_focus=default_focus)

    return prelude + f'''
        box_w = min(1.22, 8.8 / max(n, 1))
        box_h = box_w
        gap = 0.25
        step_x = box_w + gap
        start_x = -((n - 1) * step_x) / 2.0
        base_y = -0.15

        def slot_pos(idx):
            return np.array([start_x + idx * step_x, base_y, 0.0])

        title = Text({title_text!r}, font_size=34, weight=BOLD, color=TEXT_PRIMARY).to_edge(UP, buff=0.32)
        if title.width > 12.2:
            title.scale_to_fit_width(12.2)

        def make_banner(txt, col=ACCENT_BANNER):
            b = Text(txt, font_size=24, weight=BOLD, color=col).next_to(title, DOWN, buff=0.22)
            if b.width > 12.2:
                b.scale_to_fit_width(12.2)
            return b

        cells = []
        idx_labels = VGroup()
        num_fz = 32 if n <= 6 else 26
        for i, v in enumerate(values):
            rect = RoundedRectangle(width=box_w, height=box_h, corner_radius=CORNER_R, fill_color=BG_DEFAULT, fill_opacity=1.0, stroke_color=STROKE_DEFAULT, stroke_width=2.8)
            num = Text(str(v), font_size=num_fz, weight=BOLD, color=TEXT_PRIMARY)
            cells.append(VGroup(rect, num).move_to(slot_pos(i)))
            idx_labels.add(Text(str(i), font_size=20, color=TEXT_MUTED).next_to(slot_pos(i), DOWN, buff=box_h / 2 + 0.18))

        banner = make_banner(f"Mảng đầu vào: {{values}} → đẩy dần phần tử lớn nhất sang phải", STROKE_COMPARE)
        legend = make_legend("Cặp kề nhau")
        s0 = step_scale(0, 1.4 * P, P)
        play_t(FadeIn(title), FadeIn(banner), FadeIn(VGroup(*cells)), FadeIn(idx_labels), FadeIn(legend), run_time=1.0 * s0)
        finish_step(0, 0.6 * P)

        arr_state = list(values)
        max_focus = max(FOCUS_SET) if FOCUS_SET else 1
        step_k = 0
        for p in range(n - 1):
            step_k += 1
            is_focus = step_k in FOCUS_SET
            is_ff = FAST_FORWARD and (not is_focus) and (step_k > max_focus)
            base_s = 1.1 * P if is_focus else (0.42 * P if is_ff else 0.85 * P)
            est_dur = (2.2 + (n - 1 - p) * (0.55 if is_ff else 0.95)) * base_s
            sc = step_scale(step_k, est_dur, base_s)

            swapped = False
            tag_txt = "[Trọng tâm] " if is_focus else ("[Tua nhanh] " if is_ff else "")
            b_p = make_banner(f"{{tag_txt}}Lượt {{p + 1}}: So sánh các cặp liền kề [0..{{n - 1 - p}}]", STROKE_ACTIVE)
            play_t(FadeOut(banner), FadeIn(b_p), run_time=0.35 * sc)
            banner = b_p

            if is_focus and not step_durs:
                zoom_focus(slot_pos((n - 1 - p) // 2), factor=0.88, rt=0.30 * sc)

            for j in range(n - 1 - p):
                cells[j][0].set_fill(BG_ACTIVE).set_stroke(STROKE_ACTIVE, width=3.6)
                cells[j + 1][0].set_fill(BG_COMPARE).set_stroke(STROKE_COMPARE, width=3.6)
                if not is_ff:
                    wait_t((0.24 if is_focus else 0.12) * sc)
                if arr_state[j] > arr_state[j + 1]:
                    swapped = True
                    if not is_ff:
                        play_t(cells[j].animate.shift(UP * 0.12), cells[j + 1].animate.shift(UP * 0.12), run_time=0.16 * sc, rate_func=there_and_back)
                    arr_state[j], arr_state[j + 1] = arr_state[j + 1], arr_state[j]
                    cells[j], cells[j + 1] = cells[j + 1], cells[j]
                    play_t(
                        cells[j].animate(path_arc=-0.65).move_to(slot_pos(j)),
                        cells[j + 1].animate(path_arc=-0.65).move_to(slot_pos(j + 1)),
                        run_time=(0.60 if is_focus else 0.40) * sc,
                        rate_func=smooth,
                    )
                elif not is_ff:
                    wait_t(0.10 * sc)
                cells[j][0].set_fill(BG_DEFAULT).set_stroke(STROKE_DEFAULT, width=2.8)
                cells[j + 1][0].set_fill(BG_DEFAULT).set_stroke(STROKE_DEFAULT, width=2.8)

            locked = n - 1 - p
            cells[locked][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
            play_t(Indicate(cells[locked], color=STROKE_SORTED, scale_factor=1.08), run_time=0.42 * sc)
            if is_focus and not step_durs:
                zoom_reset(rt=0.30 * sc)
            if not swapped:
                for k in range(locked):
                    cells[k][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
                finish_step(step_k, 0.35 * P)
                break
            finish_step(step_k, (0.55 if is_focus else 0.25) * P)

        outro_k = step_k + 1
        s_end = step_scale(outro_k, 1.8 * P, P)
        cells[0][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
        b_done = make_banner(f"Hoàn tất Bubble Sort: {{arr_state}}", STROKE_SORTED)
        play_t(FadeOut(banner), FadeIn(b_done), run_time=0.40 * s_end)
        play_t(*[Indicate(c, color=STROKE_SORTED, scale_factor=1.06) for c in cells], run_time=0.7 * s_end)
        finish_step(outro_k, 1.4 * P)
'''


def render_quicksort_template(params: dict[str, Any] | None = None) -> str:
    """Sinh code Manim tham số hóa ĐẦY ĐỦ cho QuickSort (Lomuto, bảng màu ấm, điểm nhấn pivot & đồng bộ bước)."""
    params = params or {}
    arr = _sanitize_int_array(params.get("array"), default=[38, 12, 45, 7, 29, 21])
    title_text = str(params.get("title") or "QuickSort (Lomuto) — Full Algorithm Trace")[:60]
    pace = _sanitize_pace(params.get("pace"), default=1.0)
    prelude = _template_preamble(arr=arr, pace=pace, params=params, default_focus={1})

    return prelude + f'''
        BG_PIVOT = BG_ACTIVE
        STROKE_PIVOT = STROKE_ACTIVE
        BG_LE = BG_COMPARE
        STROKE_LE = STROKE_COMPARE

        box_w = min(1.22, 8.8 / max(n, 1))
        box_h = box_w
        gap = 0.25
        step_x = box_w + gap
        start_x = -((n - 1) * step_x) / 2.0
        base_y = -0.15

        def slot_pos(idx):
            return np.array([start_x + idx * step_x, base_y, 0.0])

        title = Text({title_text!r}, font_size=34, weight=BOLD, color=TEXT_PRIMARY).to_edge(UP, buff=0.32)
        if title.width > 12.2:
            title.scale_to_fit_width(12.2)

        def make_banner(txt, col=STROKE_LE):
            b = Text(txt, font_size=24, weight=BOLD, color=col).next_to(title, DOWN, buff=0.22)
            if b.width > 12.2:
                b.scale_to_fit_width(12.2)
            return b

        cells = []
        idx_labels = VGroup()
        num_fz = 32 if n <= 6 else 26
        for i, v in enumerate(values):
            rect = RoundedRectangle(width=box_w, height=box_h, corner_radius=CORNER_R, fill_color=BG_DEFAULT, fill_opacity=1.0, stroke_color=STROKE_DEFAULT, stroke_width=2.8)
            num = Text(str(v), font_size=num_fz, weight=BOLD, color=TEXT_PRIMARY)
            cells.append(VGroup(rect, num).move_to(slot_pos(i)))
            idx_labels.add(Text(str(i), font_size=20, color=TEXT_MUTED).next_to(slot_pos(i), DOWN, buff=box_h / 2 + 0.18))

        banner = make_banner(f"Mảng đầu vào: {{values}} → phân hoạch Lomuto chọn phần tử cuối làm pivot", ACCENT_BANNER)
        legend = make_legend("≤ pivot")
        s0 = step_scale(0, 1.4 * P, P)
        play_t(FadeIn(title), FadeIn(banner), FadeIn(VGroup(*cells)), FadeIn(idx_labels), FadeIn(legend), run_time=1.0 * s0)
        finish_step(0, 0.6 * P)

        arr_state = list(values)
        locked = set()
        step_k = 0
        max_focus = max(FOCUS_SET) if FOCUS_SET else 1

        def qsort(lo, hi):
            nonlocal banner, step_k
            if lo > hi:
                return
            if lo == hi:
                locked.add(lo)
                cells[lo][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
                return

            step_k += 1
            cur_step = step_k
            is_focus = cur_step in FOCUS_SET
            is_ff = FAST_FORWARD and (not is_focus) and (cur_step > max_focus)
            base_s = 1.05 * P if is_focus else (0.35 * P if is_ff else 0.78 * P)
            est_dur = (2.6 + (hi - lo) * (0.35 if is_ff else 0.65)) * base_s
            sc = step_scale(cur_step, est_dur, base_s)

            pivot_val = arr_state[hi]
            cells[hi][0].set_fill(BG_PIVOT).set_stroke(STROKE_PIVOT, width=4.0)
            pivot_tag = Text("pivot", font_size=20, weight=BOLD, color=STROKE_PIVOT).next_to(slot_pos(hi), UP, buff=box_h / 2 + 0.14)
            tag_txt = "[Trọng tâm] " if is_focus else ("[Tua nhanh] " if is_ff else "")
            b_pv = make_banner(f"{{tag_txt}}Phân hoạch [{{lo}}..{{hi}}]: chọn pivot = {{pivot_val}} tại [{{hi}}]", STROKE_PIVOT)
            play_t(FadeOut(banner), FadeIn(b_pv), FadeIn(pivot_tag), run_time=0.38 * sc)
            banner = b_pv
            if is_focus:
                play_t(Circumscribe(cells[hi], color=STROKE_PIVOT, buff=0.06), run_time=0.40 * sc)
                if not step_durs:
                    zoom_focus((slot_pos(lo) + slot_pos(hi)) / 2.0, factor=0.87, rt=0.28 * sc)

            i = lo - 1
            for j in range(lo, hi):
                cells[j][0].set_stroke(STROKE_PIVOT, width=3.4)
                if not is_ff:
                    wait_t((0.20 if is_focus else 0.10) * sc)
                if arr_state[j] <= pivot_val:
                    i += 1
                    cells[j][0].set_fill(BG_LE).set_stroke(STROKE_LE, width=3.2)
                    if i != j:
                        if not is_ff:
                            play_t(cells[i].animate.shift(UP * 0.12), cells[j].animate.shift(UP * 0.12), run_time=0.16 * sc, rate_func=there_and_back)
                        arr_state[i], arr_state[j] = arr_state[j], arr_state[i]
                        cells[i], cells[j] = cells[j], cells[i]
                        play_t(
                            cells[i].animate(path_arc=-0.75).move_to(slot_pos(i)),
                            cells[j].animate(path_arc=-0.75).move_to(slot_pos(j)),
                            run_time=(0.65 if is_focus else 0.42) * sc,
                            rate_func=smooth,
                        )
                else:
                    cells[j][0].set_stroke(STROKE_DEFAULT, width=2.8)

            p_idx = i + 1
            if p_idx != hi:
                if not is_ff:
                    play_t(cells[p_idx].animate.shift(UP * 0.14), cells[hi].animate.shift(UP * 0.14), run_time=0.18 * sc, rate_func=there_and_back)
                arr_state[p_idx], arr_state[hi] = arr_state[hi], arr_state[p_idx]
                cells[p_idx], cells[hi] = cells[hi], cells[p_idx]
                play_t(
                    cells[p_idx].animate(path_arc=-0.75).move_to(slot_pos(p_idx)),
                    cells[hi].animate(path_arc=-0.75).move_to(slot_pos(hi)),
                    pivot_tag.animate.next_to(slot_pos(p_idx), UP, buff=box_h / 2 + 0.14),
                    run_time=0.72 * sc,
                    rate_func=smooth,
                )

            locked.add(p_idx)
            for k in range(lo, hi + 1):
                if k in locked:
                    cells[k][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
                else:
                    cells[k][0].set_fill(BG_DEFAULT).set_stroke(STROKE_DEFAULT, width=2.8)

            b_pl = make_banner(f"{{tag_txt}}Đặt pivot {{pivot_val}} vào đúng vị trí [{{p_idx}}] → {{arr_state}}", STROKE_SORTED)
            play_t(FadeOut(banner), FadeIn(b_pl), FadeOut(pivot_tag), run_time=0.38 * sc)
            banner = b_pl
            if is_focus and not step_durs:
                zoom_reset(rt=0.24 * sc)
            finish_step(cur_step, (0.50 if is_focus else 0.18) * P)

            qsort(lo, p_idx - 1)
            qsort(p_idx + 1, hi)

        qsort(0, n - 1)
        outro_k = step_k + 1
        s_end = step_scale(outro_k, 1.5 * P, P)
        for k in range(n):
            cells[k][0].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)

        b_done = make_banner(f"Hoàn tất QuickSort — Trung bình O(n log n): {{arr_state}}", STROKE_SORTED)
        play_t(FadeOut(banner), FadeIn(b_done), run_time=0.40 * s_end)
        play_t(*[Indicate(c, color=STROKE_SORTED, scale_factor=1.06) for c in cells], run_time=0.55 * s_end)
        finish_step(outro_k, 1.1 * P)
'''


def sanitize_reservoir_params(params: dict[str, Any] | None = None) -> tuple[int, list[str], int]:
    """Chuẩn hóa tham số cho mẫu Reservoir Sampling (`k`, `stream_items`, `replace_slot`)."""
    clean = params if isinstance(params, dict) else {}
    try:
        k = int(clean.get("k") if clean.get("k") is not None else 5)
    except (TypeError, ValueError):
        k = 5
    k = max(3, min(6, k))

    raw_items = clean.get("stream_items")
    items: list[str] = []
    if isinstance(raw_items, (list, tuple)):
        for it in raw_items:
            s = re.sub(r"\s+", " ", str(it or "").strip())[:8]
            if s:
                items.append(s)
    if len(items) < k + 2:
        items = [f"T{i + 1}" for i in range(max(k + 2, 7))]
    else:
        items = items[:10]

    try:
        replace_slot = int(
            clean.get("replace_slot") if clean.get("replace_slot") is not None else (2 % k)
        )
    except (TypeError, ValueError):
        replace_slot = 2 % k
    replace_slot = max(0, min(k - 1, replace_slot))
    return k, items, replace_slot


def sanitize_mapreduce_lines(params: dict[str, Any] | None = None) -> list[str]:
    """Chuẩn hóa danh sách dòng đầu vào cho mẫu MapReduce WordCount (`2..3` dòng ngắn)."""
    clean = params if isinstance(params, dict) else {}
    raw_lines = clean.get("lines")
    parsed: list[str] = []
    if isinstance(raw_lines, str):
        raw_lines = [seg for seg in re.split(r"[\n,;]+", raw_lines) if seg.strip()]
    if isinstance(raw_lines, (list, tuple)):
        for line in raw_lines:
            words = re.findall(r"[A-Za-z0-9_]+", str(line or "").lower())[:4]
            if words:
                parsed.append(" ".join(words))
    if len(parsed) < 2:
        return ["spark data", "spark stream"]
    return parsed[:3]


def render_reservoir_sampling_template(params: dict[str, Any] | None = None) -> str:
    """Sinh code Manim cho Reservoir Sampling (Luồng dữ liệu -> Hộp mẫu kích thước cố định k)."""
    params = params or {}
    is_en = str(params.get("language") or "vi").strip().lower().startswith("en")
    k, stream_items, replace_slot = sanitize_reservoir_params(params)
    default_title = (
        f"Reservoir Sampling — Data Stream & {k}-Slot Box"
        if is_en
        else f"Reservoir Sampling — Luồng dữ liệu & Hộp {k} ô"
    )
    title_text = str(params.get("title") or default_title)[:60]
    pace = _sanitize_pace(params.get("pace"), default=1.0)
    prelude = _template_preamble(
        arr=list(range(k)),
        pace=pace,
        params=params,
        default_focus={2, 4},
    )
    lane_label_str = "Data stream:" if is_en else "Luồng dữ liệu:"
    box_title_str = f"Fixed reservoir (s = {k} slots)" if is_en else f"Hộp mẫu cố định (s = {k} ô)"
    b0_str = f"Infinite stream, yet memory holds exactly {k} items!" if is_en else f"Luồng vô hạn nhưng bộ nhớ chỉ giữ đúng {k} phần tử!"
    legend_str = "Incoming item" if is_en else "Luồng vào"
    b1_str = f"Step 1: Fill the reservoir with the first {k} items" if is_en else f"Bước 1: Đưa {k} phần tử đầu tiên vào lấp đầy hộp mẫu"
    b2_tmpl = (
        f"[Focus] Item {{next_lbl}} arrives (n = {k + 1}): keep with odds {k}/{k + 1}"
        if is_en
        else f"[Trọng tâm] Phần tử {{next_lbl}} tới (n = {k + 1}): giữ với xác suất {k}/{k + 1}"
    )
    prob_keep_str = "P(keep)" if is_en else "P(giữ)"
    b3_str = (
        "[Fast-forward] As n grows to 100 then 1000, s/n shrinks but stays > 0"
        if is_en
        else "[Tua nhanh] Khi n tăng tới 100 rồi 1000, thanh s/n thu nhỏ dần nhưng > 0"
    )
    b4_str = (
        "[Focus] Track 1 item inside the reservoir at step n + 1"
        if is_en
        else "[Trọng tâm] Theo dõi 1 phần tử trong hộp ở bước n + 1"
    )
    f1_str = f"In box: {k}/n" if is_en else f"Đang ở trong hộp: {k}/n"
    f2_str = "× Survives step n+1: n/(n+1)" if is_en else "× Sống sót qua bước n+1: n/(n+1)"
    b5_str = (
        f"Done: Every item in the stream shares equal odds {k}/n"
        if is_en
        else f"Hoàn tất: Mọi phần tử trong luồng đều có xác suất {k}/n"
    )

    return prelude + f'''
        K = {k!r}
        stream_labels = {stream_items!r}
        replace_idx = {replace_slot!r}

        title = Text({title_text!r}, font_size=33, weight=BOLD, color=TEXT_PRIMARY).to_edge(UP, buff=0.28)
        if title.width > 12.2:
            title.scale_to_fit_width(12.2)

        def make_banner(txt, col=ACCENT_BANNER):
            b = Text(txt, font_size=23, weight=BOLD, color=col).next_to(title, DOWN, buff=0.18)
            if b.width > 12.4:
                b.scale_to_fit_width(12.4)
            return b

        # Làn luồng dữ liệu phía trên (y = 1.38)
        stream_y = 1.38
        lane = Line(np.array([-5.8, stream_y - 0.44, 0]), np.array([3.6, stream_y - 0.44, 0]), color=STROKE_DEFAULT, stroke_width=2.0)
        lane_lbl = Text({lane_label_str!r}, font_size=20, weight=BOLD, color=TEXT_MUTED).move_to(np.array([-5.0, stream_y + 0.42, 0]))
        counter_rect = RoundedRectangle(width=2.3, height=0.68, corner_radius=0.12, fill_color=PILL_BG, fill_opacity=1.0, stroke_color=STROKE_COMPARE, stroke_width=2.4).move_to(np.array([4.9, stream_y, 0]))
        counter_txt = Text("n = 0", font_size=24, weight=BOLD, color=STROKE_COMPARE).move_to(counter_rect.get_center())

        def make_stream_pill(label, x_pos, fc=BG_COMPARE, sc=STROKE_COMPARE):
            r = RoundedRectangle(width=0.92, height=0.58, corner_radius=0.10, fill_color=fc, fill_opacity=1.0, stroke_color=sc, stroke_width=2.6)
            t = Text(label, font_size=20, weight=BOLD, color=TEXT_PRIMARY)
            if t.width > 0.78:
                t.scale_to_fit_width(0.78)
            return VGroup(r, t).move_to(np.array([x_pos, stream_y, 0]))

        # Hộp mẫu k ô ở giữa (y = -0.35)
        box_y = -0.35
        slot_w = min(1.32, 7.6 / max(K, 1))
        slot_h = 1.05
        slot_gap = 0.24
        step_x = slot_w + slot_gap
        start_x = -((K - 1) * step_x) / 2.0

        def slot_pos(idx):
            return np.array([start_x + idx * step_x, box_y, 0.0])

        outer_w = K * step_x + 0.6
        reservoir_frame = RoundedRectangle(width=outer_w, height=1.75, corner_radius=0.18, fill_color=PILL_BG, fill_opacity=0.65, stroke_color=STROKE_DEFAULT, stroke_width=2.4).move_to(np.array([0.0, box_y - 0.05, 0.0]))
        reservoir_title = Text({box_title_str!r}, font_size=20, weight=BOLD, color=TEXT_PRIMARY).next_to(reservoir_frame, UP, buff=0.10)

        slots = []
        slot_idx_lbls = VGroup()
        slot_texts = [None] * K
        for i in range(K):
            r = RoundedRectangle(width=slot_w, height=slot_h, corner_radius=CORNER_R, fill_color=BG_DEFAULT, fill_opacity=1.0, stroke_color=STROKE_DEFAULT, stroke_width=2.5).move_to(slot_pos(i))
            slots.append(r)
            slot_idx_lbls.add(Text(f"[{{i}}]", font_size=17, color=TEXT_MUTED).next_to(r, DOWN, buff=0.10))

        banner = make_banner({b0_str!r}, STROKE_ACTIVE)
        legend = make_legend({legend_str!r})

        # Bước 0: Giới thiệu làn luồng & hộp rỗng
        s0 = step_scale(0, 1.4 * P, P)
        play_t(
            FadeIn(title),
            FadeIn(banner),
            FadeIn(lane),
            FadeIn(lane_lbl),
            FadeIn(counter_rect),
            FadeIn(counter_txt),
            FadeIn(reservoir_frame),
            FadeIn(reservoir_title),
            FadeIn(VGroup(*slots)),
            FadeIn(slot_idx_lbls),
            FadeIn(legend),
            run_time=0.95 * s0,
        )
        finish_step(0, 0.45 * P)

        # Bước 1: Đưa K phần tử đầu tiên vào hộp (giữ hết) - gộp batch để render nhanh
        s1 = step_scale(1, 2.4 * P, P)
        b1 = make_banner({b1_str!r}, STROKE_SORTED)
        pills = [make_stream_pill(stream_labels[i], -3.5 + i * 1.15, BG_ACTIVE, STROKE_ACTIVE) for i in range(K)]
        play_t(FadeOut(banner), FadeIn(b1), FadeIn(VGroup(*pills)), run_time=0.45 * s1)
        banner = b1
        new_cnt = Text(f"n = {{K}}", font_size=24, weight=BOLD, color=STROKE_COMPARE).move_to(counter_rect.get_center())
        play_t(
            LaggedStart(*[pills[i].animate(path_arc=-0.4).move_to(slot_pos(i)) for i in range(K)], lag_ratio=0.18),
            FadeOut(counter_txt),
            FadeIn(new_cnt),
            run_time=1.20 * s1,
            rate_func=smooth,
        )
        counter_txt = new_cnt
        self.remove(*pills)
        for i in range(K):
            slots[i].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.0)
            in_lbl = Text(stream_labels[i], font_size=24, weight=BOLD, color=TEXT_PRIMARY).move_to(slot_pos(i))
            if in_lbl.width > slot_w - 0.16:
                in_lbl.scale_to_fit_width(slot_w - 0.16)
            self.add(in_lbl)
            slot_texts[i] = in_lbl
        finish_step(1, 0.45 * P)

        # Bước 2 (Trọng tâm): Phần tử thứ K+1 tới -> thanh xác suất K/(K+1) & thay thế ngẫu nhiên 1 ô
        s2 = step_scale(2, 3.2 * P, 1.05 * P)
        next_lbl = stream_labels[K]
        arriving = make_stream_pill(next_lbl, 1.9, BG_ACTIVE, STROKE_ACTIVE)
        b2 = make_banner(f{b2_tmpl!r}, STROKE_ACTIVE)
        cnt_k1 = Text(f"n = {{K + 1}}", font_size=24, weight=BOLD, color=STROKE_ACTIVE).move_to(counter_rect.get_center())

        bar_y = -2.12
        bar_max_w = 5.2
        bar_bg = RoundedRectangle(width=bar_max_w, height=0.42, corner_radius=0.10, fill_color=BG_DEFAULT, fill_opacity=1.0, stroke_color=STROKE_DEFAULT, stroke_width=2.0).move_to(np.array([-0.2, bar_y, 0]))
        ratio_1 = K / (K + 1.0)
        fill_w1 = max(0.25, bar_max_w * ratio_1)
        bar_fill = RoundedRectangle(width=fill_w1, height=0.36, corner_radius=0.08, fill_color=BG_ACTIVE, fill_opacity=1.0, stroke_width=0.0).align_to(bar_bg, LEFT).shift(RIGHT * 0.03)
        bar_fill.set_y(bar_y)
        prob_txt = Text(f"{prob_keep_str} = {{K}}/{{K + 1}} ≈ {{int(round(ratio_1 * 100))}}%", font_size=21, weight=BOLD, color=STROKE_ACTIVE).next_to(bar_bg, RIGHT, buff=0.28)
        play_t(
            FadeOut(banner), FadeIn(b2),
            FadeIn(arriving), FadeOut(counter_txt), FadeIn(cnt_k1),
            FadeIn(bar_bg), FadeIn(bar_fill), FadeIn(prob_txt),
            run_time=0.55 * s2,
        )
        banner = b2
        counter_txt = cnt_k1

        old_txt = slot_texts[replace_idx]
        slots[replace_idx].set_fill(BG_ACTIVE).set_stroke(STROKE_ACTIVE, width=3.8)
        play_t(
            Circumscribe(arriving, color=STROKE_ACTIVE, buff=0.06),
            slots[replace_idx].animate.shift(UP * 0.12),
            old_txt.animate.shift(UP * 0.12),
            run_time=0.42 * s2,
            rate_func=there_and_back,
        )
        new_in = Text(next_lbl, font_size=24, weight=BOLD, color=TEXT_PRIMARY).move_to(slot_pos(replace_idx))
        if new_in.width > slot_w - 0.16:
            new_in.scale_to_fit_width(slot_w - 0.16)
        play_t(
            old_txt.animate(path_arc=0.6).shift(RIGHT * 2.0 + DOWN * 0.8).set_opacity(0.0),
            arriving.animate(path_arc=-0.5).move_to(slot_pos(replace_idx)),
            run_time=0.72 * s2,
            rate_func=smooth,
        )
        self.remove(arriving, old_txt)
        self.add(new_in)
        slot_texts[replace_idx] = new_in
        slots[replace_idx].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.0)
        finish_step(2, 0.55 * P)

        # Bước 3 (Tua nhanh): n chạy tới 100 rồi 1000, thanh xác suất thu nhỏ dần nhưng > 0
        s3 = step_scale(3, 1.8 * P, 0.45 * P if FAST_FORWARD else 0.85 * P)
        b3 = make_banner({b3_str!r}, STROKE_COMPARE)
        for step_idx_big, (n_big, swap_slot, lbl_big) in enumerate(((100, (replace_idx + 1) % K, stream_labels[min(K + 1, len(stream_labels) - 1)]), (1000, (replace_idx + 2) % K, "T1000"))):
            r_big = K / float(n_big)
            w_big = max(0.14, bar_max_w * r_big)
            new_bar = RoundedRectangle(width=w_big, height=0.36, corner_radius=0.06, fill_color=BG_COMPARE, fill_opacity=1.0, stroke_width=0.0).align_to(bar_bg, LEFT).shift(RIGHT * 0.03)
            new_bar.set_y(bar_y)
            new_pt = Text(f"{prob_keep_str} = {{K}}/{{n_big}}", font_size=21, weight=BOLD, color=STROKE_COMPARE).next_to(bar_bg, RIGHT, buff=0.28)
            new_cnt = Text(f"n = {{n_big}}", font_size=24, weight=BOLD, color=STROKE_COMPARE).move_to(counter_rect.get_center())
            repl_txt = Text(lbl_big[:5], font_size=21, weight=BOLD, color=TEXT_PRIMARY).move_to(slot_pos(swap_slot))
            slots[swap_slot].set_fill(BG_ACTIVE).set_stroke(STROKE_ACTIVE, width=3.2)
            anims_big = [
                FadeOut(bar_fill), FadeIn(new_bar),
                FadeOut(prob_txt), FadeIn(new_pt),
                FadeOut(counter_txt), FadeIn(new_cnt),
                FadeOut(slot_texts[swap_slot]), FadeIn(repl_txt),
            ]
            if step_idx_big == 0:
                anims_big.extend([FadeOut(banner), FadeIn(b3)])
                banner = b3
            play_t(*anims_big, run_time=0.52 * s3)
            bar_fill, prob_txt, counter_txt, slot_texts[swap_slot] = new_bar, new_pt, new_cnt, repl_txt
            slots[swap_slot].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.0)
        finish_step(3, 0.35 * P)

        # Bước 4 (Trọng tâm): Chứng minh công bằng từng thừa số tại chỗ thanh xác suất cũ
        s4 = step_scale(4, 2.8 * P, P)
        b4 = make_banner({b4_str!r}, STROKE_ACTIVE)
        play_t(FadeOut(banner), FadeIn(b4), FadeOut(bar_bg), FadeOut(bar_fill), FadeOut(prob_txt), run_time=0.40 * s4)
        banner = b4
        focus_i = 0
        slots[focus_i].set_fill(BG_ACTIVE).set_stroke(STROKE_ACTIVE, width=4.0)

        f1 = Text({f1_str!r}, font_size=23, weight=BOLD, color=STROKE_COMPARE).move_to(np.array([-3.2, bar_y, 0]))
        f2 = Text({f2_str!r}, font_size=23, weight=BOLD, color=STROKE_ACTIVE).next_to(f1, RIGHT, buff=0.22)
        f3 = Text(f"= {{K}}/(n+1)", font_size=25, weight=BOLD, color=STROKE_SORTED).next_to(f2, RIGHT, buff=0.22)
        fg = VGroup(f1, f2, f3)
        if fg.width > 12.2:
            fg.scale_to_fit_width(12.2)
            fg.move_to(np.array([0.0, bar_y, 0]))
        play_t(Circumscribe(slots[focus_i], color=STROKE_ACTIVE, buff=0.06), FadeIn(f1), run_time=0.50 * s4)
        play_t(FadeIn(f2), FadeIn(f3), run_time=0.70 * s4)
        finish_step(4, 0.55 * P)

        # Bước 5: Chốt kết quả công bằng K/n
        s5 = step_scale(5, 1.5 * P, P)
        slots[focus_i].set_fill(BG_SORTED).set_stroke(STROKE_SORTED, width=3.2)
        b5 = make_banner({b5_str!r}, STROKE_SORTED)
        play_t(FadeOut(banner), FadeIn(b5), *[Indicate(s, color=STROKE_SORTED, scale_factor=1.06) for s in slots], run_time=0.65 * s5)
        finish_step(5, 1.0 * P)
'''


def render_mapreduce_flow_template(params: dict[str, Any] | None = None) -> str:
    """Sinh code Manim cho MapReduce WordCount (INPUT -> MAP -> SHUFFLE -> REDUCE vẽ dần theo lời)."""
    params = params or {}
    is_en = str(params.get("language") or "vi").strip().lower().startswith("en")
    lines = sanitize_mapreduce_lines(params)
    default_title = (
        "MapReduce — Data Flow through Map, Shuffle & Reduce"
        if is_en
        else "MapReduce — Dòng dữ liệu qua Map, Shuffle & Reduce"
    )
    title_text = str(params.get("title") or default_title)[:60]
    pace = _sanitize_pace(params.get("pace"), default=1.0)
    prelude = _template_preamble(
        arr=list(range(len(lines))),
        pace=pace,
        params=params,
        default_focus={2},
    )

    tokens_by_line = [ln.split() for ln in lines]
    flat_tokens: list[tuple[int, str]] = []
    grouped: dict[str, list[int]] = {}
    for li, toks in enumerate(tokens_by_line):
        for w in toks:
            if len(flat_tokens) < 6:
                flat_tokens.append((li, w))
                grouped.setdefault(w, []).append(1)

    groups_list = sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:4]
    hot_word = groups_list[0][0] if groups_list else "spark"

    line_word = "Line" if is_en else "Dòng"
    mr_b0 = "Input data partitioned into splits" if is_en else "Dữ liệu chia thành từng mảnh đầu vào (Splits)"
    mr_leg = "Shuffle / Group" if is_en else "Shuffle / Gom"
    mr_b1 = "MAP step: split each line into (word, 1) pairs" if is_en else "Bước MAP: Tách từng dòng thành các cặp (từ, 1)"
    mr_b2 = (
        f"[Focus] SHUFFLE: group all pairs sharing key '{hot_word}' together"
        if is_en
        else f"[Trọng tâm] SHUFFLE: Gom mọi cặp có cùng khóa '{hot_word}' về 1 chỗ"
    )
    mr_b3 = "REDUCE step: sum the values list for each key" if is_en else "Bước REDUCE: Cộng dồn danh sách giá trị của từng khóa"
    mr_b4 = (
        "Done: Input → Map → Shuffle by key → Reduce sum"
        if is_en
        else "Hoàn tất MapReduce: Input → Map → Shuffle gom khóa → Reduce tổng"
    )

    return prelude + f'''
        input_lines = {lines!r}
        flat_tokens = {flat_tokens!r}
        groups_list = {groups_list!r}
        hot_word = {hot_word!r}

        title = Text({title_text!r}, font_size=33, weight=BOLD, color=TEXT_PRIMARY).to_edge(UP, buff=0.28)
        if title.width > 12.2:
            title.scale_to_fit_width(12.2)

        def make_banner(txt, col=ACCENT_BANNER):
            b = Text(txt, font_size=23, weight=BOLD, color=col).next_to(title, DOWN, buff=0.18)
            if b.width > 12.4:
                b.scale_to_fit_width(12.4)
            return b

        col_x = [-4.8, -1.65, 1.65, 4.8]
        hdr_y = 1.72

        def stage_header(idx, label, fc, sc):
            box = RoundedRectangle(width=2.15, height=0.58, corner_radius=0.12, fill_color=fc, fill_opacity=1.0, stroke_color=sc, stroke_width=2.6).move_to(np.array([col_x[idx], hdr_y, 0]))
            tx = Text(label, font_size=20, weight=BOLD, color=TEXT_PRIMARY).move_to(box.get_center())
            return VGroup(box, tx)

        def make_pill(txt, x, y, w=2.25, h=0.52, fc=BG_DEFAULT, sc=STROKE_DEFAULT):
            r = RoundedRectangle(width=w, height=h, corner_radius=0.10, fill_color=fc, fill_opacity=1.0, stroke_color=sc, stroke_width=2.4)
            t = Text(txt, font_size=18, weight=BOLD, color=TEXT_PRIMARY)
            if t.width > w - 0.22:
                t.scale_to_fit_width(w - 0.22)
            return VGroup(r, t).move_to(np.array([x, y, 0]))

        # Bước 0: INPUT splits
        h_in = stage_header(0, "1. INPUT", BG_DEFAULT, STROKE_DEFAULT)
        in_cards = []
        for idx, ln in enumerate(input_lines):
            card = make_pill(f"{line_word} {{idx + 1}}: {{ln}}", col_x[0], 0.65 - idx * 1.15, w=2.5, h=0.78, fc=PILL_BG, sc=STROKE_DEFAULT)
            in_cards.append(card)
        banner = make_banner({mr_b0!r}, STROKE_COMPARE)
        legend = make_legend({mr_leg!r})

        s0 = step_scale(0, 1.5 * P, P)
        play_t(FadeIn(title), FadeIn(banner), FadeIn(h_in), FadeIn(VGroup(*in_cards)), FadeIn(legend), run_time=0.95 * s0)
        finish_step(0, 0.45 * P)

        # Bước 1: MAP tách từng từ thành cặp (từ, 1)
        s1 = step_scale(1, 2.5 * P, P)
        arr_1 = Arrow(np.array([col_x[0] + 1.18, hdr_y, 0]), np.array([col_x[1] - 1.18, hdr_y, 0]), buff=0.06, color=STROKE_COMPARE, stroke_width=3.5)
        h_map = stage_header(1, "2. MAP", BG_COMPARE, STROKE_COMPARE)
        b1 = make_banner({mr_b1!r}, STROKE_COMPARE)
        play_t(FadeOut(banner), FadeIn(b1), GrowArrow(arr_1), FadeIn(h_map), run_time=0.50 * s1)
        banner = b1

        map_pills = []
        for idx, (li, w) in enumerate(flat_tokens):
            fc = BG_ACTIVE if w == hot_word else BG_COMPARE
            sc = STROKE_ACTIVE if w == hot_word else STROKE_COMPARE
            p = make_pill(f"({{w}}, 1)", col_x[1], 0.95 - idx * 0.62, w=2.05, h=0.48, fc=fc, sc=sc)
            p.save_state()
            p.move_to(in_cards[li].get_center()).scale(0.6)
            map_pills.append(p)
        play_t(*[p.animate.restore() for p in map_pills], run_time=0.95 * s1, rate_func=smooth)
        finish_step(1, 0.45 * P)

        # Bước 2 (Trọng tâm): SHUFFLE gom các cặp cùng khóa về một nhóm
        s2 = step_scale(2, 3.2 * P, 1.05 * P)
        arr_2 = Arrow(np.array([col_x[1] + 1.18, hdr_y, 0]), np.array([col_x[2] - 1.18, hdr_y, 0]), buff=0.06, color=STROKE_ACTIVE, stroke_width=3.5)
        h_shf = stage_header(2, "3. SHUFFLE", BG_ACTIVE, STROKE_ACTIVE)
        b2 = make_banner({mr_b2!r}, STROKE_ACTIVE)
        play_t(FadeOut(banner), FadeIn(b2), GrowArrow(arr_2), FadeIn(h_shf), run_time=0.50 * s2)
        banner = b2

        hot_pills = [map_pills[i] for i, (_, w) in enumerate(flat_tokens) if w == hot_word]
        if hot_pills:
            play_t(*[Circumscribe(p, color=STROKE_ACTIVE, buff=0.04) for p in hot_pills], run_time=0.45 * s2)
        if not step_durs:
            zoom_focus(np.array([col_x[2], 0.2, 0]), factor=0.90, rt=0.28 * s2)

        shf_pills = []
        for idx, (w, ones) in enumerate(groups_list):
            fc = BG_ACTIVE if w == hot_word else BG_DEFAULT
            sc = STROKE_ACTIVE if w == hot_word else STROKE_DEFAULT
            p = make_pill(f"{{w}}: {{ones}}", col_x[2], 0.85 - idx * 0.82, w=2.35, h=0.60, fc=fc, sc=sc)
            shf_pills.append(p)
        play_t(*[FadeIn(p, shift=RIGHT * 0.35) for p in shf_pills], run_time=0.75 * s2, rate_func=smooth)
        if not step_durs:
            zoom_reset(rt=0.25 * s2)
        finish_step(2, 0.55 * P)

        # Bước 3: REDUCE cộng dồn từng nhóm thành kết quả cuối
        s3 = step_scale(3, 2.2 * P, P)
        arr_3 = Arrow(np.array([col_x[2] + 1.18, hdr_y, 0]), np.array([col_x[3] - 1.18, hdr_y, 0]), buff=0.06, color=STROKE_SORTED, stroke_width=3.5)
        h_red = stage_header(3, "4. REDUCE", BG_SORTED, STROKE_SORTED)
        b3 = make_banner({mr_b3!r}, STROKE_SORTED)
        play_t(FadeOut(banner), FadeIn(b3), GrowArrow(arr_3), FadeIn(h_red), run_time=0.48 * s3)
        banner = b3

        red_pills = []
        for idx, (w, ones) in enumerate(groups_list):
            p = make_pill(f"({{w}}, {{len(ones)}})", col_x[3], 0.85 - idx * 0.82, w=2.15, h=0.60, fc=BG_SORTED, sc=STROKE_SORTED)
            red_pills.append(p)
        play_t(*[FadeIn(p, shift=RIGHT * 0.35) for p in red_pills], run_time=0.65 * s3, rate_func=smooth)
        finish_step(3, 0.45 * P)

        # Bước 4: Chốt toàn bộ luồng dữ liệu
        s4 = step_scale(4, 1.5 * P, P)
        b4 = make_banner({mr_b4!r}, STROKE_SORTED)
        play_t(FadeOut(banner), FadeIn(b4), run_time=0.40 * s4)
        play_t(*[Indicate(p, color=STROKE_SORTED, scale_factor=1.06) for p in red_pills], run_time=0.55 * s4)
        finish_step(4, 1.0 * P)
'''


TEMPLATE_CATALOG_INFO: list[dict[str, str]] = [
    {
        "name": "insertion_sort",
        "topic": "Straight Insertion Sort (sắp xếp chèn trực tiếp trên mảng số)",
    },
    {
        "name": "merge_sort",
        "topic": "Merge Sort (chia để trị và trộn 2 con trỏ trên mảng số)",
    },
    {
        "name": "selection_sort",
        "topic": "Selection Sort (chọn phần tử nhỏ nhất từng lượt trên mảng số)",
    },
    {
        "name": "bubble_sort",
        "topic": "Bubble Sort (sắp xếp nổi bọt, dừng sớm khi không đổi chỗ)",
    },
    {
        "name": "quicksort",
        "topic": "QuickSort phân hoạch Lomuto (chọn pivot ở cuối và chia mảng)",
    },
    {
        "name": "reservoir_sampling",
        "topic": "Reservoir Sampling (lấy mẫu ngẫu nhiên kích thước cố định k trên luồng dữ liệu vô hạn)",
    },
    {
        "name": "mapreduce_flow",
        "topic": "MapReduce WordCount (dòng dữ liệu đi qua Input -> Map -> Shuffle gom khóa -> Reduce)",
    },
]


def format_template_catalog_for_prompt() -> str:
    """Định dạng danh sách 7 mẫu Manim chuẩn để prompt sinh kịch bản chọn tự động khi phù hợp."""
    return "\n".join(
        f"   - `{row['name']}`: {row['topic']}" for row in TEMPLATE_CATALOG_INFO
    )


TEMPLATE_REGISTRY: dict[str, Any] = {
    "insertion_sort": render_insertion_sort_template,
    "straight_insertion_sort": render_insertion_sort_template,
    "merge_sort": render_merge_sort_template,
    "selection_sort": render_selection_sort_template,
    "bubble_sort": render_bubble_sort_template,
    "quicksort": render_quicksort_template,
    "quick_sort": render_quicksort_template,
    "reservoir_sampling": render_reservoir_sampling_template,
    "stream_sampling": render_reservoir_sampling_template,
    "mapreduce_flow": render_mapreduce_flow_template,
    "mapreduce": render_mapreduce_flow_template,
}


class ManimGenerator:
    """
    Service sinh hoạt họa Manim 2 tầng:
    - Tầng 1: Parameterized Templates (nếu template_name khớp TEMPLATE_REGISTRY).
    - Tầng 2: MANIM_AUTO Agent (LLM Coder <-> Error Fixer, tối đa max_attempts vòng).
    - Chế độ MANIM_CUSTOM: Render trực tiếp mã nguồn do giảng viên cung cấp (vẫn qua AST Guard).
    """

    def __init__(
        self,
        llm_client: SimpleLLMClient | None = None,
        python_bin: str | None = None,
        *,
        llm_provider: str = "unknown",
        llm_profile: str | None = None,
        metadata_store: Any = None,
    ) -> None:
        self.llm_client = llm_client
        self.python_bin = python_bin or sys.executable
        self._llm_provider = getattr(llm_client, "provider", None) or llm_provider
        self._llm_profile = getattr(llm_client, "profile_name", None) or llm_profile
        self._metadata_store = metadata_store

    async def generate_scene_clip(
        self,
        request: ManimGenerationRequest,
        output_mp4_path: str,
    ) -> ManimGenerationResult:
        mode = (request.visual_mode or "MANIM_AUTO").upper()

        # Nhánh 0: MANIM_CUSTOM (giảng viên tự cung cấp/chỉnh sửa code)
        if mode == "MANIM_CUSTOM" and request.custom_source_code:
            return await self._validate_and_render_single(
                code=request.custom_source_code,
                request=request,
                output_mp4_path=output_mp4_path,
                tier_used="CUSTOM",
            )

        # Tầng 1: Parameterized Template
        template_key = (request.template_name or "").strip().lower()
        if mode == "MANIM_TEMPLATE":
            builder = TEMPLATE_REGISTRY.get(template_key)
            if builder is None:
                return ManimGenerationResult(
                    success=False,
                    tier_used="TEMPLATE",
                    attempts=0,
                    error=f"Không tìm thấy Manim template '{request.template_name}'",
                    error_category="TEMPLATE_NOT_FOUND",
                )
            code = builder(request.template_params or {"title": request.title})
            return await self._validate_and_render_single(
                code=code,
                request=request,
                output_mp4_path=output_mp4_path,
                tier_used="TEMPLATE",
            )

        # Nhánh 1.5: MANIM_AUTO đã khóa mã nguồn từ bản xem trước thành công của giảng viên -> dựng lại đúng mã đó
        if mode == "MANIM_AUTO" and request.custom_source_code and request.custom_source_code.strip():
            return await self._validate_and_render_single(
                code=request.custom_source_code,
                request=request,
                output_mp4_path=output_mp4_path,
                tier_used="AUTO_LOCKED_PREVIEW",
            )

        # Tầng 2: MANIM_AUTO Agent (Coder <-> Error Fixer)
        if self.llm_client is None:
            return ManimGenerationResult(
                success=False,
                tier_used="AUTO_LLM",
                attempts=0,
                error="LLM client chưa được cấu hình cho chế độ MANIM_AUTO",
                error_category="LLM_UNAVAILABLE",
            )

        return await self._run_auto_agent_loop(request=request, output_mp4_path=output_mp4_path)

    async def _validate_and_render_single(
        self,
        *,
        code: str,
        request: ManimGenerationRequest,
        output_mp4_path: str,
        tier_used: str,
    ) -> ManimGenerationResult:
        validation = validate_manim_source_code(code)
        if not validation.valid or not validation.scene_class_name:
            return ManimGenerationResult(
                success=False,
                source_code=code,
                tier_used=tier_used,
                attempts=1,
                error=validation.error,
                error_category=validation.error_category,
            )

        ok, err_msg, err_cat = await self._render_manim_subprocess(
            code=code,
            scene_class_name=validation.scene_class_name,
            request=request,
            output_mp4_path=output_mp4_path,
        )
        if ok:
            return ManimGenerationResult(
                success=True,
                clip_path=output_mp4_path,
                source_code=code,
                tier_used=tier_used,
                attempts=1,
            )
        return ManimGenerationResult(
            success=False,
            source_code=code,
            tier_used=tier_used,
            attempts=1,
            error=err_msg,
            error_category=err_cat,
        )

    async def _run_auto_agent_loop(
        self,
        *,
        request: ManimGenerationRequest,
        output_mp4_path: str,
    ) -> ManimGenerationResult:
        max_attempts = max(1, min(request.max_attempts, 5))
        last_code: str | None = None
        last_error: str | None = None
        last_category: str | None = None
        total_usage = LLMUsage()
        trace_id = str(uuid.uuid4())
        loop_started = time.monotonic()

        for attempt in range(1, max_attempts + 1):
            if attempt == 1:
                prompt = self._build_initial_prompt(request)
            else:
                prompt = self._build_repair_prompt(
                    request=request,
                    broken_code=last_code or "",
                    error_feedback=last_error or "Unknown render error",
                    attempt=attempt,
                )

            assert self.llm_client is not None
            if isinstance(self.llm_client, ILLMClient):
                llm_res = await asyncio.to_thread(
                    self.llm_client.generate_with_usage,
                    prompt,
                    MANIM_SYSTEM_PROMPT,
                )
            else:
                llm_res = await asyncio.to_thread(
                    self.llm_client.generate,
                    prompt,
                    MANIM_SYSTEM_PROMPT,
                )

            if llm_res.is_err():
                last_error = f"Lỗi gọi LLM ở lần thử {attempt}: {llm_res.error}"
                last_category = "LLM_ERROR"
                logger.warning(
                    "manim_generator.llm_failed",
                    attempt=attempt,
                    error=str(llm_res.error),
                )
                continue

            raw_val = llm_res.unwrap()
            if isinstance(raw_val, tuple) and len(raw_val) == 2:
                raw_response, call_usage = raw_val
                if isinstance(call_usage, LLMUsage):
                    total_usage = total_usage + call_usage
            else:
                raw_response = raw_val

            code = extract_python_code(str(raw_response))
            last_code = code

            validation = validate_manim_source_code(code)
            if not validation.valid or not validation.scene_class_name:
                last_error = validation.error
                last_category = validation.error_category
                logger.warning(
                    "manim_generator.validation_failed",
                    attempt=attempt,
                    category=last_category,
                    error=last_error,
                )
                continue

            ok, err_msg, err_cat = await self._render_manim_subprocess(
                code=code,
                scene_class_name=validation.scene_class_name,
                request=request,
                output_mp4_path=output_mp4_path,
            )
            if ok:
                self._log_usage(
                    status="OK",
                    latency_ms=int((time.monotonic() - loop_started) * 1000),
                    trace_id=trace_id,
                    course_id=request.course_id,
                    usage=total_usage,
                )
                logger.info(
                    "manim_generator.succeeded",
                    tier="AUTO_LLM",
                    attempt=attempt,
                    title=request.title,
                    output=output_mp4_path,
                )
                return ManimGenerationResult(
                    success=True,
                    clip_path=output_mp4_path,
                    source_code=code,
                    tier_used="AUTO_LLM",
                    attempts=attempt,
                )

            last_error = err_msg
            last_category = err_cat
            logger.warning(
                "manim_generator.render_attempt_failed",
                attempt=attempt,
                category=last_category,
                error=(err_msg or "")[:300],
            )
            # Nếu môi trường thiếu gói Manim thì dừng sớm, thử lại cũng vô ích
            if err_cat == "MANIM_UNAVAILABLE":
                break

        self._log_usage(
            status="ERROR",
            latency_ms=int((time.monotonic() - loop_started) * 1000),
            trace_id=trace_id,
            course_id=request.course_id,
            usage=total_usage,
        )
        return ManimGenerationResult(
            success=False,
            source_code=last_code,
            tier_used="AUTO_LLM",
            attempts=max_attempts,
            error=last_error or "Không thể sinh clip Manim sau số lần thử tối đa",
            error_category=last_category or "UNKNOWN_ERROR",
        )

    def _log_usage(
        self,
        *,
        status: str,
        latency_ms: int,
        trace_id: str,
        course_id: str | None,
        usage: LLMUsage,
    ) -> None:
        if self._metadata_store is None or self.llm_client is None:
            return
        model_id = (
            getattr(self.llm_client, "model_id", None)
            or getattr(self.llm_client, "_model", None)
            or self._llm_profile
            or "unknown"
        )
        try:
            res = self._metadata_store.record_llm_usage(
                provider=self._llm_provider,
                model=str(model_id),
                use_case="manim_codegen",
                status=status,
                course_id=course_id,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cost_usd=usage.cost_usd,
                latency_ms=latency_ms,
                trace_id=trace_id,
            )
            if hasattr(res, "is_err") and res.is_err():
                logger.warning("manim_generator.usage_log_failed", error=str(res.error))
        except Exception as exc:
            logger.warning("manim_generator.usage_log_exception", error=str(exc))

    def _build_initial_prompt(self, request: ManimGenerationRequest) -> str:
        is_en = str(request.language or "vi").strip().lower().startswith("en")
        lesson_topic = (request.lesson_topic or "").strip()
        if is_en:
            bullets_str = "\n".join(f"- {b}" for b in request.bullets) if request.bullets else "(None)"
            topic_line = f"- Lesson topic: {lesson_topic}\n" if lesson_topic else ""
            return (
                f"Write a standalone Manim scene script visualizing the following lecture scene:\n"
                f"{topic_line}"
                f"- Scene title: {request.title}\n"
                f"- Target audio duration: {request.target_duration_seconds:.1f} seconds\n"
                f"- Key bullets:\n{bullets_str}\n"
                f"- Narration:\n{request.narration}\n\n"
                f"STRICT GROUNDING & LANGUAGE REQUIREMENTS:\n"
                f"- Visualize strictly the exact concepts, data structures, variables, and operations described in the lesson topic and narration above.\n"
                f"- **Write 100% of ALL on-screen `Text(...)` labels, title, status banners, annotations, and bottom color legend in clear, natural English** "
                f"(using neutral semantic labels matching this scene, e.g. 'Active', 'Highlight', 'Confirmed', 'Dimmed' — ZERO Vietnamese text on screen).\n"
                f"- Ensure every `Text(...)` fits strictly inside its box/banner with padding (size banners dynamically via `SurroundingRectangle` or scale text to `box.width - 0.28`); never let text overflow a box or frame edge.\n"
                f"- Animate step-by-step state transitions matching the narration, "
                f"total duration approximately {request.target_duration_seconds:.1f} seconds, class name `GeneratedScene`."
            )
        bullets_str = "\n".join(f"- {b}" for b in request.bullets) if request.bullets else "(Không có)"
        topic_line = f"- Chủ đề bài học (lesson_topic): {lesson_topic}\n" if lesson_topic else ""
        return (
            f"Hãy viết script Manim minh họa trực quan cho cảnh bài giảng sau:\n"
            f"{topic_line}"
            f"- Tiêu đề cảnh: {request.title}\n"
            f"- Thời lượng audio mục tiêu: {request.target_duration_seconds:.1f} giây\n"
            f"- Các ý chính (bullets):\n{bullets_str}\n"
            f"- Lời giảng (narration):\n{request.narration}\n\n"
            f"YÊU CẦU BÁM SÁT NỘI DUNG & NGÔN NGỮ (BẮT BUỘC):\n"
            f"- Chỉ trực quan hóa đúng khái niệm, cấu trúc dữ liệu, biến số và thao tác xuất hiện trong chủ đề bài học và nội dung cảnh ở trên.\n"
            f"- Toàn bộ tiêu đề, nhãn trạng thái, chú thích màu và chữ `Text(...)` trên màn hình viết bằng **tiếng Việt có dấu đầy đủ (chuẩn UTF-8)** (ví dụ vai trò màu trung lập khớp cảnh: 'Đang xét', 'Điểm nhấn', 'Kết quả', 'Đã loại'; giữ nguyên thuật ngữ chuyên ngành gốc trong bài học).\n"
            f"- Đảm bảo MỌI chữ `Text(...)` nằm gọn trong hộp/banner có khoảng đệm (co chữ theo `box.width - 0.28` hoặc dựng khung động bằng `SurroundingRectangle`); tuyệt đối không để chữ tràn khỏi viền hộp hoặc khung hình.\n"
            f"- Trực quan hóa từng bước biến đổi khớp với lời giảng, "
            f"tổng thời lượng animation khoảng {request.target_duration_seconds:.1f} giây, "
            f"đặt tên lớp là `GeneratedScene`."
        )

    def _build_repair_prompt(
        self,
        *,
        request: ManimGenerationRequest,
        broken_code: str,
        error_feedback: str,
        attempt: int,
    ) -> str:
        is_en = str(request.language or "vi").strip().lower().startswith("en")
        lesson_topic = (request.lesson_topic or "").strip()
        empty_play = "Called Scene.play with no animations" in (error_feedback or "")
        if is_en:
            topic_ctx = f" (lesson topic: '{lesson_topic}')" if lesson_topic else ""
            hint = (
                "\nHINT: Every `self.play(...)` must receive at least 1 animation. "
                "Guard every unpacked call (`if anims: self.play(*anims, ...)`) and replace empty `self.play(...)` with `self.wait(...)`.\n"
                if empty_play
                else ""
            )
            return (
                f"Attempt {attempt - 1} generating Manim code for scene '{request.title}'{topic_ctx} failed.\n"
                f"ERROR DETAILS:\n```\n{error_feedback[:1800]}\n```\n{hint}\n"
                f"BROKEN SOURCE CODE:\n```python\n{broken_code}\n```\n\n"
                f"Fix the error completely and return the full Python file "
                f"(class `GeneratedScene`, no LaTeX/MathTex, follow VGroup rules, stay faithful to the lesson topic, keep ALL on-screen `Text(...)` labels in English)."
            )
        topic_ctx = f" (chủ đề bài học: '{lesson_topic}')" if lesson_topic else ""
        hint = (
            "\nGỢI Ý SỬA LỖI: Mọi lệnh `self.play(...)` phải có ít nhất 1 animation. "
            "Hãy kiểm tra `if anims:` trước mỗi lệnh `self.play(*anims, ...)` và thay mọi lệnh `self.play()` rỗng bằng `self.wait(...)`.\n"
            if empty_play
            else ""
        )
        return (
            f"Lần thử {attempt - 1} sinh code Manim cho cảnh '{request.title}'{topic_ctx} đã bị lỗi.\n"
            f"THÔNG BÁO LỖI:\n```\n{error_feedback[:1800]}\n```\n{hint}\n"
            f"MÃ NGUỒN BỊ LỖI:\n```python\n{broken_code}\n```\n\n"
            f"Hãy sửa triệt để lỗi trên và trả về toàn bộ file Python hoàn chỉnh "
            f"(lớp `GeneratedScene`, không dùng LaTeX/MathTex, không vi phạm quy tắc VGroup, bám sát chủ đề bài học, giữ chữ `Text(...)` tiếng Việt có dấu UTF-8)."
        )

    async def _render_manim_subprocess(
        self,
        *,
        code: str,
        scene_class_name: str,
        request: ManimGenerationRequest,
        output_mp4_path: str,
    ) -> tuple[bool, str | None, str | None]:
        """Chạy `python -m manim` trong thư mục tạm cô lập có timeout cứng."""
        width, height = request.resolution
        with tempfile.TemporaryDirectory(prefix="manim_gen_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            script_path = tmp_path / "generated_scene.py"
            media_dir = tmp_path / "media"
            script_path.write_text(code, encoding="utf-8")

            cmd = [
                self.python_bin,
                "-m",
                "manim",
                "-r",
                f"{width},{height}",
                "--fps",
                str(request.fps),
                "--media_dir",
                str(media_dir),
                "-v",
                "WARNING",
                str(script_path),
                scene_class_name,
            ]

            sandbox_env = _build_sandbox_env(tmp_dir)

            def _run_sync() -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=tmp_dir,
                    env=sandbox_env,
                    timeout=float(request.timeout_seconds),
                )

            try:
                completed = await asyncio.to_thread(_run_sync)
            except FileNotFoundError as exc:
                return False, f"Không tìm thấy trình thông dịch Python: {exc}", "MANIM_UNAVAILABLE"
            except subprocess.TimeoutExpired:
                return (
                    False,
                    f"Render Manim vượt quá giới hạn thời gian ({request.timeout_seconds}s)",
                    "TIMEOUT",
                )

            stderr_text = (completed.stderr or "").strip()
            stdout_text = (completed.stdout or "").strip()

            if completed.returncode != 0:
                combined = stderr_text or stdout_text or f"Manim exit code {completed.returncode}"
                concise = _extract_concise_manim_error(stderr_text, stdout_text) or combined[-1800:]
                return False, concise, classify_runtime_error(combined)

            # Tìm file MP4 đầu ra (bỏ qua thư mục partial_movie_files)
            candidates = [
                p
                for p in media_dir.rglob("*.mp4")
                if "partial_movie_files" not in p.parts and p.stat().st_size > 0
            ]
            if not candidates:
                return (
                    False,
                    "Manim kết thúc với exit code 0 nhưng không tạo ra file MP4 hợp lệ.",
                    "EMPTY_OUTPUT",
                )

            best_mp4 = max(candidates, key=lambda p: p.stat().st_mtime)
            os.makedirs(os.path.dirname(os.path.abspath(output_mp4_path)), exist_ok=True)
            shutil.copyfile(best_mp4, output_mp4_path)
            return True, None, None
