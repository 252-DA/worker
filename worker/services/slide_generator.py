from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from document_chunk.shared.logger import get_logger
from worker.services.visual_style import get_visual_palette, hex_to_rgb

logger = get_logger(__name__)

# Common font candidates across Linux / Windows
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "DejaVuSans.ttf",
    "arial.ttf",
]


def _get_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    if bold:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
        ] + FONT_CANDIDATES
    else:
        candidates = FONT_CANDIDATES

    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue

    try:
        return ImageFont.load_default()
    except Exception:
        return None  # type: ignore


def _wrap_text(text: str, font: ImageFont.ImageFont, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    lines: list[str] = []
    words = text.split()
    if not words:
        return [""]

    current_line = words[0]
    for word in words[1:]:
        test_line = f"{current_line} {word}"
        bbox = draw.textbbox((0, 0), test_line, font=font)
        line_width = bbox[2] - bbox[0]
        if line_width <= max_width:
            current_line = test_line
        else:
            lines.append(current_line)
            current_line = word
    lines.append(current_line)
    return lines


class SlideGenerator:
    """Tạo slide ảnh 1280x720 cho các cảnh trong Micro Content bằng Pillow."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height

    def generate_slide(
        self,
        title: str,
        bullets: Sequence[str],
        output_path: str,
        scene_index: int = 1,
        total_scenes: int = 1,
        theme: str = "warm",
    ) -> str:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        palette = get_visual_palette(theme)
        canvas_rgb = hex_to_rgb(palette.bg_canvas)
        card_rgb = hex_to_rgb(palette.bg_card)
        border_rgb = hex_to_rgb(palette.border_card)
        accent_rgb = hex_to_rgb(palette.accent_banner)
        badge_rgb = hex_to_rgb(palette.stroke_active)
        text_rgb = hex_to_rgb(palette.text_primary)
        bullet_rgb = hex_to_rgb(palette.text_primary if palette.name == "warm" else "#E2E8F0")

        img = Image.new("RGB", (self.width, self.height), color=canvas_rgb)
        draw = ImageDraw.Draw(img)

        # Cỡ chữ lớn hơn để đọc rõ trên màn hình điện thoại (Plass 2014 / Brom 2018)
        badge_font = _get_font(20, bold=True)
        title_font = _get_font(44, bold=True)
        bullet_font = _get_font(28, bold=False)

        card_x0, card_y0 = 70, 52
        card_x1, card_y1 = self.width - 70, self.height - 52
        card_radius = 24

        draw.rounded_rectangle(
            [card_x0, card_y0, card_x1, card_y1],
            radius=card_radius,
            fill=card_rgb,
            outline=border_rgb,
            width=3,
        )

        # Thanh nhấn màu ấm trên đầu thẻ
        draw.rounded_rectangle(
            [card_x0 + 24, card_y0 + 3, card_x1 - 24, card_y0 + 10],
            radius=4,
            fill=accent_rgb,
        )

        badge_text = f"CẢNH {scene_index} / {total_scenes}"
        draw.text(
            (card_x0 + 52, card_y0 + 34),
            badge_text,
            fill=badge_rgb,
            font=badge_font,
        )

        max_title_w = (card_x1 - card_x0) - 104
        title_lines = _wrap_text(title, title_font, max_title_w, draw)
        curr_y = card_y0 + 74
        for line in title_lines[:2]:
            draw.text((card_x0 + 52, curr_y), line, fill=text_rgb, font=title_font)
            curr_y += 56

        curr_y += 14
        draw.line(
            [(card_x0 + 52, curr_y), (card_x1 - 52, curr_y)],
            fill=border_rgb,
            width=2,
        )
        curr_y += 30

        max_bullet_w = (card_x1 - card_x0) - 144
        for bullet in bullets[:4]:
            lines = _wrap_text(bullet, bullet_font, max_bullet_w, draw)
            draw.ellipse(
                [card_x0 + 52, curr_y + 11, card_x0 + 64, curr_y + 23],
                fill=accent_rgb,
            )
            for line in lines[:2]:
                draw.text(
                    (card_x0 + 82, curr_y),
                    line,
                    fill=bullet_rgb,
                    font=bullet_font,
                )
                curr_y += 42
            curr_y += 14

        # Save image
        img.save(output_path, "PNG")
        logger.info("slide_generator.saved", path=output_path, scene=scene_index)
        return output_path


def render_pdf_slide_page(
    pdf_path: str,
    page_number: int,
    output_path: str,
    *,
    width: int = 1280,
    height: int = 720,
) -> str:
    """
    Kết xuất trang slide gốc từ file PDF thành ảnh PNG kích thước chuẩn (mặc định 1280x720)
    để video hiển thị đúng hình ảnh/biểu đồ của bài giảng thay vì thẻ chữ thuần.
    """
    import pymupdf as fitz

    with fitz.open(pdf_path) as doc:
        if page_number < 1 or page_number > len(doc):
            raise ValueError(
                f"Slide page {page_number} out of bounds (total={len(doc)})"
            )
        page = doc[page_number - 1]
        rect = page.rect
        zoom = min(width / max(1.0, rect.width), height / max(1.0, rect.height))
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        rendered = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    canvas = Image.new("RGB", (width, height), (248, 250, 252))
    offset_x = max(0, (width - rendered.width) // 2)
    offset_y = max(0, (height - rendered.height) // 2)
    canvas.paste(rendered, (offset_x, offset_y))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, "PNG")
    logger.info("slide_generator.pdf_page_saved", path=output_path, page_number=page_number)
    return output_path
