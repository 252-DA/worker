"""Bảng màu và kiểu chữ dùng chung cho Slide tĩnh, Sơ đồ và 5 mẫu Manim."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VisualPalette:
    name: str
    bg_canvas: str
    bg_card: str
    border_card: str
    text_primary: str
    text_muted: str
    bg_default: str
    stroke_default: str
    bg_active: str
    stroke_active: str
    bg_compare: str
    stroke_compare: str
    bg_right: str
    stroke_right: str
    bg_sorted: str
    stroke_sorted: str
    accent_banner: str
    pill_bg: str
    corner_radius: float = 0.18


WARM_PALETTE = VisualPalette(
    name="warm",
    bg_canvas="#FAF6EE",
    bg_card="#FFFDF9",
    border_card="#E7DAC6",
    text_primary="#1C1917",
    text_muted="#57534E",
    bg_default="#FFF7ED",
    stroke_default="#C9B49A",
    bg_active="#FEF3C7",
    stroke_active="#D97706",
    bg_compare="#E0F2FE",
    stroke_compare="#0284C7",
    bg_right="#F3E8FF",
    stroke_right="#7C3AED",
    bg_sorted="#DCFCE7",
    stroke_sorted="#15803D",
    accent_banner="#C2410C",
    pill_bg="#FFF7ED",
    corner_radius=0.18,
)

DARK_PALETTE = VisualPalette(
    name="dark",
    bg_canvas="#0F172A",
    bg_card="#1E293B",
    border_card="#334155",
    text_primary="#F8FAFC",
    text_muted="#94A3B8",
    bg_default="#1E293B",
    stroke_default="#64748B",
    bg_active="#78350F",
    stroke_active="#F59E0B",
    bg_compare="#1E3A5F",
    stroke_compare="#38BDF8",
    bg_right="#4C1D95",
    stroke_right="#A78BFA",
    bg_sorted="#064E3B",
    stroke_sorted="#10B981",
    accent_banner="#38BDF8",
    pill_bg="#1E293B",
    corner_radius=0.16,
)


def normalize_theme(theme: str | None) -> str:
    val = str(theme or "warm").strip().lower()
    return "dark" if val == "dark" else "warm"


def get_visual_palette(theme: str | None = "warm") -> VisualPalette:
    return DARK_PALETTE if normalize_theme(theme) == "dark" else WARM_PALETTE


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return (250, 246, 238)
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
