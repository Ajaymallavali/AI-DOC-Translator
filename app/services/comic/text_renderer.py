"""Unicode Bubble Text Fitting, Multiline Wrapping & Fallback Annotation Rendering."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from app.models.comic_schemas import ComicRegion
from app.services.layout_output import _find_unicode_font

logger = logging.getLogger(__name__)


def _load_pil_font(target_lang: str | None, size_px: int) -> tuple[Any, bool]:
    """Load Unicode TrueType font for Pillow; return (font, is_default_bitmap)."""
    font_path = _find_unicode_font(target_lang)
    if font_path and Path(font_path).exists():
        try:
            return ImageFont.truetype(font_path, max(8, int(size_px))), False
        except Exception:
            pass
    for fallback_win in (
        r"C:\Windows\Fonts\Nirmala.ttc",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(fallback_win).exists():
            try:
                return ImageFont.truetype(fallback_win, max(8, int(size_px))), False
            except Exception:
                continue
    return ImageFont.load_default(), True


def _wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_width: float,
) -> list[str]:
    """Wrap words (and long unspaced CJK/Indic runs) cleanly within max_width pixels."""
    lines: list[str] = []
    for raw_para in (text or "").splitlines() or [""]:
        words = raw_para.split(" ") if " " in raw_para else list(raw_para)
        joiner = " " if " " in raw_para else ""
        cur = ""
        for tok in words:
            cand = f"{cur}{joiner}{tok}".strip() if joiner == " " else f"{cur}{tok}"
            bbox = draw.textbbox((0, 0), cand, font=font)
            tw = bbox[2] - bbox[0]
            if tw <= max_width or not cur:
                # If a single word still exceeds max_width, break by character cleanly
                if not cur and tw > max_width and len(tok) > 2:
                    sub = ""
                    for ch in tok:
                        cb = draw.textbbox((0, 0), sub + ch, font=font)
                        if cb[2] - cb[0] > max_width and sub:
                            lines.append(sub)
                            sub = ch
                        else:
                            sub += ch
                    cur = sub
                else:
                    cur = cand
            else:
                lines.append(cur)
                cur = tok
        if cur:
            lines.append(cur)
    return lines or [""]


def render_region_text_on_image(
    draw: ImageDraw.ImageDraw,
    region: ComicRegion,
    px_box: list[int],
    target_lang: str | None,
    safe_to_replace: bool,
    fill_rgb: tuple[int, int, int] = (255, 255, 255),
    sfx_mode: str = "replace",
) -> dict[str, Any]:
    """
    Fit and draw translated Unicode text inside `px_box` of a PIL ImageDraw surface.
    Automatically switches to a clean non-destructive callout badge when `safe_to_replace=False`.
    Returns render metadata including `bbox_overflow` and `font_render_error`.
    """
    text = (region.translated_text or region.original_text or "").strip()
    if not text:
        return {"bbox_overflow": False, "font_render_error": False, "fallback_mode": None}

    x0, y0, x1, y1 = px_box
    bw = max(12, x1 - x0)
    bh = max(12, y1 - y0)

    # Preserve-original SFX meaning mode: avoid erasing artwork, render compact callout pill at bottom edge
    if region.region_type == "sfx" and sfx_mode in {"preserve_annotate", "meaning_only"} and not safe_to_replace:
        safe_to_replace = False

    # Artistic SFX styling: draw bold outlined text cleanly so SFX pops over artwork
    is_sfx_art = region.region_type == "sfx"
    lum = (fill_rgb[0] * 0.299 + fill_rgb[1] * 0.587 + fill_rgb[2] * 0.114) if safe_to_replace else 255.0
    fg = (255, 255, 255) if is_sfx_art else ((17, 24, 39) if lum > 135 else (248, 250, 252))
    stroke_col = (18, 18, 22) if is_sfx_art else None

    if not safe_to_replace:
        # Artwork-safe overlay badge: semi-clean compact label along bottom edge so art isn't scarred
        font, is_bmp = _load_pil_font(target_lang, max(11, min(18, int(bh * 0.22))))
        wrapped = _wrap_text_to_width(draw, text, font, max(60, bw + 36))[:3]
        line_h = int((draw.textbbox((0, 0), "Ag", font=font)[3] - draw.textbbox((0, 0), "Ag", font=font)[1]) * 1.28)
        badge_w = min(bw + 44, max((draw.textbbox((0, 0), ln, font=font)[2] for ln in wrapped), default=40) + 14)
        badge_h = max(18, len(wrapped) * line_h + 8)
        bx0 = x0
        by0 = max(2, y1 - badge_h)
        draw.rounded_rectangle([bx0, by0, bx0 + badge_w, by0 + badge_h], radius=5, fill=(18, 18, 22), outline=(113, 113, 122), width=1)
        cy = by0 + 4
        for ln in wrapped:
            draw.text((bx0 + 7, cy), ln, fill=(244, 244, 245), font=font)
            cy += line_h
        return {
            "bbox_overflow": False,
            "font_render_error": is_bmp and not text.isascii(),
            "fallback_mode": "non_destructive_overlay",
        }

    # Padding inside speech bubble box
    pad_x = max(3, int(bw * 0.08))
    pad_y = max(3, int(bh * 0.07))
    avail_w = max(8, bw - pad_x * 2)
    avail_h = max(8, bh - pad_y * 2)

    max_fs = max(10, min(34, int(min(avail_h * 0.42, avail_w * 0.34))))
    min_fs = 8

    chosen_font = None
    chosen_lines: list[str] = [text]
    chosen_line_h = 12
    fits = False
    used_bmp = False

    for fs in range(max_fs, min_fs - 1, -1):
        font, is_bmp = _load_pil_font(target_lang, fs)
        lines = _wrap_text_to_width(draw, text, font, avail_w)
        sample_bb = draw.textbbox((0, 0), "Ag", font=font)
        line_h = max(int(fs * 1.22), (sample_bb[3] - sample_bb[1]) + 3)
        total_h = len(lines) * line_h
        max_lw = max((draw.textbbox((0, 0), ln, font=font)[2] - draw.textbbox((0, 0), ln, font=font)[0]) for ln in lines)
        if total_h <= avail_h and max_lw <= avail_w + 2:
            chosen_font = font
            chosen_lines = lines
            chosen_line_h = line_h
            fits = True
            used_bmp = is_bmp
            break
        chosen_font = font
        chosen_lines = lines
        chosen_line_h = line_h
        used_bmp = is_bmp

    assert chosen_font is not None
    # Center text block neatly inside speech bubble
    total_draw_h = min(avail_h, len(chosen_lines) * chosen_line_h)
    start_y = y0 + pad_y + max(0, (avail_h - total_draw_h) // 2)
    max_lines_fit = max(1, avail_h // max(1, chosen_line_h))

    cy = start_y
    for idx, ln in enumerate(chosen_lines[:max_lines_fit]):
        if idx == max_lines_fit - 1 and len(chosen_lines) > max_lines_fit and len(ln) > 3:
            ln = ln[:-2] + "…"
        lbb = draw.textbbox((0, 0), ln, font=chosen_font)
        lw = lbb[2] - lbb[0]
        cx = x0 + pad_x + max(0, (avail_w - lw) // 2)
        if stroke_col is not None:
            draw.text((cx, cy), ln, fill=fg, font=chosen_font, stroke_width=2, stroke_fill=stroke_col)
        else:
            draw.text((cx, cy), ln, fill=fg, font=chosen_font)
        cy += chosen_line_h

    return {
        "bbox_overflow": not fits,
        "font_render_error": used_bmp and not text.isascii(),
        "fallback_mode": None,
    }
