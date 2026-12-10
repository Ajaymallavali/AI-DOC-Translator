"""Visual Layer Reconstructor: Generates Original, OCR Detection Overlay & Translated Page PNGs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.models.comic_schemas import ComicPanel, ComicRegion
from app.services.comic.image_inpainting import inpaint_masked_region
from app.services.comic.text_masking import build_region_text_mask
from app.services.comic.text_renderer import render_region_text_on_image

_REGION_COLORS = {
    "speech_bubble": (34, 197, 94),    # emerald
    "dialogue_box": (59, 130, 246),    # blue
    "narration_box": (168, 85, 247),   # purple
    "sfx": (249, 115, 22),             # orange
    "background_text": (234, 179, 8),  # amber
    "caption": (20, 184, 166),         # teal
    "annotation": (148, 163, 184),     # slate
}


def reconstruct_comic_page(
    orig_image_path: str | Path,
    cache_dir: Path,
    page_number: int,
    pdf_width: float,
    pdf_height: float,
    panels: list[ComicPanel],
    regions: list[ComicRegion],
    target_lang: str | None = None,
    inpaint_method: str = "auto",
    sfx_mode: str = "replace",
) -> tuple[Path, Path, list[ComicRegion]]:
    """
    Build both `ocr_overlay_p{n}.png` (panels, polygons, boxes, reading order badges)
    and `translated_p{n}.png` (artwork-safe masking, inpainting, fitted Unicode text).
    Returns (overlay_path, translated_path, updated_regions).
    """
    overlay_path = cache_dir / f"ocr_overlay_p{page_number}.png"
    translated_path = cache_dir / f"translated_p{page_number}.png"

    with Image.open(orig_image_path) as im:
        base_rgb = im.convert("RGB")

    iw, ih = base_rgb.size
    sx = iw / max(1.0, pdf_width)
    sy = ih / max(1.0, pdf_height)

    # 1. Build OCR Detection Overlay PNG cleanly
    overlay_im = base_rgb.copy()
    o_draw = ImageDraw.Draw(overlay_im)
    badge_font = ImageFont.load_default()

    for p in panels:
        px1, py1, px2, py2 = [
            int(p.bounding_box[0] * sx),
            int(p.bounding_box[1] * sy),
            int(p.bounding_box[2] * sx),
            int(p.bounding_box[3] * sy),
        ]
        o_draw.rectangle([px1, py1, px2, py2], outline=(96, 165, 250), width=2)
        o_draw.rectangle([px1, py1, min(px2, px1 + 78), min(py2, py1 + 18)], fill=(30, 58, 138))
        o_draw.text((px1 + 4, py1 + 3), f"#{p.reading_order} {p.panel_id.split('_')[-1]}", fill=(255, 255, 255), font=badge_font)

    for reg in regions:
        col = _REGION_COLORS.get(reg.region_type, (34, 197, 94))
        rx1, ry1, rx2, ry2 = [
            int(reg.bounding_box[0] * sx),
            int(reg.bounding_box[1] * sy),
            int(reg.bounding_box[2] * sx),
            int(reg.bounding_box[3] * sy),
        ]
        if reg.polygon and len(reg.polygon) >= 3:
            pts = [(int(p[0] * sx), int(p[1] * sy)) for p in reg.polygon]
            o_draw.polygon(pts, outline=col, width=2)
        else:
            o_draw.rectangle([rx1, ry1, rx2, ry2], outline=col, width=2)
        label = f"{reg.reading_order}" + ("!" if reg.needs_review else "")
        o_draw.rectangle([rx1, max(0, ry1 - 15), rx1 + max(20, len(label) * 7 + 8), ry1], fill=col)
        o_draw.text((rx1 + 3, max(0, ry1 - 13)), label, fill=(9, 9, 11), font=badge_font)

    overlay_im.save(str(overlay_path), format="PNG")

    # 2. Build Reconstructed Translated Page PNG (Mask -> Inpaint -> Fit Unicode Text)
    arr_rgb = np.asarray(base_rgb, dtype=np.uint8).copy()
    region_render_plans: list[tuple[ComicRegion, list[int], bool, tuple[int, int, int]]] = []

    for reg in regions:
        if reg.region_type == "sfx" and sfx_mode == "preserve_annotate":
            px_box = [
                max(0, int(reg.bounding_box[0] * sx)),
                max(0, int(reg.bounding_box[1] * sy)),
                min(iw, int(reg.bounding_box[2] * sx)),
                min(ih, int(reg.bounding_box[3] * sy)),
            ]
            region_render_plans.append((reg, px_box, False, (18, 18, 22)))
            continue

        mask_patch, mask_meta = build_region_text_mask(arr_rgb, reg, pdf_width, pdf_height)
        safe = bool(mask_meta.get("safe_to_replace"))
        fill_rgb = (255, 255, 255)
        if safe:
            arr_rgb, inp_info = inpaint_masked_region(arr_rgb, mask_patch, mask_meta, method=inpaint_method)
            if "fill_rgb" in inp_info:
                fill_rgb = tuple(inp_info["fill_rgb"])  # type: ignore[assignment]
            elif mask_meta.get("median_bg", 255.0) < 120.0:
                fill_rgb = (24, 24, 28)
        region_render_plans.append((reg, mask_meta.get("render_px_box") or mask_meta["px_box"], safe, fill_rgb))

    trans_im = Image.fromarray(arr_rgb, mode="RGB")
    t_draw = ImageDraw.Draw(trans_im)
    updated_regions: list[ComicRegion] = []

    for reg, px_box, safe, fill_rgb in region_render_plans:
        render_info = render_region_text_on_image(
            draw=t_draw,
            region=reg,
            px_box=px_box,
            target_lang=target_lang,
            safe_to_replace=safe,
            fill_rgb=fill_rgb,
            sfx_mode=sfx_mode,
        )
        reasons = list(reg.review_reasons)
        if render_info.get("bbox_overflow") and "Translated text tight/overflowed bubble box" not in reasons:
            reasons.append("Translated text tight/overflowed bubble box")
        if render_info.get("font_render_error") and "Unicode font missing glyph fallback" not in reasons:
            reasons.append("Unicode font missing glyph fallback")
        if not safe and "Artwork preserved via non-destructive overlay" not in reasons:
            reasons.append("Artwork preserved via non-destructive overlay")

        updated_regions.append(
            reg.model_copy(
                update={
                    "mask_applied": safe,
                    "bbox_overflow": bool(render_info.get("bbox_overflow")),
                    "fallback_mode": render_info.get("fallback_mode"),
                    "needs_review": bool(reasons) and not reg.manual_override,
                    "review_reasons": reasons,
                }
            )
        )

    trans_im.save(str(translated_path), format="PNG")
    return overlay_path, translated_path, updated_regions
