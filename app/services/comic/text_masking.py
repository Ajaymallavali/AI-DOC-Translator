"""Artwork-Safe Polygon & Stroke Text Masking for Comic Page Reconstruction."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from app.models.comic_schemas import ComicRegion


def build_region_text_mask(
    page_rgb: np.ndarray,
    region: ComicRegion,
    pdf_width: float,
    pdf_height: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build a tight boolean glyph/interior mask for `region` inside `page_rgb` while protecting
    surrounding characters, faces, ink borders, and complex background illustrations.
    Returns (mask_patch, meta) scoped to padded box `[x0, y0, x1, y1]` in pixel coords.
    """
    ih, iw = page_rgb.shape[:2]
    sx = iw / max(1.0, pdf_width)
    sy = ih / max(1.0, pdf_height)

    # Sample padded region (+16px margin for speech bubbles so clipped furigana/right-columns inside same bubble are caught)
    bx1, by1, bx2, by2 = region.bounding_box
    is_dialogue_container = region.region_type in {"speech_bubble", "dialogue_box", "narration_box"}
    margin_x = max(10, int((bx2 - bx1) * sx * 0.18)) if is_dialogue_container else 2
    margin_y = max(6, int((by2 - by1) * sy * 0.10)) if is_dialogue_container else 2

    x0 = max(0, min(iw - 1, int(bx1 * sx) - margin_x))
    y0 = max(0, min(ih - 1, int(by1 * sy) - margin_y))
    x1 = max(x0 + 2, min(iw, int(bx2 * sx) + margin_x))
    y1 = max(y0 + 2, min(ih, int(by2 * sy) + margin_y))

    # Core OCR box in patch coordinates
    cx0 = max(0, int(bx1 * sx) - x0)
    cy0 = max(0, int(by1 * sy) - y0)
    cx1 = max(cx0 + 1, min(x1 - x0, int(bx2 * sx) - x0))
    cy1 = max(cy0 + 1, min(y1 - y0, int(by2 * sy) - y0))

    patch_rgb = page_rgb[y0:y1, x0:x1]
    ph, pw = patch_rgb.shape[:2]
    gray = patch_rgb.mean(axis=2).astype(np.float32)

    # Core region mask (polygon if given, else tight OCR box)
    core_mask_im = Image.new("L", (pw, ph), 0)
    draw = ImageDraw.Draw(core_mask_im)
    if region.polygon and len(region.polygon) >= 3:
        pts = [(float(p[0]) * sx - x0, float(p[1]) * sy - y0) for p in region.polygon]
        draw.polygon(pts, fill=255)
    else:
        draw.rectangle((cx0, cy0, max(cx0 + 1, cx1 - 1), max(cy0 + 1, cy1 - 1)), fill=255)
    roi = np.asarray(core_mask_im, dtype=np.uint8) > 0

    # Estimate dominant background fill color inside the core OCR box (handles white, black, yellow, red bubbles!)
    core_pixels = patch_rgb[cy0:cy1, cx0:cx1].reshape(-1, 3)
    if core_pixels.size == 0:
        return np.zeros((ph, pw), dtype=bool), {"px_box": [x0, y0, x1, y1], "safe_to_replace": False}

    # Quantize to 16-step bins to find dominant bubble background hue even when dark ink glyphs cover 30%
    q = (core_pixels // 16) * 16 + 8
    vals, counts = np.unique(q, axis=0, return_counts=True)
    dom_idx = int(np.argmax(counts))
    dom_bin = vals[dom_idx]
    dom_frac = float(counts[dom_idx]) / max(1, len(core_pixels))
    near_dom = np.linalg.norm(core_pixels.astype(np.float32) - dom_bin.astype(np.float32), axis=1) < 42.0
    dom_rgb = np.median(core_pixels[near_dom], axis=0) if near_dom.any() else np.median(core_pixels, axis=0)
    near_dom_frac = float(near_dom.mean())

    border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    median_bg = float(np.median(border_vals)) if border_vals.size else 255.0
    bg_std = float(np.std(border_vals)) if border_vals.size else 0.0

    is_bubble_interior = is_dialogue_container and (
        bool(region.style_meta.get("is_bubble_interior"))
        or near_dom_frac >= 0.42
        or dom_frac >= 0.30
    )

    if is_bubble_interior:
        # Flood-fill connected same-color bubble interior seeded from the core OCR box!
        # This cleanly catches adjacent furigana/right-edge Japanese columns inside the same bubble
        # while stopping cleanly at dark comic bubble borders so faces/hair are untouched.
        dist_from_dom = np.linalg.norm(patch_rgb.astype(np.float32) - dom_rgb.astype(np.float32), axis=2)
        bg_like = dist_from_dom < 48.0
        labeled_bg, _ = ndimage.label(bg_like)
        core_labels = set(np.unique(labeled_bg[roi])) - {0}
        if core_labels:
            bubble_cavity = np.isin(labeled_bg, list(core_labels))
            # Fill interior holes (which are the text glyphs + furigana!) inside the connected bubble cavity
            filled_cavity = ndimage.binary_fill_holes(bubble_cavity)
            # Only remove glyphs INSIDE filled_cavity, clipped gently so we never bleed past outer edge
            glyphs_inside = filled_cavity & (~bg_like)
            # Also include glyphs inside the core box contrasting with dominant bubble fill
            core_glyphs = roi & (~bg_like)
            safe_mask = ndimage.binary_dilation(glyphs_inside | core_glyphs, iterations=2) & (filled_cavity | roi)
        else:
            safe_mask = roi & (dist_from_dom > 32.0)

        # Tighten rendered text box cleanly to non-empty masked core/bubble area
        ys_m, xs_m = np.where(safe_mask)
        if xs_m.size > 0 and ys_m.size > 0:
            render_box = [
                x0 + max(0, int(xs_m.min()) - 2),
                y0 + max(0, int(ys_m.min()) - 2),
                x0 + min(pw, int(xs_m.max()) + 3),
                y0 + min(ph, int(ys_m.max()) + 3),
            ]
        else:
            render_box = [x0 + cx0, y0 + cy0, x0 + cx1, y0 + cy1]

        return safe_mask, {
            "px_box": [x0, y0, x1, y1],
            "render_px_box": render_box,
            "safe_to_replace": True,
            "is_bubble_interior": True,
            "fill_rgb": [int(np.clip(v, 0, 255)) for v in dom_rgb],
            "median_bg": float(np.mean(dom_rgb)),
            "bg_std": round(bg_std, 2),
        }

    # Complex artwork / SFX / background text: isolate ONLY stroke foreground deviating from local background
    if region.region_type == "background_text" and bg_std > 46.0:
        # High-frequency artwork underneath: do NOT destructively mask artwork!
        return np.zeros((ph, pw), dtype=bool), {
            "px_box": [x0, y0, x1, y1],
            "safe_to_replace": False,
            "is_bubble_interior": False,
            "median_bg": median_bg,
            "bg_std": round(bg_std, 2),
            "fallback_reason": "Complex illustration texture behind background text; preserved original artwork.",
        }

    # For artistic SFX on moderately clean areas, isolate foreground glyph strokes via local contrast deviation
    local_bg = ndimage.median_filter(gray, size=max(5, min(15, min(ph, pw) // 3 | 1)))
    stroke_diff = np.abs(gray - local_bg) > 34.0
    stroke_mask = ndimage.binary_dilation(stroke_diff & roi, iterations=1) & roi
    coverage = float(stroke_mask.mean())
    if coverage > 0.72 and bg_std > 48.0:
        return np.zeros((ph, pw), dtype=bool), {
            "px_box": [x0, y0, x1, y1],
            "safe_to_replace": False,
            "is_bubble_interior": False,
            "median_bg": median_bg,
            "bg_std": round(bg_std, 2),
            "fallback_reason": "Artistic text heavily overlaps illustration strokes; using overlay fallback.",
        }

    return stroke_mask, {
        "px_box": [x0, y0, x1, y1],
        "safe_to_replace": True,
        "is_bubble_interior": False,
        "median_bg": median_bg,
        "bg_std": round(bg_std, 2),
    }
