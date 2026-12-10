"""Region Deduplication & Visual/Textual Speech Bubble / SFX Classification."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


_KATAKANA_SFX_RE = re.compile(r"^[\u30A0-\u30FF\u30FC!！?？ー・\s]{1,16}$")
_ASCII_SFX_RE = re.compile(r"^[A-Z0-9!?\-.*]{2,14}$")


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / max(1.0, area_a + area_b - inter)


def _measure_interior_uniformity(
    gray: np.ndarray,
    bbox_pts: list[float],
    sx_px: float,
    sy_px: float,
) -> tuple[bool, float]:
    """Return (is_bubble_like, edge_density) by sampling interior vs border of the region."""
    ih, iw = gray.shape
    x1 = max(0, min(iw - 1, int(bbox_pts[0] * sx_px)))
    y1 = max(0, min(ih - 1, int(bbox_pts[1] * sy_px)))
    x2 = max(x1 + 2, min(iw, int(bbox_pts[2] * sx_px)))
    y2 = max(y1 + 2, min(ih, int(bbox_pts[3] * sy_px)))

    patch = gray[y1:y2, x1:x2]
    if patch.size < 16:
        return False, 0.2
    # High median brightness (>210) or clean dark box (<40) with bright text indicates clean balloon/box
    bright_frac = float((patch > 218).mean())
    dark_frac = float((patch < 38).mean())
    gx = np.abs(np.diff(patch.astype(np.float32), axis=1)).mean() if patch.shape[1] > 2 else 0.0
    gy = np.abs(np.diff(patch.astype(np.float32), axis=0)).mean() if patch.shape[0] > 2 else 0.0
    grad = (gx + gy) / 255.0
    is_bubble = bright_frac >= 0.45 or dark_frac >= 0.45
    return is_bubble, round(float(grad), 4)


def deduplicate_and_classify_regions(
    raw_regions: list[dict[str, Any]],
    image_path: str | Path,
    pdf_width: float,
    pdf_height: float,
) -> list[dict[str, Any]]:
    """
    Deduplicate overlapping multi-provider OCR detections (IoU >= 0.55) and classify each region:
    speech_bubble, dialogue_box, narration_box, sfx, background_text, caption, annotation.
    """
    if not raw_regions:
        return []

    with Image.open(image_path) as im:
        gray = np.asarray(im.convert("L"), dtype=np.uint8)
    ih, iw = gray.shape
    sx_px = iw / max(1.0, pdf_width)
    sy_px = ih / max(1.0, pdf_height)

    # Deduplicate overlapping detections & suppress nested tiny furigana ruby sub-boxes
    deduped: list[dict[str, Any]] = []
    for item in raw_regions:
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        item_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        duplicate_idx = None
        skip_nested = False
        for idx, prev in enumerate(deduped):
            pb = prev["bbox"]
            ix1, iy1 = max(bbox[0], pb[0]), max(bbox[1], pb[1])
            ix2, iy2 = min(bbox[2], pb[2]), min(bbox[3], pb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            prev_area = max(1.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            # Tiny furigana fragment inside an already-extracted larger bubble
            if inter / item_area >= 0.72 and item_area < prev_area * 0.35 and len(str(item.get("text") or "")) <= 6:
                skip_nested = True
                break
            if _bbox_iou(bbox, pb) >= 0.55:
                duplicate_idx = idx
                break
        if skip_nested:
            continue
        if duplicate_idx is None:
            deduped.append(dict(item))
        else:
            prev = deduped[duplicate_idx]
            prev_score = float(prev.get("confidence") or 0.0) + len(prev.get("text") or "") * 0.01
            cur_score = float(item.get("confidence") or 0.0) + len(item.get("text") or "") * 0.01
            if cur_score > prev_score:
                deduped[duplicate_idx] = dict(item)

    classified: list[dict[str, Any]] = []
    for item in deduped:
        txt = (item.get("text") or "").strip()
        bbox = item["bbox"]
        bw = max(1.0, bbox[2] - bbox[0])
        bh = max(1.0, bbox[3] - bbox[1])
        is_bubble, grad = _measure_interior_uniformity(gray, bbox, sx_px, sy_px)

        rtype = str(item.get("region_type") or "").strip().lower()
        valid_types = {
            "speech_bubble",
            "dialogue_box",
            "narration_box",
            "sfx",
            "background_text",
            "caption",
            "annotation",
        }
        if rtype not in valid_types:
            rtype = "speech_bubble"

        # Refine heuristics without clobbering strong Vision SFX or narration labels
        if _KATAKANA_SFX_RE.match(txt) and not is_bubble and (bw >= 50 or bh >= 50):
            rtype = "sfx"
        elif rtype == "speech_bubble" and not is_bubble and _ASCII_SFX_RE.match(txt):
            rtype = "background_text" if len(txt) <= 8 else "sfx"
        elif rtype == "speech_bubble" and not is_bubble and grad > 0.16:
            rtype = "sfx" if ("!" in txt or bh > 75) else "background_text"
        elif rtype == "narration_box" and len(txt) <= 30 and is_bubble:
            rtype = "dialogue_box"

        item_out = dict(item)
        item_out["region_type"] = rtype
        item_out["style_meta"] = {
            **(item.get("style_meta") or {}),
            "is_bubble_interior": is_bubble,
            "background_edge_density": grad,
        }
        classified.append(item_out)
    return classified
