"""Computer-Vision Comic Panel Gutter Segmentation & Reading-Direction Panel Ordering."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.models.comic_schemas import ComicPanel


def _find_gutter_splits(
    gray: np.ndarray,
    axis: int,
    min_panel_px: int,
) -> list[tuple[int, int]]:
    """
    Identify clean panel bands along `axis` (0 = horizontal row cuts, 1 = vertical col cuts)
    by finding continuous white (>238) or dark (<28) page gutter spans.
    Returns list of (start, end) intervals in pixels.
    """
    length = gray.shape[axis]
    if length < min_panel_px * 2:
        return [(0, length)]

    other_axis = 1 - axis
    white_frac = (gray > 236).mean(axis=other_axis)
    dark_frac = (gray < 28).mean(axis=other_axis)
    is_gutter = (white_frac >= 0.88) | (dark_frac >= 0.90)

    # Identify contiguous non-gutter content intervals separated by gutters >= 4px
    intervals: list[tuple[int, int]] = []
    in_content = False
    seg_start = 0
    gutter_run = 0

    for i in range(length):
        if is_gutter[i]:
            gutter_run += 1
            if in_content and gutter_run >= 4:
                seg_end = i - gutter_run + 1
                if seg_end - seg_start >= min_panel_px:
                    intervals.append((seg_start, seg_end))
                in_content = False
        else:
            if not in_content:
                seg_start = i
                in_content = True
            gutter_run = 0

    if in_content and (length - seg_start) >= min_panel_px:
        intervals.append((seg_start, length))

    return intervals or [(0, length)]


def _recursive_split_panels(
    gray: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    min_w_px: int,
    min_h_px: int,
    depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    sub = gray[y0:y1, x0:x1]
    h, w = sub.shape
    if depth >= 3 or (h < min_h_px * 2 and w < min_w_px * 2):
        return [(x0, y0, x1, y1)]

    h_bands = _find_gutter_splits(sub, axis=0, min_panel_px=min_h_px)
    if len(h_bands) > 1:
        out: list[tuple[int, int, int, int]] = []
        for by0, by1 in h_bands:
            out.extend(
                _recursive_split_panels(
                    gray, x0, y0 + by0, x1, y0 + by1, min_w_px, min_h_px, depth + 1
                )
            )
        return out

    v_bands = _find_gutter_splits(sub, axis=1, min_panel_px=min_w_px)
    if len(v_bands) > 1:
        out = []
        for bx0, bx1 in v_bands:
            out.extend(
                _recursive_split_panels(
                    gray, x0 + bx0, y0, x0 + bx1, y1, min_w_px, min_h_px, depth + 1
                )
            )
        return out

    return [(x0, y0, x1, y1)]


def _order_panels(
    boxes_pts: list[list[float]],
    reading_direction: str = "rtl",
) -> list[list[float]]:
    """
    Order detected comic panels top-to-bottom across horizontal tiers,
    then right-to-left (manga) or left-to-right (western comic) inside each tier.
    """
    if not boxes_pts:
        return []

    heights = [max(10.0, b[3] - b[1]) for b in boxes_pts]
    row_tol = max(35.0, float(np.median(heights)) * 0.45)

    # Sort roughly top-to-bottom first, cluster overlapping Y tiers
    by_top = sorted(boxes_pts, key=lambda b: b[1])
    tiers: list[list[list[float]]] = []
    for box in by_top:
        placed = False
        for tier in tiers:
            tier_top = min(t[1] for t in tier)
            tier_bot = max(t[3] for t in tier)
            y_overlap = min(tier_bot, box[3]) - max(tier_top, box[1])
            min_h = min(box[3] - box[1], tier_bot - tier_top)
            if abs(box[1] - tier_top) <= row_tol or (min_h > 0 and y_overlap / min_h >= 0.45):
                tier.append(box)
                placed = True
                break
        if not placed:
            tiers.append([box])

    ordered: list[list[float]] = []
    is_rtl = (reading_direction or "ltr").lower() == "rtl"
    for tier in tiers:
        if is_rtl:
            tier_sorted = sorted(tier, key=lambda b: (-b[2], b[1]))
        else:
            tier_sorted = sorted(tier, key=lambda b: (b[0], b[1]))
        ordered.extend(tier_sorted)
    return ordered


def detect_comic_panels(
    image_path: str | Path,
    page_number: int,
    pdf_width: float,
    pdf_height: float,
    reading_direction: str = "rtl",
) -> list[ComicPanel]:
    """
    Detect comic panel boundaries on a rendered page image using border/gutter analysis
    and return ordered ComicPanel records mapped to PDF point coordinates.
    """
    with Image.open(image_path) as im:
        gray = np.asarray(im.convert("L"), dtype=np.uint8)

    img_h, img_w = gray.shape
    min_w_px = max(48, int(img_w * 0.14))
    min_h_px = max(48, int(img_h * 0.12))

    raw_boxes_px = _recursive_split_panels(gray, 0, 0, img_w, img_h, min_w_px, min_h_px)
    if not raw_boxes_px:
        raw_boxes_px = [(0, 0, img_w, img_h)]

    sx = pdf_width / max(1.0, float(img_w))
    sy = pdf_height / max(1.0, float(img_h))

    boxes_pts = [
        [
            round(bx0 * sx, 2),
            round(by0 * sy, 2),
            round(bx1 * sx, 2),
            round(by1 * sy, 2),
        ]
        for bx0, by0, bx1, by1 in raw_boxes_px
    ]
    ordered_pts = _order_panels(boxes_pts, reading_direction=reading_direction)

    return [
        ComicPanel(
            panel_id=f"p{page_number}_panel_{idx + 1:02d}",
            page_number=page_number,
            bounding_box=box,
            reading_order=idx + 1,
            region_ids=[],
        )
        for idx, box in enumerate(ordered_pts)
    ]
