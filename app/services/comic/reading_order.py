"""Panel-Aware Hierarchical Comic/Manga Reading Order Reconstruction."""
from __future__ import annotations

from typing import Any

from app.models.comic_schemas import ComicPanel, ComicRegion


def resolve_reading_direction(
    requested_direction: str = "auto",
    source_lang: str | None = None,
    detected_texts: list[str] | None = None,
) -> str:
    req = (requested_direction or "auto").strip().lower()
    if req in {"rtl", "ltr"}:
        return req
    if source_lang and any(k in str(source_lang).lower() for k in ("jpn", "ja", "ara", "urd", "heb", "pes")):
        return "rtl"
    joined = " ".join(detected_texts or [])
    if any(0x3040 <= ord(c) <= 0x30FF for c in joined):
        return "rtl"
    return "ltr"


def _intersection_area(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def _assign_panel_id(bbox: list[float], panels: list[ComicPanel]) -> ComicPanel:
    cx = (bbox[0] + bbox[2]) * 0.5
    cy = (bbox[1] + bbox[3]) * 0.5
    best_panel = panels[0]
    best_overlap = -1.0
    for p in panels:
        px1, py1, px2, py2 = p.bounding_box
        overlap = _intersection_area(bbox, p.bounding_box)
        if px1 <= cx <= px2 and py1 <= cy <= py2:
            return p
        if overlap > best_overlap:
            best_overlap = overlap
            best_panel = p
    if best_overlap > 0.0:
        return best_panel
    # Nearest panel by Euclidean center distance if slightly outside border
    return min(
        panels,
        key=lambda p: (
            ((cx - (p.bounding_box[0] + p.bounding_box[2]) * 0.5) ** 2)
            + ((cy - (p.bounding_box[1] + p.bounding_box[3]) * 0.5) ** 2)
        ),
    )


def _sort_regions_inside_panel(
    items: list[dict[str, Any]],
    reading_direction: str,
) -> tuple[list[dict[str, Any]], set[int]]:
    """
    Sort speech bubbles & captions cleanly inside one panel:
      - RTL (Manga): dialogue/captions prioritized top-to-bottom in row bands, right-to-left (-x2, y1)
      - LTR (Comic): left-to-right (x1) inside top-to-bottom bands
      - SFX / background text placed cleanly right after surrounding panel dialogue unless primary
    Returns (sorted_items, uncertain_indices_in_sorted).
    """
    if not items:
        return [], set()

    is_rtl = reading_direction == "rtl"
    # Cluster bubbles into panel sub-rows when vertical gap indicates distinct beats
    sorted_y = sorted(items, key=lambda r: r["bbox"][1])
    tiers: list[list[dict[str, Any]]] = []
    for r in sorted_y:
        placed = False
        ry1, ry2 = r["bbox"][1], r["bbox"][3]
        for tier in tiers:
            ty1 = min(x["bbox"][1] for x in tier)
            ty2 = max(x["bbox"][3] for x in tier)
            ov = min(ty2, ry2) - max(ty1, ry1)
            min_h = min(ry2 - ry1, ty2 - ty1)
            if abs(ry1 - ty1) <= 45.0 or (min_h > 0 and ov / min_h >= 0.35):
                tier.append(r)
                placed = True
                break
        if not placed:
            tiers.append([r])

    ordered: list[dict[str, Any]] = []
    for tier in tiers:
        if is_rtl:
            tier_sorted = sorted(
                tier,
                key=lambda r: (
                    1 if r.get("region_type") in {"sfx", "background_text"} else 0,
                    -round((r["bbox"][0] + r["bbox"][2]) * 0.5 / 24.0),
                    r["bbox"][1],
                ),
            )
        else:
            tier_sorted = sorted(
                tier,
                key=lambda r: (
                    1 if r.get("region_type") in {"sfx", "background_text"} else 0,
                    round((r["bbox"][0] + r["bbox"][2]) * 0.5 / 24.0),
                    r["bbox"][1],
                ),
            )
        ordered.extend(tier_sorted)

    uncertain: set[int] = set()
    for i in range(len(ordered) - 1):
        a = ordered[i]["bbox"]
        b = ordered[i + 1]["bbox"]
        # Flag if overlapping boxes make intra-panel order ambiguous
        if _intersection_area(a, b) > 0.25 * min(
            max(1.0, (a[2] - a[0]) * (a[3] - a[1])),
            max(1.0, (b[2] - b[0]) * (b[3] - b[1])),
        ):
            uncertain.add(i)
            uncertain.add(i + 1)

    return ordered, uncertain


def reconstruct_page_reading_order(
    page_number: int,
    panels: list[ComicPanel],
    classified_regions: list[dict[str, Any]],
    reading_direction: str = "rtl",
    confidence_threshold: float = 0.68,
) -> tuple[list[ComicPanel], list[ComicRegion]]:
    """
    Associate text regions to ordered panels, reconstruct reading order across the page,
    and materialize structured ComicRegion models with genuine confidence & review flags.
    """
    if not panels:
        panels = [
            ComicPanel(
                panel_id=f"p{page_number}_panel_01",
                page_number=page_number,
                bounding_box=[0.0, 0.0, 1000.0, 1000.0],
                reading_order=1,
                region_ids=[],
            )
        ]

    by_panel: dict[str, list[dict[str, Any]]] = {p.panel_id: [] for p in panels}
    for reg in classified_regions:
        panel = _assign_panel_id(reg["bbox"], panels)
        by_panel[panel.panel_id].append(reg)

    final_regions: list[ComicRegion] = []
    updated_panels: list[ComicPanel] = []
    global_order = 1

    for panel in sorted(panels, key=lambda p: p.reading_order):
        p_regs = by_panel.get(panel.panel_id, [])
        ordered_regs, uncertain_idx = _sort_regions_inside_panel(p_regs, reading_direction)
        p_region_ids: list[str] = []

        for local_idx, raw in enumerate(ordered_regs):
            reg_id = f"p{page_number}_reg_{global_order:03d}"
            conf = raw.get("confidence")
            reasons: list[str] = []
            if conf is not None and conf < confidence_threshold:
                reasons.append(f"Low OCR confidence ({conf:.2f})")
            if not (raw.get("text") or "").strip():
                reasons.append("Empty OCR text")
            if local_idx in uncertain_idx:
                reasons.append("Overlapping regions — verify reading order")

            region = ComicRegion(
                page_number=page_number,
                panel_id=panel.panel_id,
                region_id=reg_id,
                region_type=raw.get("region_type", "speech_bubble"),
                original_text=(raw.get("text") or "").strip(),
                translated_text="",
                detected_language=raw.get("detected_language", "Unknown"),
                orientation=raw.get("orientation", "horizontal"),
                bounding_box=list(raw["bbox"]),
                polygon=list(raw.get("polygon") or []),
                reading_order=global_order,
                confidence=conf,
                ocr_provider=str(raw.get("ocr_provider") or "unknown"),
                translation_confidence=None,
                needs_review=bool(reasons),
                review_reasons=reasons,
                style_meta=dict(raw.get("style_meta") or {}),
            )
            final_regions.append(region)
            p_region_ids.append(reg_id)
            global_order += 1

        updated_panels.append(panel.model_copy(update={"region_ids": p_region_ids}))

    return updated_panels, final_regions
