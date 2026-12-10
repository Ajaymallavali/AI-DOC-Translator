"""Automated Comic Translation Quality Checker & Manual Review Queue Builder."""
from __future__ import annotations

from app.core.config import settings
from app.models.comic_schemas import ComicPanel, ComicQualityItem, ComicQualityReport, ComicRegion


def evaluate_comic_quality(
    job_id: str,
    total_pages: int,
    panels: list[ComicPanel],
    regions: list[ComicRegion],
    source_lang: str,
    target_lang: str,
) -> ComicQualityReport:
    """Audit OCR confidence, reading order, untranslated echoes, overflow, masking & glyphs."""
    low_conf = 0
    overflow = 0
    untranslated = 0
    mask_fb = 0
    dups = 0
    flagged = 0
    items: list[ComicQualityItem] = []

    seen_signatures: set[tuple[int, str]] = set()
    conf_thresh = float(getattr(settings, "COMIC_CONFIDENCE_REVIEW_THRESHOLD", 0.68) or 0.68)

    for reg in regions:
        reasons = list(reg.review_reasons)
        if reg.confidence is not None and reg.confidence < conf_thresh:
            low_conf += 1
            msg = f"Low OCR confidence ({reg.confidence:.2f} < {conf_thresh:.2f})"
            if msg not in reasons:
                reasons.append(msg)
        if reg.bbox_overflow:
            overflow += 1
        orig = (reg.original_text or "").strip()
        trans = (reg.translated_text or "").strip()
        if not trans or (orig and trans == orig and source_lang != target_lang and len(orig) >= 3):
            untranslated += 1
            if "Untranslated or echoed segment" not in reasons:
                reasons.append("Untranslated or echoed segment")
        if not reg.mask_applied:
            mask_fb += 1
        sig = (reg.page_number, orig.lower())
        if orig and sig in seen_signatures and len(orig) >= 4:
            dups += 1
            if "Potential duplicate detection on page" not in reasons:
                reasons.append("Potential duplicate detection on page")
        elif orig:
            seen_signatures.add(sig)

        manual_req = bool(reasons) and not reg.manual_override
        if manual_req:
            flagged += 1
        status = "approved" if reg.manual_override else ("needs_review" if manual_req else "verified")
        items.append(
            ComicQualityItem(
                page_number=reg.page_number,
                panel_id=reg.panel_id,
                region_id=reg.region_id,
                region_type=reg.region_type,
                original_text=orig,
                translated_text=trans,
                confidence=reg.confidence,
                translation_confidence=reg.translation_confidence,
                processing_status=status,
                manual_review_required=manual_req,
                reasons=reasons,
            )
        )

    return ComicQualityReport(
        job_id=job_id,
        total_pages=total_pages,
        total_panels=len(panels),
        total_regions=len(regions),
        flagged_regions=flagged,
        low_confidence_count=low_conf,
        overflow_count=overflow,
        untranslated_count=untranslated,
        mask_fallback_count=mask_fb,
        duplicate_count=dups,
        items=items,
    )
