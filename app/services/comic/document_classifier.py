"""Intelligent Document Type Classification (Standard PDF, Scanned, Comic/Manga, Illustrated, etc.)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from app.models.comic_schemas import DocumentClassification

logger = logging.getLogger(__name__)

_COMIC_FILENAME_HINTS = (
    "manga",
    "comic",
    "dragon ball",
    "one piece",
    "naruto",
    "bleach",
    "manhwa",
    "manhua",
    "webtoon",
    "graphic novel",
    "comicbook",
    "doujin",
    "volume",
    "vol.",
    "ch.",
)

_RESEARCH_HINTS = ("abstract", "introduction", "methodology", "references", "et al.", "doi:", "arxiv", "theorem")
_EDU_HINTS = ("chapter", "exercise", "lesson", "worksheet", "curriculum", "learning objectives", "quiz")
_BIZ_HINTS = ("quarterly", "revenue", "invoice", "agreement", "executive summary", "fiscal", "board")


def _estimate_page_panel_density(page: Any) -> float:
    """Estimate normalized comic-panel gutter density (0..1) on an image-heavy page."""
    try:
        pix = page.get_pixmap(dpi=48, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        gray = arr.mean(axis=2) if arr.ndim == 3 else arr
        h, w = gray.shape
        if h < 40 or w < 40:
            return 0.0
        # Comic pages typically feature crisp white/black uniform gutters dividing panels
        row_uniform_white = (gray > 240).mean(axis=1) > 0.85
        row_uniform_dark = (gray < 25).mean(axis=1) > 0.85
        col_uniform_white = (gray > 240).mean(axis=0) > 0.85
        col_uniform_dark = (gray < 25).mean(axis=0) > 0.85

        def _count_bands(mask: np.ndarray) -> int:
            bands = 0
            in_band = False
            run = 0
            for flag in mask:
                if flag:
                    run += 1
                    if not in_band and run >= 2:
                        bands += 1
                        in_band = True
                else:
                    in_band = False
                    run = 0
            return bands

        h_bands = _count_bands(row_uniform_white) + _count_bands(row_uniform_dark)
        v_bands = _count_bands(col_uniform_white) + _count_bands(col_uniform_dark)
        pix = None
        if h_bands >= 3 or (h_bands >= 2 and v_bands >= 1):
            return min(1.0, (h_bands + v_bands) / 8.0)
        return min(1.0, (h_bands + v_bands) / 12.0)
    except Exception:
        return 0.0


def classify_document(
    file_path: str | Path,
    original_filename: str | None = None,
    requested_mode: str = "auto",
    requested_genre: str = "auto",
    detected_source_lang: str | None = None,
) -> DocumentClassification:
    """
    Classify PDF or DOCX document type using metadata, image/text ratios,
    page layout structure, panel gutter signals, and filename hints.
    """
    path = Path(file_path)
    fname = (original_filename or path.name or "").lower()
    ext = path.suffix.lower()
    reasons: list[str] = []

    if ext == ".docx":
        mode_map = {
            "comic": "comic",
            "illustrated": "illustrated",
            "scanned": "scanned",
            "standard": "standard",
        }
        chosen_mode = mode_map.get(requested_mode, "standard")
        return DocumentClassification(
            document_type="standard_pdf",
            mode=chosen_mode,  # type: ignore[arg-type]
            is_comic=(chosen_mode == "comic"),
            recommended_reading_direction="ltr",
            page_count=1,
            sampled_pages=1,
            text_pages=1,
            image_pages=0,
            total_selectable_chars=0,
            image_to_text_ratio=0.0,
            panel_density=0.0,
            reasons=["DOCX word-processing document detected."],
        )

    import pymupdf as fitz

    doc = fitz.open(str(path))
    total_pages = max(1, len(doc))
    sample_indices = sorted(
        set(
            [0, min(1, total_pages - 1), min(2, total_pages - 1)]
            + [int((total_pages - 1) * q) for q in (0.25, 0.5, 0.75)]
        )
    )[:6]

    text_pages = 0
    image_pages = 0
    total_chars = 0
    image_area_fracs: list[float] = []
    panel_scores: list[float] = []
    sample_text_acc: list[str] = []
    block_lengths: list[int] = []

    try:
        for idx in sample_indices:
            page = doc[idx]
            page_area = max(1.0, float(page.rect.width * page.rect.height))
            txt = (page.get_text("text") or "").strip()
            n_chars = len(txt)
            total_chars += n_chars
            if txt:
                sample_text_acc.append(txt[:600].lower())
                for blk in page.get_text("blocks") or []:
                    btxt = str(blk[4] or "").strip() if len(blk) >= 5 else ""
                    if btxt:
                        block_lengths.append(len(btxt))
            if n_chars >= 40:
                text_pages += 1

            imgs = page.get_images(full=True) or []
            img_area = 0.0
            for img in imgs:
                try:
                    rects = page.get_image_rects(img[0])
                    for r in rects:
                        img_area += float(r.width * r.height)
                except Exception:
                    img_area += page_area * 0.5
            if imgs or len(page.get_drawings()) >= 2:
                image_pages += 1
            frac = min(1.0, img_area / page_area) if imgs else (0.7 if len(page.get_drawings()) >= 2 and n_chars < 40 else 0.0)
            image_area_fracs.append(frac)

            if n_chars < 80 or frac >= 0.45:
                panel_scores.append(_estimate_page_panel_density(page))
    finally:
        doc.close()

    sampled = max(1, len(sample_indices))
    avg_img_frac = float(sum(image_area_fracs) / sampled) if image_area_fracs else 0.0
    avg_panel_density = float(sum(panel_scores) / len(panel_scores)) if panel_scores else 0.0
    avg_chars_per_page = total_chars / sampled
    # Normalized image-to-text signal: 1.0 = pure image PDF, 0.0 = pure text PDF
    img_to_text_ratio = round(
        avg_img_frac / max(0.15, avg_img_frac + min(1.0, avg_chars_per_page / 500.0)),
        3,
    )

    joined_sample = " ".join(sample_text_acc)
    has_comic_hint = any(h in fname for h in _COMIC_FILENAME_HINTS) or requested_genre in {"comic", "manga"}
    has_jpn_rtl_hint = bool(detected_source_lang and any(k in str(detected_source_lang).lower() for k in ("jpn", "ja", "ara", "urd", "heb")))
    has_cjk_chars = any(0x3040 <= ord(c) <= 0x30FF or 0x4E00 <= ord(c) <= 0x9FFF for c in joined_sample)
    rtl_direction: str = "rtl" if (has_jpn_rtl_hint or has_cjk_chars or any(k in fname for k in ("manga", "dragon ball", "naruto", "bleach", "one piece", "doujin"))) else "ltr"

    # Determine automatic classification
    if image_pages >= max(1, int(sampled * 0.7)) and total_chars < 80 * sampled:
        if has_comic_hint or avg_panel_density >= 0.32:
            doc_type = "comic_manga"
            mode = "comic"
            reasons.append(f"Image-dominant pages ({image_pages}/{sampled}) with comic panel structure (density={avg_panel_density:.2f}).")
        else:
            doc_type = "scanned_pdf"
            mode = "scanned"
            reasons.append(f"Scanned image-only pages ({image_pages}/{sampled}) with minimal selectable text ({total_chars} chars).")
    elif has_comic_hint and (image_pages >= 1 or (block_lengths and (sum(block_lengths) / len(block_lengths)) < 85)):
        doc_type = "graphic_novel" if total_chars >= 80 * sampled else "comic_manga"
        mode = "comic"
        reasons.append("Comic / graphic-novel characteristics detected from layout and metadata hints.")
    elif avg_img_frac >= 0.35 and text_pages >= max(1, sampled // 2):
        doc_type = "illustrated_book"
        mode = "illustrated"
        reasons.append(f"Mixed text and high visual artwork coverage ({avg_img_frac:.0%}).")
    elif any(k in joined_sample for k in _RESEARCH_HINTS):
        doc_type = "research_paper"
        mode = "standard"
        reasons.append("Academic / research paper sections detected.")
    elif any(k in joined_sample for k in _EDU_HINTS):
        doc_type = "educational"
        mode = "standard"
        reasons.append("Educational / textbook structure detected.")
    elif any(k in joined_sample for k in _BIZ_HINTS):
        doc_type = "business"
        mode = "standard"
        reasons.append("Business / structured report terminology detected.")
    else:
        doc_type = "standard_pdf"
        mode = "standard"
        reasons.append("Selectable standard PDF text layout detected.")

    # Apply explicit user mode override when requested
    req = (requested_mode or "auto").strip().lower()
    if req in {"comic", "comic_manga"}:
        mode = "comic"
        if doc_type not in {"comic_manga", "graphic_novel"}:
            doc_type = "comic_manga"
        reasons.append("User selected Comic / Manga processing mode.")
    elif req in {"standard", "standard_pdf"}:
        mode = "standard"
        if doc_type in {"comic_manga", "scanned_pdf"}:
            doc_type = "standard_pdf"
        reasons.append("User selected Standard Document mode.")
    elif req in {"illustrated", "illustrated_book"}:
        mode = "illustrated"
        doc_type = "illustrated_book"
        reasons.append("User selected Illustrated Book mode.")
    elif req in {"scanned", "scanned_pdf"}:
        mode = "scanned"
        doc_type = "scanned_pdf"
        reasons.append("User selected Scanned Document mode.")

    return DocumentClassification(
        document_type=doc_type,  # type: ignore[arg-type]
        mode=mode,  # type: ignore[arg-type]
        is_comic=(mode == "comic"),
        recommended_reading_direction=rtl_direction,  # type: ignore[arg-type]
        page_count=total_pages,
        sampled_pages=sampled,
        text_pages=text_pages,
        image_pages=image_pages,
        total_selectable_chars=total_chars,
        image_to_text_ratio=img_to_text_ratio,
        panel_density=round(avg_panel_density, 3),
        reasons=reasons,
    )
