"""
Intelligent Document Router (AI-DOC Translator 2.0).

Inspects uploaded PDF/DOCX structure cleanly and routes documents to the fastest
exact processing pipeline without skipping content:
  - DOCX: Structured OpenXML / python-docx stream
  - COMIC_MANGA: Visual illustration + panel/speech-bubble OCR + inpainting pipeline
  - TEXT_PDF: High-speed native PyMuPDF text extraction (OCR bypassed)
  - SCANNED_PDF: Parallel page OCR pipeline across scanned image pages
  - MIXED_PDF: Page-level hybrid routing (native extraction for digital pages + parallel OCR for scanned pages only)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class PageRoutingPlan:
    page_number: int
    route: str  # "text" | "ocr" | "blank"
    text_chars: int = 0
    image_count: int = 0
    image_area_ratio: float = 0.0


@dataclass
class DocumentRouteDecision:
    pipeline_type: str  # TEXT_PDF | SCANNED_PDF | MIXED_PDF | DOCX | COMIC_MANGA
    total_pages: int
    text_pages: int = 0
    ocr_pages: int = 0
    blank_pages: int = 0
    scanned_ratio: float = 0.0
    recommended_mode: str = "standard"
    confidence: float = 0.9
    reasons: list[str] = field(default_factory=list)
    page_plans: list[PageRoutingPlan] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_type": self.pipeline_type,
            "total_pages": self.total_pages,
            "text_pages": self.text_pages,
            "ocr_pages": self.ocr_pages,
            "blank_pages": self.blank_pages,
            "scanned_ratio": round(self.scanned_ratio, 3),
            "recommended_mode": self.recommended_mode,
            "confidence": round(self.confidence, 3),
            "reasons": list(self.reasons),
        }


def route_document(
    file_path: str | Path,
    requested_mode: str = "auto",
    source_lang: str | None = None,
    sample_pages: int = 24,
) -> DocumentRouteDecision:
    """
    Inspect document metadata, text blocks, and image ratios to choose the
    optimal processing pipeline (`TEXT_PDF`, `SCANNED_PDF`, `MIXED_PDF`, `DOCX`,
    or `COMIC_MANGA`) while allowing explicit user mode overrides.
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    req = (requested_mode or "auto").strip().lower()

    if ext in {".docx", ".doc"}:
        return DocumentRouteDecision(
            pipeline_type="DOCX",
            total_pages=1,
            text_pages=1,
            recommended_mode="standard",
            confidence=1.0,
            reasons=["OpenXML Word document routed to structured DOCX parser."],
        )

    if ext != ".pdf":
        raise ValueError(f"Unsupported file type for document routing: {ext}")

    if req in {"comic", "manga", "comic_manga", "graphic_novel"}:
        return DocumentRouteDecision(
            pipeline_type="COMIC_MANGA",
            total_pages=1,
            recommended_mode="comic",
            confidence=1.0,
            reasons=[f"Explicit user mode override: '{requested_mode}'."],
        )

    try:
        import pymupdf as fitz
    except (ImportError, OSError):
        return DocumentRouteDecision(
            pipeline_type="TEXT_PDF",
            total_pages=1,
            text_pages=1,
            recommended_mode="standard",
            confidence=0.6,
            reasons=["PyMuPDF unavailable; defaulting to stream PDF extractor."],
        )

    doc = fitz.open(str(path))
    try:
        total_pages = max(1, len(doc))
        # Use existing comic classifier heuristics when mode is auto/comic/illustrated
        comic_score = 0.0
        if req in {"auto", "illustrated_book", "book"}:
            try:
                from app.services.comic.document_classifier import classify_document

                cls_res = classify_document(
                    file_path=str(path),
                    original_filename=path.name,
                    requested_mode=req,
                    detected_source_lang=source_lang,
                )
                if getattr(cls_res, "is_comic", False) or cls_res.document_type == "comic_manga":
                    conf = float(getattr(cls_res, "confidence", 0.0) or getattr(cls_res, "panel_density", 0.0) or 0.9)
                    return DocumentRouteDecision(
                        pipeline_type="COMIC_MANGA",
                        total_pages=total_pages,
                        ocr_pages=total_pages,
                        scanned_ratio=1.0,
                        recommended_mode="comic",
                        confidence=min(0.99, max(0.75, conf)),
                        reasons=list(getattr(cls_res, "reasons", None) or ["Classified as comic/manga layout."]),
                    )
                comic_score = float(getattr(cls_res, "confidence", 0.0) or getattr(cls_res, "panel_density", 0.0) or 0.0)
            except Exception as cls_exc:
                logger.debug("Comic classifier check skipped: %s", cls_exc)

        # Sample evenly across document (all pages if <= sample_pages) to plan page routes rapidly
        if total_pages <= sample_pages:
            indices = list(range(total_pages))
        else:
            step = total_pages / float(sample_pages)
            indices = sorted({min(total_pages - 1, int(i * step)) for i in range(sample_pages)})

        plans: list[PageRoutingPlan] = []
        text_pages = 0
        ocr_pages = 0
        blank_pages = 0

        for idx in indices:
            page = doc[idx]
            rect = page.rect
            page_area = max(1.0, float(rect.width * rect.height))
            plain_text = (page.get_text("text") or "").strip()
            text_chars = len(plain_text)
            imgs = page.get_images(full=True) or []
            img_area = 0.0
            for img in imgs:
                try:
                    for bbox in page.get_image_rects(img[0]):
                        img_area += max(0.0, float(bbox.width * bbox.height))
                except Exception:
                    continue
            ratio = min(1.0, img_area / page_area)

            if req in {"scanned", "scanned_document"}:
                route = "ocr" if (imgs or text_chars < 60) else "text"
            elif text_chars >= 40:
                route = "text"
            elif imgs:
                route = "ocr"
            else:
                route = "blank"

            if route == "text":
                text_pages += 1
            elif route == "ocr":
                ocr_pages += 1
            else:
                blank_pages += 1

            plans.append(
                PageRoutingPlan(
                    page_number=idx + 1,
                    route=route,
                    text_chars=text_chars,
                    image_count=len(imgs),
                    image_area_ratio=ratio,
                )
            )

        checked = max(1, text_pages + ocr_pages)
        scanned_ratio = ocr_pages / checked
        est_text_pages = int(round((text_pages / max(1, len(indices))) * total_pages))
        est_ocr_pages = int(round((ocr_pages / max(1, len(indices))) * total_pages))
        est_blank_pages = max(0, total_pages - est_text_pages - est_ocr_pages)

        if req in {"standard", "standard_document"} and ocr_pages == 0:
            ptype = "TEXT_PDF"
        elif ocr_pages == 0:
            ptype = "TEXT_PDF"
        elif text_pages == 0:
            ptype = "SCANNED_PDF"
        else:
            ptype = "MIXED_PDF"

        reasons = [
            f"Sampled {len(indices)}/{total_pages} pages: {text_pages} native-text, {ocr_pages} OCR-needed, {blank_pages} blank."
        ]
        if comic_score > 0:
            reasons.append(f"Comic signal below override threshold ({comic_score:.2f}); using document engine.")

        return DocumentRouteDecision(
            pipeline_type=ptype,
            total_pages=total_pages,
            text_pages=est_text_pages,
            ocr_pages=est_ocr_pages,
            blank_pages=est_blank_pages,
            scanned_ratio=scanned_ratio,
            recommended_mode="comic" if ptype == "COMIC_MANGA" else ("scanned" if ptype == "SCANNED_PDF" else "standard"),
            confidence=0.92,
            reasons=reasons,
            page_plans=plans,
        )
    finally:
        doc.close()
