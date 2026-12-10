"""FastAPI endpoints for Comic/Manga capabilities, classification, page preview, region editing, and PDF export."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.routes import get_current_user
from app.core.config import settings
from app.db.database import get_db
from app.db.models import TranslationJob, UploadedDocument, User
from app.models.comic_schemas import (
    ComicCapabilitiesResponse,
    ComicPagePreviewResponse,
    ComicPanel,
    ComicQualityReport,
    ComicRegion,
    DocumentClassification,
    RegionEditRequest,
    RegionRetryRequest,
)
from app.services.comic.comic_pipeline import ComicTranslationPipeline
from app.services.comic.contextual_translator import ComicContextualTranslator
from app.services.comic.document_classifier import classify_document
from app.services.comic.ocr_engine import ComicOCREngine, get_ocr_capabilities
from app.services.languages import get_language_catalog

logger = logging.getLogger(__name__)
comic_router = APIRouter(prefix="/comic", tags=["Comic & Manga Studio"])


def _has_opencv() -> bool:
    try:
        import cv2  # noqa: F401
        return True
    except Exception:
        return False


def _load_owned_comic_state(job_id: UUID, current_user: User, db: Session) -> tuple[TranslationJob, dict]:
    job = db.query(TranslationJob).filter(TranslationJob.id == str(job_id)).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this job")
    state = ComicTranslationPipeline.load_state(str(job_id))
    if not state:
        raise HTTPException(status_code=404, detail="Comic page inspection data is not available for this job.")
    return job, state


@comic_router.get("/capabilities", response_model=ComicCapabilitiesResponse)
async def comic_capabilities():
    """Return dynamic OCR provider availability, CV modules, and supported languages."""
    providers = get_ocr_capabilities()
    langs = [{"code": l["code"], "name": l["name"]} for l in get_language_catalog()]
    return ComicCapabilitiesResponse(
        providers=providers,
        supported_source_languages=langs,
        supported_target_languages=langs,
        opencv_available=_has_opencv(),
        numpy_available=True,
        scipy_available=True,
    )


@comic_router.post("/documents/{file_id}/classify", response_model=DocumentClassification)
async def classify_uploaded_document(
    file_id: UUID,
    requested_mode: str = Query("auto", description="Optional user override: auto, standard, comic, illustrated, scanned"),
    source_lang: Optional[str] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Classify uploaded PDF/DOCX into Standard, Scanned, Comic/Manga, Illustrated, etc."""
    doc = db.query(UploadedDocument).filter(UploadedDocument.id == str(file_id)).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    if doc.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this document")
    if not Path(doc.stored_path).exists():
        raise HTTPException(status_code=404, detail="Stored document file not found on disk")

    return classify_document(
        doc.stored_path,
        original_filename=doc.original_filename,
        requested_mode=requested_mode,
        detected_source_lang=source_lang or doc.detected_language,
    )


@comic_router.get("/jobs/{job_id}/pages/{page_number}", response_model=ComicPagePreviewResponse)
async def get_comic_page_preview(
    job_id: UUID,
    page_number: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return detected panels, ordered regions, OCR confidence, and translations for one comic page."""
    _, state = _load_owned_comic_state(job_id, current_user, db)
    total_pages = int(state.get("total_pages") or 1)
    if page_number < 1 or page_number > total_pages:
        raise HTTPException(status_code=404, detail=f"Page must be between 1 and {total_pages}")

    pm = (state.get("pages_meta") or {}).get(str(page_number)) or {}
    panels = [ComicPanel(**p) for p in state.get("panels", []) if p.get("page_number") == page_number]
    regions = [ComicRegion(**r) for r in state.get("regions", []) if r.get("page_number") == page_number]
    regions.sort(key=lambda r: r.reading_order)
    flagged = sum(1 for r in regions if r.needs_review and not r.manual_override)

    return ComicPagePreviewResponse(
        job_id=str(job_id),
        page_number=page_number,
        total_pages=total_pages,
        width=float(pm.get("width") or 595.0),
        height=float(pm.get("height") or 842.0),
        reading_direction=str(state.get("reading_direction") or "rtl"),
        panels=panels,
        regions=regions,
        quality_flagged_count=flagged,
    )


@comic_router.get("/jobs/{job_id}/pages/{page_number}/image")
async def get_comic_page_image(
    job_id: UUID,
    page_number: int,
    layer: str = Query("translated", description="Image layer: original, ocr_overlay, or translated"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Serve rendered PNG page image for Original | OCR Detection | Translated Result comparison."""
    _, state = _load_owned_comic_state(job_id, current_user, db)
    pm = (state.get("pages_meta") or {}).get(str(page_number))
    if not pm:
        raise HTTPException(status_code=404, detail="Rendered page image not found")

    key_map = {
        "original": "orig_image",
        "ocr_overlay": "overlay_image",
        "translated": "translated_image",
    }
    img_key = key_map.get(layer.strip().lower())
    if not img_key:
        raise HTTPException(status_code=400, detail="layer must be original, ocr_overlay, or translated")

    img_path = Path(str(pm.get(img_key) or ""))
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Page {page_number} '{layer}' image missing on disk")
    return FileResponse(str(img_path), media_type="image/png", headers={"Cache-Control": "no-store"})


@comic_router.patch("/jobs/{job_id}/regions/{region_id}", response_model=ComicPagePreviewResponse)
async def edit_comic_region(
    job_id: UUID,
    region_id: str,
    payload: RegionEditRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Manually edit OCR text, translated text, region_type, or reading_order and re-render that page."""
    _, state = _load_owned_comic_state(job_id, current_user, db)
    regions_list = state.get("regions") or []
    target_idx = next((i for i, r in enumerate(regions_list) if r.get("region_id") == region_id), None)
    if target_idx is None:
        raise HTTPException(status_code=404, detail="Region not found")

    reg = dict(regions_list[target_idx])
    page_num = int(reg["page_number"])
    if payload.original_text is not None:
        reg["original_text"] = payload.original_text.strip()
    if payload.translated_text is not None:
        reg["translated_text"] = payload.translated_text.strip()
    if payload.region_type is not None:
        reg["region_type"] = payload.region_type
    if payload.reading_order is not None:
        reg["reading_order"] = int(payload.reading_order)
    if payload.orientation is not None:
        reg["orientation"] = payload.orientation
    if payload.approve_manual:
        reg["manual_override"] = True
        reg["needs_review"] = False
        reg["review_reasons"] = []

    regions_list[target_idx] = reg
    state["regions"] = regions_list
    ComicTranslationPipeline.save_state(str(job_id), state)
    updated_state = ComicTranslationPipeline().rerender_page_from_state(str(job_id), page_num)

    pm = (updated_state.get("pages_meta") or {}).get(str(page_num)) or {}
    panels = [ComicPanel(**p) for p in updated_state["panels"] if p["page_number"] == page_num]
    page_regs = [ComicRegion(**r) for r in updated_state["regions"] if r["page_number"] == page_num]
    page_regs.sort(key=lambda r: r.reading_order)
    return ComicPagePreviewResponse(
        job_id=str(job_id),
        page_number=page_num,
        total_pages=int(updated_state["total_pages"]),
        width=float(pm.get("width") or 595.0),
        height=float(pm.get("height") or 842.0),
        reading_direction=str(updated_state.get("reading_direction") or "rtl"),
        panels=panels,
        regions=page_regs,
        quality_flagged_count=sum(1 for r in page_regs if r.needs_review and not r.manual_override),
    )


@comic_router.post("/jobs/{job_id}/regions/{region_id}/retry-ocr", response_model=ComicPagePreviewResponse)
async def retry_comic_region_ocr(
    job_id: UUID,
    region_id: str,
    payload: RegionRetryRequest | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Crop and re-run high-accuracy OCR on one selected region, re-translate it, and re-render the page."""
    _, state = _load_owned_comic_state(job_id, current_user, db)
    regions_list = state.get("regions") or []
    target_idx = next((i for i, r in enumerate(regions_list) if r.get("region_id") == region_id), None)
    if target_idx is None:
        raise HTTPException(status_code=404, detail="Region not found")

    reg = ComicRegion(**regions_list[target_idx])
    page_num = reg.page_number
    pm = (state.get("pages_meta") or {}).get(str(page_num)) or {}
    ocr = ComicOCREngine()
    crop_hit = ocr.recognize_region_crop(
        image_path=pm["orig_image"],
        page_number=page_num,
        pdf_width=float(pm.get("width") or 595.0),
        pdf_height=float(pm.get("height") or 842.0),
        crop_bbox_pts=reg.bounding_box,
        source_lang=state.get("source_lang"),
        high_accuracy=bool(payload.high_accuracy if payload else True),
    )
    if crop_hit and (crop_hit.get("text") or "").strip():
        reg = reg.model_copy(
            update={
                "original_text": crop_hit["text"].strip(),
                "confidence": crop_hit.get("confidence"),
                "ocr_provider": str(crop_hit.get("ocr_provider") or reg.ocr_provider),
                "detected_language": str(crop_hit.get("detected_language") or reg.detected_language),
            }
        )
        page_objs = [ComicRegion(**r) for r in regions_list if r["page_number"] == page_num]
        opts = state.get("comic_options") or {}
        translator = ComicContextualTranslator()
        reg = translator.translate_single_region(
            target_region=reg,
            page_regions=page_objs,
            source_lang=str(state.get("source_lang") or "auto"),
            target_lang=(payload.target_lang if payload and payload.target_lang else str(state.get("target_lang") or "eng_Latn")),
            context_profile=state.get("context_profile") or {},
            translation_style=(payload.translation_style if payload and payload.translation_style else str(opts.get("translation_style") or "natural")),
            preserve_names=bool(opts.get("preserve_names", True)),
            sfx_mode=str(opts.get("sfx_mode") or "replace"),
        )
        regions_list[target_idx] = reg.model_dump()
        state["regions"] = regions_list
        ComicTranslationPipeline.save_state(str(job_id), state)

    updated_state = ComicTranslationPipeline().rerender_page_from_state(str(job_id), page_num)
    panels = [ComicPanel(**p) for p in updated_state["panels"] if p["page_number"] == page_num]
    page_regs = [ComicRegion(**r) for r in updated_state["regions"] if r["page_number"] == page_num]
    page_regs.sort(key=lambda r: r.reading_order)
    return ComicPagePreviewResponse(
        job_id=str(job_id),
        page_number=page_num,
        total_pages=int(updated_state["total_pages"]),
        width=float(pm.get("width") or 595.0),
        height=float(pm.get("height") or 842.0),
        reading_direction=str(updated_state.get("reading_direction") or "rtl"),
        panels=panels,
        regions=page_regs,
        quality_flagged_count=sum(1 for r in page_regs if r.needs_review and not r.manual_override),
    )


@comic_router.post("/jobs/{job_id}/regions/{region_id}/retry-translate", response_model=ComicPagePreviewResponse)
async def retry_comic_region_translation(
    job_id: UUID,
    region_id: str,
    payload: RegionRetryRequest | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Re-translate one selected region using surrounding panel dialogue context and re-render page."""
    _, state = _load_owned_comic_state(job_id, current_user, db)
    regions_list = state.get("regions") or []
    target_idx = next((i for i, r in enumerate(regions_list) if r.get("region_id") == region_id), None)
    if target_idx is None:
        raise HTTPException(status_code=404, detail="Region not found")

    reg = ComicRegion(**regions_list[target_idx])
    page_num = reg.page_number
    pm = (state.get("pages_meta") or {}).get(str(page_num)) or {}
    page_objs = [ComicRegion(**r) for r in regions_list if r["page_number"] == page_num]
    opts = state.get("comic_options") or {}
    translator = ComicContextualTranslator()
    updated_reg = translator.translate_single_region(
        target_region=reg,
        page_regions=page_objs,
        source_lang=str(state.get("source_lang") or "auto"),
        target_lang=(payload.target_lang if payload and payload.target_lang else str(state.get("target_lang") or "eng_Latn")),
        context_profile=state.get("context_profile") or {},
        translation_style=(payload.translation_style if payload and payload.translation_style else str(opts.get("translation_style") or "natural")),
        preserve_names=bool(opts.get("preserve_names", True)),
        sfx_mode=str(opts.get("sfx_mode") or "replace"),
    )
    regions_list[target_idx] = updated_reg.model_dump()
    state["regions"] = regions_list
    ComicTranslationPipeline.save_state(str(job_id), state)
    updated_state = ComicTranslationPipeline().rerender_page_from_state(str(job_id), page_num)

    panels = [ComicPanel(**p) for p in updated_state["panels"] if p["page_number"] == page_num]
    page_regs = [ComicRegion(**r) for r in updated_state["regions"] if r["page_number"] == page_num]
    page_regs.sort(key=lambda r: r.reading_order)
    return ComicPagePreviewResponse(
        job_id=str(job_id),
        page_number=page_num,
        total_pages=int(updated_state["total_pages"]),
        width=float(pm.get("width") or 595.0),
        height=float(pm.get("height") or 842.0),
        reading_direction=str(updated_state.get("reading_direction") or "rtl"),
        panels=panels,
        regions=page_regs,
        quality_flagged_count=sum(1 for r in page_regs if r.needs_review and not r.manual_override),
    )


@comic_router.get("/jobs/{job_id}/quality", response_model=ComicQualityReport)
async def get_comic_quality_report(
    job_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return full automated quality check & manual review queue for a comic translation job."""
    _, state = _load_owned_comic_state(job_id, current_user, db)
    qa = state.get("quality") or {}
    return ComicQualityReport(**qa)


@comic_router.get("/jobs/{job_id}/export")
async def export_comic_pdf(
    job_id: UUID,
    variant: str = Query("reconstructed", description="reconstructed, annotated, or transcript"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Download Reconstructed Comic PDF, Original + Translation Annotations PDF, or Transcript PDF."""
    job, state = _load_owned_comic_state(job_id, current_user, db)
    v = variant.strip().lower()
    exports = state.get("exports") or {}
    key_map = {
        "reconstructed": exports.get("reconstructed_pdf") or job.output_pdf,
        "annotated": exports.get("annotated_pdf"),
        "transcript": exports.get("transcript_pdf"),
    }
    fname = key_map.get(v)
    if not fname:
        raise HTTPException(status_code=400, detail="variant must be reconstructed, annotated, or transcript")
    fpath = Path(settings.OUTPUT_DIR) / fname
    if not fpath.exists():
        raise HTTPException(status_code=404, detail=f"Comic {v} PDF file missing on disk")
    return FileResponse(str(fpath), media_type="application/pdf", filename=fname)
