"""Database-backed translation job executor shared by FastAPI BackgroundTasks and Celery."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.db.database import SessionLocal
from app.db.models import TranslationJob, UploadedDocument
from app.services.contextual_pipeline import ContextualTranslationPipeline
from app.services.extractor import extract_document
from app.services.layout_output import generate_outputs

logger = logging.getLogger(__name__)


class JobCancelledError(Exception):
    """Raised cleanly when a user stops an active translation job."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _write_chat_index(
    job_id: str,
    pages: int,
    pipeline_result: dict[str, Any],
) -> None:
    """Persist compact bilingual segments JSON for instant post-translation AI Chat without re-OCR."""
    try:
        out_dir = Path(settings.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        index_path = out_dir / f"chat_index_{job_id}.json"
        compact_segs = [
            {
                "segment_id": str(s.get("segment_id") or f"seg_{idx + 1}"),
                "page_number": int(s.get("page_number") or 1),
                "text": str(s.get("text") or "")[:1500],
                "translated_text": str(s.get("translated_text") or "")[:1500],
            }
            for idx, s in enumerate((pipeline_result.get("segments") or [])[:8000])
            if (s.get("text") or s.get("translated_text") or "").strip()
        ]
        payload = {
            "pages": int(pages or 1),
            "source_lang": pipeline_result.get("source_lang"),
            "target_lang": pipeline_result.get("target_lang"),
            "segments": compact_segs,
        }
        index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.debug("Chat index sidecar skipped for job %s: %s", job_id, exc)


def execute_translation_job(job_id: str) -> dict[str, Any]:
    """Run extraction, context-aware translation, refinement, and output generation."""
    with SessionLocal() as db:
        job = db.query(TranslationJob).filter(TranslationJob.id == job_id).first()
        if not job:
            raise ValueError(f"TranslationJob {job_id} not found")

        if job.status == "completed":
            return {"status": "completed", "job_id": job_id}
        if job.status == "cancelled":
            return {"status": "cancelled", "job_id": job_id}

        doc = (
            db.query(UploadedDocument)
            .filter(UploadedDocument.id == job.document_id)
            .first()
        )
        if not doc or not Path(doc.stored_path).exists():
            job.status = "failed"
            job.error = "Associated uploaded document not found on disk."
            job.completed_at = _utcnow()
            db.commit()
            return {"status": "failed", "job_id": job_id}

        file_path = doc.stored_path
        original_filename = doc.original_filename
        user_id = str(job.user_id) if job.user_id else None
        source_lang = job.source_lang
        target_lang = job.target_lang
        document_type = job.document_type
        tone = job.tone
        audience = job.audience
        output_mode = job.output_mode
        include_explanations = job.include_explanations
        summarize = job.summarize
        custom_instructions = job.custom_instructions
        comic_options = dict(getattr(job, "comic_options", None) or {})
        translation_style = str(comic_options.get("translation_style") or tone or "natural")
        existing_checkpoint = job.checkpoint_data

        job.status = "processing"
        job.progress = 5
        job.current_step = "Extracting text and layout from document"
        db.commit()

    last_progress = {"pct": -1, "status": "", "step": ""}
    cancel_state = {"last_checked": 0.0}

    def _ensure_not_cancelled(force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - cancel_state["last_checked"]) < 1.0:
            return
        cancel_state["last_checked"] = now
        with SessionLocal() as db:
            row = (
                db.query(TranslationJob.status)
                .filter(TranslationJob.id == job_id)
                .first()
            )
            if not row or row[0] == "cancelled":
                raise JobCancelledError("Translation stopped by user.")

    def _update_progress(pct: int, status: str, step: str) -> None:
        _ensure_not_cancelled(force=False)
        if pct == last_progress["pct"] and status == last_progress["status"] and step == last_progress["step"]:
            return
        last_progress["pct"] = pct
        last_progress["status"] = status
        last_progress["step"] = step
        with SessionLocal() as db:
            updated = (
                db.query(TranslationJob)
                .filter(TranslationJob.id == job_id, TranslationJob.status != "cancelled")
                .update(
                    {"progress": pct, "status": status, "current_step": step},
                    synchronize_session=False,
                )
            )
            db.commit()
            if updated == 0:
                raise JobCancelledError("Translation stopped by user.")

    def _save_checkpoint(cp_data: dict[str, Any]) -> None:
        _ensure_not_cancelled(force=True)
        with SessionLocal() as db:
            updated = (
                db.query(TranslationJob)
                .filter(TranslationJob.id == job_id, TranslationJob.status != "cancelled")
                .update({"checkpoint_data": cp_data}, synchronize_session=False)
            )
            db.commit()
            if updated == 0:
                raise JobCancelledError("Translation stopped by user.")

    try:
        cp_root = existing_checkpoint if isinstance(existing_checkpoint, dict) else {}
        doc_mode_req = str(comic_options.get("document_mode") or "auto").strip().lower()
        is_pdf = Path(file_path).suffix.lower() == ".pdf"

        if is_pdf and doc_mode_req in {"auto", "comic"}:
            from app.services.comic.document_classifier import classify_document
            from app.services.comic.comic_pipeline import ComicTranslationPipeline

            classification = classify_document(
                file_path=file_path,
                original_filename=original_filename,
                requested_mode=doc_mode_req,
                requested_genre=document_type,
                detected_source_lang=source_lang,
            )
            if doc_mode_req == "comic" or classification.is_comic:
                _update_progress(8, "analyzing", f"Activated Comic/Manga Engine ({classification.document_type})")
                comic_pipe = ComicTranslationPipeline()
                comic_result = comic_pipe.process_document(
                    job_id=job_id,
                    file_path=file_path,
                    original_filename=original_filename,
                    classification=classification,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    tone=tone,
                    audience=audience,
                    include_explanations=include_explanations,
                    summarize=summarize,
                    custom_instructions=custom_instructions,
                    comic_options=comic_options,
                    progress_cb=_update_progress,
                    checkpoint_data=cp_root,
                    checkpoint_cb=_save_checkpoint,
                    cancel_cb=lambda: _ensure_not_cancelled(force=True),
                )
                outputs = comic_result["output_files"]
                pages_count = int((comic_result.get("comic_summary") or {}).get("total_pages") or 1)
                _write_chat_index(job_id, pages_count, comic_result)

                translated_text = comic_result.get("translated_text", "")
                inline_limit = settings.MAX_INLINE_RESULT_CHARS
                inline_translated = (
                    translated_text
                    if len(translated_text) <= inline_limit
                    else translated_text[:inline_limit]
                    + "\n\n[...Preview truncated. Download PDF / DOCX / TXT for complete translated content.]"
                )
                result_payload = {
                    "job_id": job_id,
                    "filename": original_filename,
                    "source_lang": comic_result["source_lang"],
                    "source_lang_name": comic_result["source_lang_name"],
                    "target_lang": comic_result["target_lang"],
                    "target_lang_name": comic_result["target_lang_name"],
                    "pages": pages_count,
                    "original_text_length": sum(len(s.get("text", "")) for s in comic_result.get("segments", [])),
                    "translated_text_length": len(translated_text),
                    "summary": comic_result.get("summary"),
                    "translated_text": inline_translated,
                    "translated_text_truncated": len(translated_text) > inline_limit,
                    "segments_preview": comic_result.get("segments", [])[:60],
                    "output_file": outputs["pdf"],
                    "output_files": outputs,
                    "comic_summary": comic_result.get("comic_summary"),
                }

                with SessionLocal() as db:
                    j = db.query(TranslationJob).filter(TranslationJob.id == job_id).first()
                    d = db.query(UploadedDocument).filter(UploadedDocument.id == j.document_id).first() if j else None
                    if d:
                        d.page_count = pages_count
                        d.detected_language = comic_result["source_lang"]
                    if j:
                        j.status = "completed"
                        j.progress = 100
                        j.current_step = "Translation completed"
                        j.source_lang = comic_result["source_lang"]
                        j.target_lang = comic_result["target_lang"]
                        j.context_profile = comic_result.get("context_profile")
                        j.glossary = comic_result.get("glossary")
                        j.checkpoint_data = None
                        j.usage_stats = comic_result.get("usage_stats")
                        j.result = result_payload
                        j.output_pdf = outputs["pdf"]
                        j.output_docx = outputs["docx"]
                        j.output_txt = outputs["txt"]
                        j.completed_at = _utcnow()
                        db.commit()
                return {"status": "completed", "job_id": job_id}

        from app.services.cache_manager import compute_file_sha256, get_cache_manager

        cache_mgr = get_cache_manager()
        doc_sha256 = compute_file_sha256(file_path)
        ocr_mode_key = str(comic_options.get("ocr_mode") or doc_mode_req or "auto")
        ext_cache_key = cache_mgr.build_extraction_key(doc_sha256, ocr_mode_key)

        if cp_root.get("extracted_cache"):
            extracted = cp_root["extracted_cache"]
            _update_progress(14, "processing", "Resuming from saved OCR/text extraction")
        else:
            cached_ext = cache_mgr.get(user_id, "extraction", ext_cache_key)
            if isinstance(cached_ext, dict) and cached_ext.get("segments"):
                extracted = cached_ext
                _update_progress(14, "processing", "Loaded cached OCR/text extraction cleanly")
            else:
                extracted = extract_document(
                    file_path,
                    source_lang=source_lang,
                    progress_cb=_update_progress,
                    ocr_resume=cp_root.get("ocr_resume"),
                    ocr_checkpoint_cb=lambda r: _save_checkpoint({**cp_root, "ocr_resume": r}),
                )
                if extracted.get("segments") and int(extracted.get("pages") or 1) <= 1500:
                    cache_mgr.set(user_id, "extraction", ext_cache_key, extracted)
            if extracted.get("ocr_pages"):
                _save_checkpoint({"extracted_cache": extracted})

        _extracted_ref = extracted if extracted.get("ocr_pages") else None

        def _save_pipeline_checkpoint(cp_data: dict[str, Any]) -> None:
            payload = {**cp_data, "extracted_cache": _extracted_ref} if _extracted_ref else cp_data
            _save_checkpoint(payload)

        def _save_telemetry(tel: dict[str, Any]) -> None:
            try:
                with SessionLocal() as db:
                    j_row = db.query(TranslationJob).filter(TranslationJob.id == job_id).first()
                    if j_row and j_row.status not in {"cancelled", "completed"}:
                        stats = dict(j_row.usage_stats or {})
                        stats["live_telemetry"] = tel
                        j_row.usage_stats = stats
                        db.commit()
            except Exception:
                pass

        pipeline = ContextualTranslationPipeline()
        pipeline_result = pipeline.process_document(
            extracted=extracted,
            source_lang=source_lang,
            target_lang=target_lang,
            document_type=document_type,
            tone=tone,
            audience=audience,
            include_explanations=include_explanations,
            summarize=summarize,
            custom_instructions=custom_instructions,
            progress_cb=_update_progress,
            checkpoint_data=cp_root,
            checkpoint_cb=_save_pipeline_checkpoint,
            cancel_cb=lambda: _ensure_not_cancelled(force=True),
            user_id=user_id,
            doc_sha256=doc_sha256,
            translation_style=translation_style,
            telemetry_cb=_save_telemetry,
        )

        _ensure_not_cancelled(force=True)
        _update_progress(92, "generating_output", "Generating translated PDF, DOCX, and TXT files")
        outputs = generate_outputs(
            job_id=job_id,
            source_path=file_path,
            original_filename=original_filename,
            pipeline_result=pipeline_result,
            output_mode=output_mode,
            include_explanations=include_explanations,
            progress_cb=_update_progress,
            cancel_cb=lambda: _ensure_not_cancelled(force=False),
        )
        _ensure_not_cancelled(force=True)
        _write_chat_index(job_id, extracted.get("pages", 1), pipeline_result)

        full_original_len = len(extracted.get("text", ""))
        translated_text = pipeline_result.get("translated_text", "")
        inline_limit = settings.MAX_INLINE_RESULT_CHARS
        inline_translated_text = (
            translated_text
            if len(translated_text) <= inline_limit
            else translated_text[:inline_limit]
            + "\n\n[...Preview truncated for large document. Full translated content is saved in your downloaded PDF / DOCX / TXT files.]"
        )
        preview_segments = pipeline_result.get("segments", [])[:60]

        result_payload = {
            "job_id": job_id,
            "filename": original_filename,
            "source_lang": pipeline_result["source_lang"],
            "source_lang_name": pipeline_result["source_lang_name"],
            "target_lang": pipeline_result["target_lang"],
            "target_lang_name": pipeline_result["target_lang_name"],
            "pages": extracted.get("pages", 1),
            "original_text_length": full_original_len,
            "translated_text_length": len(translated_text),
            "summary": pipeline_result.get("summary"),
            "agent_summary": pipeline_result.get("agent_summary"),
            "translated_text": inline_translated_text,
            "translated_text_truncated": len(translated_text) > inline_limit,
            "segments_preview": preview_segments,
            "output_file": outputs["pdf"],
            "output_files": outputs,
        }

        with SessionLocal() as db:
            j = db.query(TranslationJob).filter(TranslationJob.id == job_id).first()
            d = db.query(UploadedDocument).filter(UploadedDocument.id == j.document_id).first() if j else None
            if d:
                d.page_count = extracted.get("pages", 1)
                d.detected_language = pipeline_result["source_lang"]
            if j:
                j.status = "completed"
                j.progress = 100
                j.current_step = "Translation completed"
                j.source_lang = pipeline_result["source_lang"]
                j.target_lang = pipeline_result["target_lang"]
                j.context_profile = pipeline_result.get("context_profile")
                j.glossary = pipeline_result.get("glossary")
                failed_batches_list = pipeline_result.get("failed_batches") or []
                if failed_batches_list:
                    j.checkpoint_data = {
                        "context_profile": pipeline_result.get("context_profile"),
                        "failed_batches": failed_batches_list,
                        "translated_by_id": {
                            s["segment_id"]: {
                                "text": s.get("text", ""),
                                "translated_text": s.get("translated_text", ""),
                                "explanation": s.get("explanation"),
                                "translation_status": s.get("translation_status", "completed"),
                            }
                            for s in pipeline_result.get("segments", [])
                        },
                    }
                else:
                    j.checkpoint_data = None
                j.usage_stats = pipeline_result.get("usage_stats")
                j.result = result_payload
                j.output_pdf = outputs["pdf"]
                j.output_docx = outputs["docx"]
                j.output_txt = outputs["txt"]
                j.completed_at = _utcnow()
                db.commit()

        return {"status": "completed", "job_id": job_id}

    except JobCancelledError:
        logger.info("Translation job %s cancelled by user", job_id)
        with SessionLocal() as db:
            j = db.query(TranslationJob).filter(TranslationJob.id == job_id).first()
            if j and j.status != "completed":
                j.status = "cancelled"
                j.current_step = "Stopped by user"
                j.error = "Translation stopped by user."
                j.completed_at = _utcnow()
                db.commit()
        return {"status": "cancelled", "job_id": job_id}

    except Exception as exc:
        logger.exception("Translation job %s failed", job_id)
        with SessionLocal() as db:
            j = db.query(TranslationJob).filter(TranslationJob.id == job_id).first()
            if j:
                j.status = "failed"
                j.current_step = "Failed"
                j.error = str(exc)
                j.completed_at = _utcnow()
                db.commit()
        return {"status": "failed", "job_id": job_id, "error": str(exc)}
