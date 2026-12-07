"""Database-backed translation job executor shared by FastAPI BackgroundTasks and Celery."""
from __future__ import annotations

import logging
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


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def execute_translation_job(job_id: str) -> dict[str, Any]:
    """Run extraction, context-aware translation, refinement, and output generation."""
    with SessionLocal() as db:
        job = db.query(TranslationJob).filter(TranslationJob.id == job_id).first()
        if not job:
            raise ValueError(f"TranslationJob {job_id} not found")

        if job.status == "completed":
            return {"status": "completed", "job_id": job_id}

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
        source_lang = job.source_lang
        target_lang = job.target_lang
        document_type = job.document_type
        tone = job.tone
        audience = job.audience
        output_mode = job.output_mode
        include_explanations = job.include_explanations
        summarize = job.summarize
        custom_instructions = job.custom_instructions
        existing_checkpoint = job.checkpoint_data

        job.status = "processing"
        job.progress = 5
        job.current_step = "Extracting text and layout from document"
        db.commit()

    last_progress = {"pct": -1, "status": "", "step": ""}

    def _update_progress(pct: int, status: str, step: str) -> None:
        if pct == last_progress["pct"] and status == last_progress["status"] and step == last_progress["step"]:
            return
        last_progress["pct"] = pct
        last_progress["status"] = status
        last_progress["step"] = step
        with SessionLocal() as db:
            db.query(TranslationJob).filter(TranslationJob.id == job_id).update(
                {"progress": pct, "status": status, "current_step": step},
                synchronize_session=False,
            )
            db.commit()

    def _save_checkpoint(cp_data: dict[str, Any]) -> None:
        with SessionLocal() as db:
            db.query(TranslationJob).filter(TranslationJob.id == job_id).update(
                {"checkpoint_data": cp_data},
                synchronize_session=False,
            )
            db.commit()

    try:
        cp_root = existing_checkpoint if isinstance(existing_checkpoint, dict) else {}
        if cp_root.get("extracted_cache"):
            extracted = cp_root["extracted_cache"]
            _update_progress(14, "processing", "Resuming from saved OCR/text extraction")
        else:
            extracted = extract_document(
                file_path,
                source_lang=source_lang,
                progress_cb=_update_progress,
                ocr_resume=cp_root.get("ocr_resume"),
                ocr_checkpoint_cb=lambda r: _save_checkpoint({**cp_root, "ocr_resume": r}),
            )
            if extracted.get("ocr_pages"):
                _save_checkpoint({"extracted_cache": extracted})

        _extracted_ref = extracted if extracted.get("ocr_pages") else None

        def _save_pipeline_checkpoint(cp_data: dict[str, Any]) -> None:
            payload = {**cp_data, "extracted_cache": _extracted_ref} if _extracted_ref else cp_data
            _save_checkpoint(payload)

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
        )

        _update_progress(92, "generating_output", "Generating translated PDF, DOCX, and TXT files")
        outputs = generate_outputs(
            job_id=job_id,
            source_path=file_path,
            original_filename=original_filename,
            pipeline_result=pipeline_result,
            output_mode=output_mode,
            include_explanations=include_explanations,
        )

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
                j.checkpoint_data = None
                j.usage_stats = pipeline_result.get("usage_stats")
                j.result = result_payload
                j.output_pdf = outputs["pdf"]
                j.output_docx = outputs["docx"]
                j.output_txt = outputs["txt"]
                j.completed_at = _utcnow()
                db.commit()

        return {"status": "completed", "job_id": job_id}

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
