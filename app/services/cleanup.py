"""Retention cleanup for expired uploaded documents and generated outputs."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.db.database import SessionLocal
from app.db.models import TranslationJob, UploadedDocument

logger = logging.getLogger(__name__)


def cleanup_expired_artifacts(retention_hours: int | None = None) -> dict[str, Any]:
    """
    Delete expired completed/failed jobs and orphaned files older than retention_hours.
    Active jobs ('pending', 'processing', 'analyzing', 'translating', 'refining', 'generating_output')
    are never touched.
    """
    hours = settings.FILE_RETENTION_HOURS if retention_hours is None else retention_hours
    cutoff = datetime.now(timezone.utc) - timedelta(hours=max(1, hours))

    removed_files = 0
    removed_jobs = 0
    removed_docs = 0

    with SessionLocal() as db:
        expired_jobs = (
            db.query(TranslationJob)
            .filter(
                TranslationJob.status.in_(["completed", "failed"]),
                TranslationJob.created_at < cutoff,
            )
            .all()
        )
        for job in expired_jobs:
            for fname in (job.output_pdf, job.output_docx, job.output_txt, f"chat_index_{job.id}.json"):
                if fname:
                    p = Path(settings.OUTPUT_DIR) / fname
                    if p.exists():
                        try:
                            p.unlink()
                            removed_files += 1
                        except OSError:
                            pass
            db.delete(job)
            removed_jobs += 1
        db.commit()

        expired_docs = (
            db.query(UploadedDocument)
            .filter(
                UploadedDocument.created_at < cutoff,
                ~UploadedDocument.jobs.any(),
            )
            .all()
        )
        for doc in expired_docs:
            p = Path(doc.stored_path)
            if p.exists():
                try:
                    p.unlink()
                    removed_files += 1
                except OSError:
                    pass
            db.delete(doc)
            removed_docs += 1
        db.commit()

    return {
        "retention_hours": hours,
        "removed_jobs": removed_jobs,
        "removed_documents": removed_docs,
        "removed_files": removed_files,
    }
