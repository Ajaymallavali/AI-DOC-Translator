"""Celery worker for background context-aware document translation jobs."""
from celery import Celery

from app.core.config import settings
from app.db.database import init_db
from app.services.job_runner import execute_translation_job

celery_app = Celery(
    "translate_worker",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_time_limit=3600,
)


@celery_app.task(bind=True, name="workers.translate_worker.translate_task")
def translate_task(self, job_id: str) -> dict:
    """Run DB-backed translation pipeline inside Celery worker."""
    init_db()
    return execute_translation_job(job_id)
