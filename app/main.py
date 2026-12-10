import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from app.api.routes import router
from app.api.comic_routes import comic_router
from app.core.config import settings
from app.db.database import init_db

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    for w in settings.validate_production_safety():
        logger.warning("SECURITY WARNING: %s", w)
    init_db()
    if not settings.USE_CELERY:
        try:
            from datetime import datetime, timezone
            from app.db.database import SessionLocal
            from app.db.models import TranslationJob

            active_states = (
                "pending",
                "processing",
                "analyzing",
                "translating",
                "refining",
                "generating_output",
            )
            with SessionLocal() as db:
                updated = (
                    db.query(TranslationJob)
                    .filter(TranslationJob.status.in_(active_states))
                    .update(
                        {
                            "status": "failed",
                            "current_step": "Interrupted by server restart",
                            "error": "Interrupted by server restart — click Retry to resume from saved checkpoint.",
                            "completed_at": datetime.now(timezone.utc),
                        },
                        synchronize_session=False,
                    )
                )
                if updated:
                    db.commit()
                    logger.info("Marked %d interrupted background job(s) ready for Retry.", updated)
        except Exception as exc:
            logger.debug("Startup orphan job recovery skipped: %s", exc)
    try:
        from app.services.cleanup import cleanup_expired_artifacts

        cleanup_expired_artifacts()
    except Exception as exc:
        logger.debug("Startup cleanup skipped: %s", exc)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "AI-powered, context-aware multilingual document translation and grammar refinement API. "
        "Understands whole-document genre, characters, tone, and terminology "
        "and produces layout-preserving PDF, DOCX, and TXT documents."
    ),
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

origins = settings.cors_origins_list()
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=(origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1024)
app.include_router(router, prefix="/api/v1")
app.include_router(comic_router, prefix="/api/v1")


@app.get("/", tags=["Health"])
async def root():
    return {
        "message": f"{settings.APP_NAME} is running",
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "ui": "/ui",
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "healthy", "version": settings.APP_VERSION}


@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
async def web_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>AI-DOC Translator UI not found</h1>", status_code=404)
    return FileResponse(
        str(index_file),
        media_type="text/html",
        headers={"Cache-Control": "no-store, max-age=0"},
    )
