"""FastAPI routes for authentication, document upload, context-aware translation, and downloads."""
from __future__ import annotations

import asyncio
from datetime import timedelta
import json
import re
import secrets
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlencode
from uuid import UUID, uuid4

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy.orm import Session, load_only

from app.core.config import settings
from app.core.rate_limit import rate_limit_dependency
from app.core.security import (
    create_access_token,
    create_refresh_token,
    hash_password,
    verify_password,
    verify_refresh_token,
    verify_token,
)
from app.db.database import SessionLocal, get_db
from app.db.models import TranslationJob, UploadedDocument, User
from app.models.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    AuthConfigResponse,
    CorrectionFeedbackRequest,
    DetectLanguageRequest,
    DocumentAnalysisResponse,
    DocumentChatRequest,
    DocumentChatResponse,
    DocumentListItem,
    GoogleAuthRequest,
    JobListItem,
    JobResponse,
    JobStatusResponse,
    LanguagesResponse,
    RefreshTokenRequest,
    SupportedLanguage,
    Token,
    TranslateRequest,
    UserCreate,
    UserResponse,
)
from app.services.agent_engine import DocumentAIAgent
from app.services.cleanup import cleanup_expired_artifacts
from app.services.contextual_pipeline import ContextualTranslationPipeline
from app.services.document_router import route_document
from app.services.extractor import extract_document
from app.services.google_auth import (
    GOOGLE_AUTH_URL,
    GoogleAuthError,
    exchange_google_auth_code,
    resolve_or_create_google_user,
    verify_google_id_token,
)
from app.services.job_runner import execute_translation_job
from app.services.languages import (
    detect_language,
    get_language_catalog,
    get_language_name,
    get_unified_language_registry,
    validate_language_pair,
)
from app.services.translator import FreeTranslatorFallback, TranslationService

router = APIRouter()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token")

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
ALLOWED_OUTPUT_FORMATS = {"pdf", "docx", "txt"}


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "document").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned[:150] or "document"


def _validate_file_magic(contents: bytes, ext: str) -> bool:
    if not contents:
        return False
    if ext == ".pdf":
        return contents.lstrip()[:5] == b"%PDF-"
    if ext == ".docx":
        return contents[:2] == b"PK"
    return False


def _dispatch_translation_job(job_id: str, background_tasks: BackgroundTasks) -> str:
    if settings.USE_CELERY:
        try:
            from workers.translate_worker import translate_task

            translate_task.delay(job_id)
            return "celery"
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Failed to enqueue translation job to Celery worker: {exc}",
            )
    background_tasks.add_task(execute_translation_job, job_id)
    return "background_tasks"


# --- Auth Dependencies & Endpoints ---

async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    payload = verify_token(token)
    if payload is None or not payload.get("sub") or payload.get("type") == "refresh":
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    user = db.query(User).filter(User.username == payload["sub"]).first()
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User account not found or inactive")
    return user


_auth_rate_limit = rate_limit_dependency("auth", lambda: settings.RATE_LIMIT_AUTH_PER_MIN)
_refresh_rate_limit = rate_limit_dependency("auth_refresh", lambda: max(30, settings.RATE_LIMIT_AUTH_PER_MIN))
_upload_rate_limit = rate_limit_dependency("upload", lambda: settings.RATE_LIMIT_UPLOAD_PER_MIN)
_translate_rate_limit = rate_limit_dependency("translate", lambda: settings.RATE_LIMIT_TRANSLATE_PER_MIN)


def _user_to_response(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        full_name=getattr(user, "full_name", None),
        avatar_url=getattr(user, "avatar_url", None),
        auth_provider=getattr(user, "auth_provider", "local") or "local",
        is_active=user.is_active,
        created_at=user.created_at,
    )


def _issue_user_token(user: User, auth_method: str = "password") -> Token:
    claims = {"sub": user.username, "uid": user.id, "auth": auth_method}
    access_token = create_access_token(data=claims)
    refresh_token = create_refresh_token(data=claims)
    return Token(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


@router.post(
    "/auth/register",
    response_model=UserResponse,
    status_code=201,
    tags=["Authentication"],
    dependencies=[Depends(_auth_rate_limit)],
)
async def register(payload: UserCreate, db: Session = Depends(get_db)):
    """Register a new user account."""
    clean_username = payload.username.strip()
    if len(clean_username) < 3:
        raise HTTPException(status_code=422, detail="Username must be at least 3 characters.")

    existing = db.query(User).filter(User.username == clean_username).first()
    if existing:
        raise HTTPException(status_code=409, detail="Username already exists")

    user = User(
        username=clean_username,
        email=payload.email.strip().lower() if payload.email else None,
        auth_provider="local",
        hashed_password=hash_password(payload.password),
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return _user_to_response(user)


@router.post(
    "/auth/token",
    response_model=Token,
    tags=["Authentication"],
    dependencies=[Depends(_auth_rate_limit)],
)
async def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    """Authenticate with OAuth2 form data and receive a JWT access token."""
    user = db.query(User).filter(User.username == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    return _issue_user_token(user, auth_method="password")


@router.post(
    "/auth/refresh",
    response_model=Token,
    tags=["Authentication"],
    dependencies=[Depends(_refresh_rate_limit)],
)
async def refresh_session(
    request: Request,
    payload: Optional[RefreshTokenRequest] = None,
    db: Session = Depends(get_db),
):
    """Exchange a valid refresh token (or active Bearer token) for a fresh token pair."""
    token_data = None
    if payload and payload.refresh_token:
        token_data = verify_refresh_token(payload.refresh_token)
    else:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            bearer = auth_header[7:].strip()
            candidate = verify_token(bearer)
            if candidate and candidate.get("type") != "refresh":
                token_data = candidate

    if token_data is None or not token_data.get("sub"):
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")

    user = db.query(User).filter(User.username == token_data["sub"]).first()
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User account not found or inactive")

    auth_method = str(token_data.get("auth") or "password")
    return _issue_user_token(user, auth_method=auth_method)


@router.get("/auth/config", response_model=AuthConfigResponse, tags=["Authentication"])
async def auth_config():
    """Return public authentication capabilities for the login UI without leaking secrets."""
    google_enabled = settings.has_google_client_id()
    return AuthConfigResponse(
        google_enabled=google_enabled,
        google_client_id=settings.GOOGLE_CLIENT_ID.strip() if google_enabled else None,
        google_redirect_enabled=google_enabled and settings.has_google_oauth_secret(),
        demo_admin_enabled=settings.DEMO_ADMIN_ENABLED,
    )


@router.post(
    "/auth/google",
    response_model=Token,
    tags=["Authentication"],
    dependencies=[Depends(_auth_rate_limit)],
)
async def login_with_google(
    payload: GoogleAuthRequest,
    db: Session = Depends(get_db),
):
    """Verify a Google Identity Services ID token and return an application JWT."""
    if not settings.has_google_client_id():
        raise HTTPException(
            status_code=503,
            detail="Google Sign-In is not configured on this server. Set GOOGLE_CLIENT_ID in .env.",
        )

    client_id = settings.GOOGLE_CLIENT_ID.strip()
    try:
        profile = await asyncio.to_thread(verify_google_id_token, payload.credential, client_id)
        user = resolve_or_create_google_user(db, profile)
    except GoogleAuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return _issue_user_token(user, auth_method="google")


@router.get(
    "/auth/google/login",
    tags=["Authentication"],
    dependencies=[Depends(_auth_rate_limit)],
)
async def google_oauth_login(request: Request):
    """Start server-side Google OAuth 2.0 Authorization Code login flow."""
    if not (settings.has_google_client_id() and settings.has_google_oauth_secret()):
        raise HTTPException(
            status_code=503,
            detail=(
                "Google OAuth redirect login requires both GOOGLE_CLIENT_ID "
                "and GOOGLE_CLIENT_SECRET in .env."
            ),
        )

    redirect_uri = (
        settings.GOOGLE_REDIRECT_URI.strip()
        if settings.GOOGLE_REDIRECT_URI.strip()
        else str(request.url_for("google_oauth_callback"))
    )
    state = create_access_token(
        {
            "purpose": "google_oauth_state",
            "redirect_uri": redirect_uri,
            "nonce": secrets.token_urlsafe(16),
        },
        expires_delta=timedelta(minutes=10),
    )
    params = urlencode(
        {
            "client_id": settings.GOOGLE_CLIENT_ID.strip(),
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "prompt": "select_account",
        }
    )
    return RedirectResponse(url=f"{GOOGLE_AUTH_URL}?{params}", status_code=302)


@router.get(
    "/auth/google/callback",
    name="google_oauth_callback",
    tags=["Authentication"],
    dependencies=[Depends(_auth_rate_limit)],
)
async def google_oauth_callback(
    code: Optional[str] = Query(default=None),
    state: Optional[str] = Query(default=None),
    error: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Handle Google OAuth 2.0 callback, mint a JWT, and redirect back to /ui."""
    if error:
        return RedirectResponse(
            url=f"/ui#google_error={quote(f'Google sign-in cancelled or denied: {error}')}",
            status_code=302,
        )
    if not code or not state:
        return RedirectResponse(
            url=f"/ui#google_error={quote('Missing Google OAuth authorization code or state.')}",
            status_code=302,
        )

    state_payload = verify_token(state)
    if not state_payload or state_payload.get("purpose") != "google_oauth_state":
        return RedirectResponse(
            url=f"/ui#google_error={quote('Invalid or expired Google OAuth state. Please try again.')}",
            status_code=302,
        )

    if not (settings.has_google_client_id() and settings.has_google_oauth_secret()):
        return RedirectResponse(
            url=f"/ui#google_error={quote('Google OAuth is not configured on this server.')}",
            status_code=302,
        )

    client_id = settings.GOOGLE_CLIENT_ID.strip()
    client_secret = settings.GOOGLE_CLIENT_SECRET.strip()
    redirect_uri = str(state_payload.get("redirect_uri") or "")
    try:
        id_token = await exchange_google_auth_code(
            code=code,
            redirect_uri=redirect_uri,
            client_id=client_id,
            client_secret=client_secret,
        )
        profile = await asyncio.to_thread(verify_google_id_token, id_token, client_id)
        user = resolve_or_create_google_user(db, profile)
        issued = _issue_user_token(user, auth_method="google")
        fragment = f"google_token={quote(issued.access_token)}"
        if issued.refresh_token:
            fragment += f"&google_refresh_token={quote(issued.refresh_token)}"
        return RedirectResponse(url=f"/ui#{fragment}", status_code=302)
    except GoogleAuthError as exc:
        return RedirectResponse(
            url=f"/ui#google_error={quote(exc.message)}",
            status_code=302,
        )


@router.get("/auth/me", response_model=UserResponse, tags=["Authentication"])
async def me(current_user: User = Depends(get_current_user)):
    """Return the authenticated user's profile."""
    return _user_to_response(current_user)


# --- System & Language Endpoints ---

_SYSTEM_STATUS_CACHE: dict[str, object] = {"expires_at": 0.0, "payload": None}


@router.get("/system/status", tags=["System"])
async def system_status():
    """Report active AI provider, zero-key engines, OCR readiness, and queue mode without leaking secrets."""
    now = time.monotonic()
    cached = _SYSTEM_STATUS_CACHE.get("payload")
    if cached is not None and now < float(_SYSTEM_STATUS_CACHE.get("expires_at") or 0.0):
        return cached

    def _compute_status() -> dict:
        provider = settings.active_llm_provider()
        model_map = {
            "gemini": settings.GEMINI_MODEL,
            "ollama": settings.OLLAMA_MODEL,
            "openai": settings.OPENAI_MODEL,
            "anthropic": settings.ANTHROPIC_MODEL,
        }
        model = model_map.get(provider) if provider else None
        ocr_binary_ready = False
        if settings.OCR_ENABLED:
            try:
                import pytesseract

                if settings.TESSERACT_CMD:
                    pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD
                pytesseract.get_tesseract_version()
                ocr_binary_ready = True
            except Exception:
                ocr_binary_ready = False

        nllb = TranslationService()
        free_tr = FreeTranslatorFallback()
        if provider:
            engine_mode = f"llm:{provider}"
        elif nllb.is_available:
            engine_mode = "local-nllb"
        elif free_tr.is_available:
            engine_mode = "zero-key-multilingual"
        else:
            engine_mode = "none"

        return {
            "llm_configured": provider is not None,
            "llm_provider": provider or "none",
            "llm_model": model,
            "local_nllb_available": nllb.is_available,
            "free_translator_available": free_tr.is_available,
            "engine_mode": engine_mode,
            "ocr_enabled": settings.OCR_ENABLED,
            "ocr_binary_ready": ocr_binary_ready,
            "google_auth_enabled": settings.has_google_client_id(),
            "use_celery": settings.USE_CELERY,
            "max_document_pages": settings.MAX_DOCUMENT_PAGES,
            "max_file_size_mb": settings.MAX_FILE_SIZE_MB,
            "max_document_chars": settings.MAX_DOCUMENT_CHARS,
        }

    payload = await asyncio.to_thread(_compute_status)
    _SYSTEM_STATUS_CACHE["payload"] = payload
    _SYSTEM_STATUS_CACHE["expires_at"] = now + 30.0
    return payload


@router.get("/languages", response_model=LanguagesResponse, tags=["Translation"])
async def list_languages(q: Optional[str] = Query(None, description="Filter languages by name or code")):
    """List dynamically discovered multilingual translation languages with real OCR/translation/rendering capabilities."""
    registry = get_unified_language_registry()
    catalog = registry.get("languages", [])
    if q:
        needle = q.strip().lower()
        catalog = [
            item
            for item in catalog
            if needle in item["name"].lower()
            or needle in item["code"].lower()
            or needle in item["region"].lower()
            or needle in str(item.get("native_name") or "").lower()
            or needle in str(item.get("iso_code") or "").lower()
        ]
    items = [SupportedLanguage(**item) for item in catalog]
    return LanguagesResponse(
        total=len(items),
        active_translation_engine=registry.get("active_translation_engine"),
        active_ocr_engines=registry.get("active_ocr_engines", []),
        languages=items,
    )


@router.post("/detect-language", tags=["Translation"])
async def detect_text_language(payload: DetectLanguageRequest):
    """Detect the language of a text snippet."""
    code = detect_language(payload.text)
    return {"code": code, "name": get_language_name(code)}


@router.get("/languages/validate", tags=["Translation"])
async def validate_languages_endpoint(
    source_lang: str = Query("auto"),
    target_lang: str = Query(...),
    document_type: str = Query("standard"),
):
    """Verify live provider OCR, translation, and font rendering support for a language pair."""
    return validate_language_pair(source_lang, target_lang, document_type=document_type)


# --- Document & Translation Endpoints ---

@router.post(
    "/upload",
    response_model=JobResponse,
    tags=["Documents"],
    dependencies=[Depends(_upload_rate_limit)],
)
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Upload and validate a PDF or DOCX document for translation."""
    safe_name = _sanitize_filename(file.filename or "document.pdf")
    ext = Path(safe_name).suffix.lower()

    if ext == ".doc":
        raise HTTPException(
            status_code=400,
            detail="Legacy binary .doc files are not supported. Please convert to .docx or .pdf first.",
        )

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_id = str(uuid4())
    dest_path = upload_dir / f"{file_id}_{safe_name}"

    total_bytes = 0
    first_chunk = b""
    chunk_size = 1024 * 1024  # 1 MB streaming chunks to prevent memory spikes on large PDFs
    try:
        with dest_path.open("wb") as out_fp:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                if total_bytes == 0:
                    first_chunk = chunk[:32]
                    if not _validate_file_magic(first_chunk, ext):
                        raise HTTPException(
                            status_code=400,
                            detail=f"File content does not match expected {ext} format.",
                        )
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large. Max allowed: {settings.MAX_FILE_SIZE_MB}MB",
                    )
                out_fp.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    except HTTPException:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise

    doc_record = UploadedDocument(
        id=file_id,
        user_id=current_user.id,
        original_filename=safe_name,
        stored_path=str(dest_path),
        file_ext=ext,
        file_size_bytes=total_bytes,
    )
    db.add(doc_record)
    db.commit()

    return JobResponse(
        job_id=UUID(file_id),
        status="uploaded",
        message=f"File '{safe_name}' uploaded successfully.",
    )


@router.post(
    "/translate",
    response_model=JobResponse,
    tags=["Translation"],
    dependencies=[Depends(_translate_rate_limit)],
)
async def translate_document(
    request: TranslateRequest,
    background_tasks: BackgroundTasks,
    file_id: UUID = Query(..., description="Document ID returned by /upload"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Start a context-aware document translation job."""
    doc = (
        db.query(UploadedDocument)
        .filter(UploadedDocument.id == str(file_id))
        .first()
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Uploaded file not found")
    if doc.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this document")

    if request.output_mode not in {"preserve_layout", "clean", "both"}:
        raise HTTPException(status_code=400, detail="output_mode must be 'preserve_layout', 'clean', or 'both'")

    comic_opts = {
        "document_mode": request.document_mode,
        "reading_direction": request.reading_direction,
        "ocr_mode": request.ocr_mode,
        "translation_style": request.translation_style,
        "preserve_names": request.preserve_names,
        "sfx_mode": request.sfx_mode,
        "export_mode": request.export_mode,
    }
    job_id, dispatched_via = _create_and_dispatch_translation_job(
        db=db,
        background_tasks=background_tasks,
        user_id=current_user.id,
        document_id=doc.id,
        source_lang=request.source_lang,
        target_lang=request.target_lang,
        document_type=request.document_type,
        tone=request.tone,
        audience=request.audience,
        output_mode=request.output_mode,
        include_explanations=request.include_explanations,
        summarize=request.summarize,
        custom_instructions=request.custom_instructions,
        comic_options=comic_opts,
    )

    return JobResponse(
        job_id=UUID(job_id),
        status="pending",
        message=f"Translation job queued ({dispatched_via}).",
    )


def _create_and_dispatch_translation_job(
    db: Session,
    background_tasks: BackgroundTasks,
    user_id: str,
    document_id: str,
    source_lang: str,
    target_lang: str,
    document_type: str = "auto",
    tone: str = "auto",
    audience: str = "general",
    output_mode: str = "both",
    include_explanations: bool = False,
    summarize: bool = False,
    custom_instructions: str | None = None,
    comic_options: dict | None = None,
) -> tuple[str, str]:
    job_id = str(uuid4())
    job = TranslationJob(
        id=job_id,
        user_id=user_id,
        document_id=document_id,
        status="pending",
        progress=0,
        current_step="Queued for translation",
        source_lang=source_lang,
        target_lang=target_lang,
        document_type=document_type,
        tone=tone,
        audience=audience,
        output_mode=output_mode,
        include_explanations=include_explanations,
        summarize=summarize,
        custom_instructions=(custom_instructions or "").strip() or None,
        comic_options=comic_options,
    )
    db.add(job)
    db.commit()
    dispatched_via = _dispatch_translation_job(job_id, background_tasks)
    return job_id, dispatched_via


@router.post(
    "/agent/run",
    response_model=AgentRunResponse,
    tags=["AI Agent"],
    dependencies=[Depends(_translate_rate_limit)],
)
async def run_ai_agent(
    request: AgentRunRequest,
    background_tasks: BackgroundTasks,
    file_id: UUID = Query(..., description="Document ID returned by /upload"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Execute the crash-proof AI Agent Engine on an uploaded document.
    Supports instant structured multi-language summarization ('summarize_only'),
    full translation + summary ('translate_and_summarize'), or intent planning ('auto').
    """
    doc = db.query(UploadedDocument).filter(UploadedDocument.id == str(file_id)).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Uploaded document not found")
    if doc.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this document")
    if not Path(doc.stored_path).exists():
        raise HTTPException(status_code=404, detail="Document file is missing from disk")
    if request.output_mode not in {"preserve_layout", "clean", "both"}:
        raise HTTPException(status_code=400, detail="output_mode must be 'preserve_layout', 'clean', or 'both'")

    try:
        extracted = await asyncio.to_thread(extract_document, doc.stored_path, source_lang=request.source_lang)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not extract readable text: {exc}")

    agent = DocumentAIAgent()
    plan = agent.build_plan(
        extracted=extracted,
        requested_action=request.action,
        source_lang=request.source_lang,
        target_lang=request.target_lang,
        summary_style=request.summary_style,
        document_type=request.document_type,
        tone=request.tone,
        include_explanations=request.include_explanations,
        goal=request.goal,
        custom_instructions=request.custom_instructions,
    )

    doc.page_count = int(extracted.get("pages") or 1)
    doc.detected_language = plan.source_lang
    db.commit()

    if plan.action == "summarize_only":
        try:
            summary_res = await asyncio.to_thread(
                agent.summarize_document,
                extracted=extracted,
                source_lang=plan.source_lang,
                target_lang=plan.target_lang,
                summary_style=plan.summary_style,
                goal=request.goal,
                custom_instructions=plan.custom_instructions,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        combined_trace = [s.to_dict() for s in plan.trace] + list(summary_res.get("trace") or [])
        summary_res["trace"] = combined_trace
        doc.analysis_summary = {
            **(doc.analysis_summary or {}),
            "agent_summary": summary_res,
        }
        db.commit()

        return AgentRunResponse(
            file_id=doc.id,
            filename=doc.original_filename,
            action=plan.action,
            status="completed",
            source_lang=plan.source_lang,
            target_lang=plan.target_lang,
            summary_style=plan.summary_style,
            message=f"AI Agent generated '{plan.summary_style}' summary in {get_language_name(plan.target_lang)}.",
            summary=summary_res,
            trace=combined_trace,
        )

    job_id, dispatched_via = _create_and_dispatch_translation_job(
        db=db,
        background_tasks=background_tasks,
        user_id=current_user.id,
        document_id=doc.id,
        source_lang=plan.source_lang,
        target_lang=plan.target_lang,
        document_type=plan.document_type,
        tone=plan.tone,
        audience=request.audience,
        output_mode=request.output_mode,
        include_explanations=plan.include_explanations,
        summarize=(plan.action == "translate_and_summarize"),
        custom_instructions=plan.custom_instructions,
    )
    return AgentRunResponse(
        file_id=doc.id,
        filename=doc.original_filename,
        action=plan.action,
        status="pending",
        source_lang=plan.source_lang,
        target_lang=plan.target_lang,
        summary_style=plan.summary_style,
        job_id=UUID(job_id),
        message=f"AI Agent queued '{plan.action}' job ({dispatched_via}).",
        trace=[s.to_dict() for s in plan.trace],
    )


def _load_full_translated_txt(job: TranslationJob, job_res: dict) -> str:
    """Read complete translated output text from disk (preferred) or inline job result."""
    if job.output_txt:
        txt_path = Path(settings.OUTPUT_DIR) / job.output_txt
        if txt_path.exists():
            try:
                raw = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
                if raw:
                    return raw
            except OSError:
                pass
    return str(job_res.get("translated_text") or "").strip()


def _extract_cached_job_payload(
    job: TranslationJob,
) -> tuple[dict | None, list[dict] | None, dict | None, dict | None, dict | None]:
    """
    Reuse stored extraction, context profile, summary, and full translated text/segments
    from a job (chat_index sidecar, checkpoint_data, or output_txt) without re-running OCR.
    """
    cp = dict(job.context_profile) if isinstance(job.context_profile, dict) else None
    if isinstance(job.glossary, dict) and job.glossary:
        cp = {**(cp or {}), "glossary": {**((cp or {}).get("glossary") or {}), **job.glossary}}

    job_res = job.result if isinstance(job.result, dict) else {}
    checkpoint = job.checkpoint_data if isinstance(job.checkpoint_data, dict) else {}
    cached_summary = job_res.get("agent_summary") or job_res.get("summary") or None
    total_pages = int(job_res.get("pages") or 1)

    translation_meta = {
        "job_id": str(job.id),
        "status": job.status,
        "source_lang": job.source_lang,
        "target_lang": job.target_lang,
        "source_lang_name": job_res.get("source_lang_name"),
        "target_lang_name": job_res.get("target_lang_name"),
    }

    # 1. Preferred: compact full bilingual segment sidecar written at job completion
    sidecar_path = Path(settings.OUTPUT_DIR) / f"chat_index_{job.id}.json"
    if sidecar_path.exists():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            segs = sidecar.get("segments") or []
            if segs:
                pages_n = int(sidecar.get("pages") or total_pages or 1)
                extracted = {
                    "text": "\n".join((s.get("translated_text") or s.get("text") or "") for s in segs),
                    "pages": pages_n,
                    "segments": [
                        {
                            "segment_id": str(s.get("segment_id") or f"seg_{i+1}"),
                            "page_number": int(s.get("page_number") or 1),
                            "text": str(s.get("text") or s.get("translated_text") or ""),
                        }
                        for i, s in enumerate(segs)
                    ],
                    "method": "translated_chat_index",
                    "ocr_pages": [],
                    "warnings": [],
                }
                return extracted, list(segs), cp, cached_summary, translation_meta
        except Exception:
            pass

    # 2. In-flight or failed job checkpoint data
    translated_segments: list[dict] | None = None
    translated_by_id = checkpoint.get("translated_by_id")
    if isinstance(translated_by_id, dict) and translated_by_id:
        translated_segments = sorted(
            [seg for seg in translated_by_id.values() if isinstance(seg, dict)],
            key=lambda s: (int(s.get("page_number") or 1), str(s.get("segment_id") or "")),
        )
    elif isinstance(job_res.get("segments_preview"), list) and job_res.get("segments_preview"):
        translated_segments = list(job_res["segments_preview"])

    extracted_cache = checkpoint.get("extracted_cache")
    extracted: dict | None = None
    if isinstance(extracted_cache, dict) and (
        extracted_cache.get("segments") or (extracted_cache.get("text") or "").strip()
    ):
        extracted = {
            "text": extracted_cache.get("text") or "",
            "pages": int(extracted_cache.get("pages") or total_pages or 1),
            "segments": list(extracted_cache.get("segments") or []),
            "method": extracted_cache.get("method") or "cached",
            "ocr_pages": list(extracted_cache.get("ocr_pages") or []),
            "warnings": [],
        }

    # 3. Completed job without sidecar (older runs): reconstruct full corpus from output_txt + preview
    if extracted is None and job.status == "completed":
        full_txt = _load_full_translated_txt(job, job_res)
        if full_txt or translated_segments:
            synth_segs: list[dict] = list(translated_segments or [])
            seen_tr = {
                str(s.get("translated_text") or "").strip()
                for s in synth_segs
                if (s.get("translated_text") or "").strip()
            }
            paras = [
                p.strip()
                for p in re.split(r"\n{2,}", full_txt)
                if p.strip()
                and not p.strip().startswith("=== SUMMARY ===")
                and not p.strip().startswith("[Genre:")
            ]
            # Append any paragraphs beyond segments_preview with estimated page numbers
            extra_paras = [p for p in paras if p not in seen_tr]
            total_p = max(1, total_pages)
            base_page = max((int(s.get("page_number") or 1) for s in synth_segs), default=1)
            for idx, para in enumerate(extra_paras):
                est_page = (
                    min(total_p, base_page + int(((idx + 1) / max(1, len(extra_paras))) * max(0, total_p - base_page)))
                    if total_p > base_page
                    else base_page
                )
                seg_obj = {
                    "segment_id": f"txt_{idx + 1}",
                    "page_number": est_page,
                    "text": para,
                    "translated_text": para,
                }
                synth_segs.append(seg_obj)

            if synth_segs:
                translated_segments = synth_segs
                extracted = {
                    "text": full_txt or "\n".join(s.get("translated_text") or s.get("text") or "" for s in synth_segs),
                    "pages": total_p,
                    "segments": [
                        {
                            "segment_id": str(s.get("segment_id") or f"s_{i+1}"),
                            "page_number": int(s.get("page_number") or 1),
                            "text": str(s.get("text") or s.get("translated_text") or ""),
                        }
                        for i, s in enumerate(synth_segs)
                    ],
                    "method": "completed_output_txt",
                    "ocr_pages": [],
                    "warnings": [],
                }

    return extracted, translated_segments, cp, cached_summary, translation_meta


@router.post(
    "/chat",
    response_model=DocumentChatResponse,
    tags=["AI Chat Assistant"],
    dependencies=[Depends(_translate_rate_limit)],
)
async def chat_with_document(
    request: DocumentChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Answer user doubts, explanations, and summaries grounded in the uploaded PDF/DOCX
    (reusing completed translations, cached OCR extractions, and pre-analysis before running fast OCR).
    """
    doc: UploadedDocument | None = None
    job: TranslationJob | None = None
    translated_segments: list[dict] | None = None
    extracted: dict | None = None
    context_profile: dict | None = None
    cached_summary: dict | None = None
    translation_meta: dict | None = None

    if request.job_id:
        job = db.query(TranslationJob).filter(TranslationJob.id == str(request.job_id)).first()
        if not job:
            raise HTTPException(status_code=404, detail="Translation job not found")
        if job.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="You do not have access to this job")
        doc = db.query(UploadedDocument).filter(UploadedDocument.id == job.document_id).first()

    if doc is None and request.file_id:
        doc = db.query(UploadedDocument).filter(UploadedDocument.id == str(request.file_id)).first()
        if not doc:
            raise HTTPException(status_code=404, detail="Uploaded document not found")
        if doc.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="You do not have access to this document")

    if doc is None:
        user_docs = (
            db.query(UploadedDocument)
            .filter(UploadedDocument.user_id == current_user.id)
            .order_by(UploadedDocument.created_at.desc())
            .limit(20)
            .all()
        )
        if user_docs:
            q_low = request.question.lower()
            # Match named document first if user referenced part of its filename
            for candidate in user_docs:
                stem_tokens = [
                    tok for tok in re.split(r"[^a-z0-9]+", candidate.original_filename.lower())
                    if len(tok) >= 4 and tok not in {"comic", "manga", "document", "file"}
                ]
                if any(tok in q_low for tok in stem_tokens):
                    doc = candidate
                    break
            if doc is None:
                if len(user_docs) >= 2 and re.search(r"\b(previous|earlier|prior)\s+(doc|document|pdf|file)\b", q_low):
                    doc = user_docs[1]
                else:
                    doc = user_docs[0]

    # Look up the richest associated job for this document if job wasn't passed explicitly
    if job is None and doc is not None:
        job = (
            db.query(TranslationJob)
            .filter(
                TranslationJob.document_id == doc.id,
                TranslationJob.user_id == current_user.id,
                TranslationJob.status == "completed",
            )
            .order_by(TranslationJob.completed_at.desc(), TranslationJob.created_at.desc())
            .first()
        )
        if job is None:
            job = (
                db.query(TranslationJob)
                .filter(
                    TranslationJob.document_id == doc.id,
                    TranslationJob.user_id == current_user.id,
                )
                .order_by(TranslationJob.created_at.desc())
                .first()
            )

    if job is not None:
        extracted, translated_segments, context_profile, cached_summary, translation_meta = _extract_cached_job_payload(job)

    analysis_summary = (
        dict(doc.analysis_summary)
        if doc is not None and isinstance(doc.analysis_summary, dict)
        else None
    )
    if cached_summary is None and analysis_summary and isinstance(analysis_summary.get("agent_summary"), dict):
        cached_summary = analysis_summary.get("agent_summary")

    filename: str | None = doc.original_filename if doc else None
    if extracted is None and doc and Path(doc.stored_path).exists():
        try:
            # Fast bounded extraction: full text for text PDFs/DOCX, max 4 OCR pages for uncached scanned PDFs
            extracted = await asyncio.to_thread(
                extract_document,
                doc.stored_path,
                source_lang=doc.detected_language,
                max_ocr_pages=4,
            )
        except Exception:
            extracted = None

    # Build grounded fallback text from translated segments or pre-analysis when raw extraction is empty
    if (extracted is None or not (extracted.get("segments") or (extracted.get("text") or "").strip())):
        fallback_segs: list[dict] = []
        if translated_segments:
            fallback_segs = translated_segments
        elif analysis_summary and isinstance(analysis_summary.get("sample_segments"), list):
            fallback_segs = [
                {"segment_id": f"sample_{i+1}", "page_number": 1, "text": str(txt)}
                for i, txt in enumerate(analysis_summary.get("sample_segments") or [])
                if str(txt).strip()
            ]

        summary_snippet = ""
        if context_profile and context_profile.get("subject_summary"):
            summary_snippet = str(context_profile["subject_summary"])
        elif analysis_summary and analysis_summary.get("subject_summary"):
            summary_snippet = str(analysis_summary["subject_summary"])

        joined_fb = "\n".join(
            s.get("text") or s.get("translated_text") or "" for s in fallback_segs
        ).strip()
        if summary_snippet and summary_snippet not in joined_fb:
            joined_fb = f"{summary_snippet}\n\n{joined_fb}".strip()

        if joined_fb or fallback_segs:
            extracted = {
                "text": joined_fb,
                "pages": int((doc.page_count if doc else None) or (analysis_summary or {}).get("page_count") or 1),
                "segments": fallback_segs,
                "warnings": list((extracted or {}).get("warnings") or []),
            }

    agent = DocumentAIAgent()
    try:
        reply = await asyncio.to_thread(
            agent.answer_question,
            question=request.question,
            extracted=extracted,
            translated_segments=translated_segments,
            target_lang=request.target_lang,
            history=[{"role": t.role, "content": t.content} for t in request.history],
            filename=filename,
            context_profile=context_profile,
            cached_summary=cached_summary,
            analysis_summary=analysis_summary,
            translation_meta=translation_meta,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return DocumentChatResponse(**reply)


@router.get("/documents", response_model=list[DocumentListItem], tags=["Documents"])
async def list_documents(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List uploaded documents belonging to the authenticated user."""
    docs = (
        db.query(UploadedDocument)
        .filter(UploadedDocument.user_id == current_user.id)
        .order_by(UploadedDocument.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [
        DocumentListItem(
            file_id=d.id,
            filename=d.original_filename,
            file_ext=d.file_ext,
            file_size_bytes=d.file_size_bytes,
            page_count=d.page_count,
            detected_language=d.detected_language,
            created_at=d.created_at,
        )
        for d in docs
    ]


@router.post(
    "/documents/{file_id}/analyze",
    response_model=DocumentAnalysisResponse,
    tags=["Documents"],
    dependencies=[Depends(_translate_rate_limit)],
)
async def analyze_uploaded_document(
    file_id: UUID,
    target_lang: str = Query("eng_Latn", description="Intended target language for glossary preview"),
    custom_instructions: Optional[str] = Query(None, max_length=2000),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Extract and run AI pre-analysis (language, genre, tone, entities) before translation."""
    doc = db.query(UploadedDocument).filter(UploadedDocument.id == str(file_id)).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Uploaded document not found")
    if doc.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this document")

    if not Path(doc.stored_path).exists():
        raise HTTPException(status_code=404, detail="Document file is missing from disk")

    try:
        # Preview-extract up to first 6 pages so even 100MB / 1,500-page PDFs analyze in < 1s
        extracted = await asyncio.to_thread(extract_document, doc.stored_path, max_pages=6)
        pipeline = ContextualTranslationPipeline()
        analysis = await asyncio.to_thread(
            pipeline.analyze_document_preview,
            extracted=extracted,
            target_lang=target_lang,
            custom_instructions=custom_instructions,
            filename=doc.original_filename,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Document analysis failed: {exc}")

    doc.page_count = analysis["page_count"]
    doc.detected_language = analysis["detected_language"]
    doc.analysis_summary = analysis
    db.commit()

    return DocumentAnalysisResponse(
        file_id=doc.id,
        filename=doc.original_filename,
        **analysis,
    )


@router.get("/jobs", response_model=list[JobListItem], tags=["Translation"])
async def list_jobs(
    status: Optional[str] = Query(None, description="Optional status filter"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List translation jobs belonging to the authenticated user."""
    q = (
        db.query(TranslationJob, UploadedDocument.original_filename)
        .join(UploadedDocument, TranslationJob.document_id == UploadedDocument.id)
        .filter(TranslationJob.user_id == current_user.id)
    )
    if status:
        q = q.filter(TranslationJob.status == status.strip().lower())

    rows = (
        q.order_by(TranslationJob.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [
        JobListItem(
            job_id=job.id,
            filename=fname,
            status=job.status,
            progress=job.progress,
            source_lang=job.source_lang,
            target_lang=job.target_lang,
            document_type=job.document_type,
            created_at=job.created_at,
            completed_at=job.completed_at,
        )
        for job, fname in rows
    ]


@router.get("/jobs/{job_id}", response_model=JobStatusResponse, tags=["Translation"])
async def get_job_status(
    job_id: UUID,
    include_result: bool = Query(True, description="Set false for lightweight progress polling"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Check persistent status, progress, context profile, and result of a translation job."""
    q = db.query(TranslationJob).filter(TranslationJob.id == str(job_id))
    if not include_result:
        q = q.options(
            load_only(
                TranslationJob.id,
                TranslationJob.user_id,
                TranslationJob.status,
                TranslationJob.progress,
                TranslationJob.current_step,
                TranslationJob.source_lang,
                TranslationJob.target_lang,
                TranslationJob.document_type,
                TranslationJob.include_explanations,
                TranslationJob.output_pdf,
                TranslationJob.output_docx,
                TranslationJob.output_txt,
                TranslationJob.usage_stats,
                TranslationJob.error,
                TranslationJob.created_at,
                TranslationJob.completed_at,
            )
        )
    job = q.first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this job")

    output_files = {
        "pdf": job.output_pdf,
        "docx": job.output_docx,
        "txt": job.output_txt,
    }
    stats = job.usage_stats or {}
    telemetry = stats.get("live_telemetry") if isinstance(stats, dict) else None
    failed_batches_meta = (
        (job.checkpoint_data or {}).get("failed_batches")
        if include_result and isinstance(job.checkpoint_data, dict)
        else None
    )
    return JobStatusResponse(
        job_id=UUID(job.id),
        status=job.status,
        progress=job.progress,
        current_step=job.current_step,
        source_lang=job.source_lang,
        target_lang=job.target_lang,
        document_type=job.document_type,
        include_explanations=job.include_explanations,
        context_profile=job.context_profile if include_result else None,
        output_files=output_files,
        usage_stats=job.usage_stats if include_result else None,
        telemetry=telemetry,
        failed_batches=failed_batches_meta,
        result=job.result if include_result else None,
        error=job.error,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.get("/jobs/{job_id}/events", tags=["Translation"])
async def stream_job_events(
    job_id: UUID,
    token: Optional[str] = Query(None, description="Bearer JWT when connecting via browser EventSource"),
    request: Request = None,
    db: Session = Depends(get_db),
):
    """Server-Sent Events stream emitting live page/batch throughput telemetry."""
    auth_hdr = request.headers.get("authorization", "") if request else ""
    raw_token = (
        auth_hdr[7:].strip()
        if auth_hdr.lower().startswith("bearer ")
        else (token or "").strip()
    )
    if not raw_token:
        raise HTTPException(status_code=401, detail="Authentication token required")
    username = verify_token(raw_token)
    if not username:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    user = db.query(User).filter(User.username == username).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    initial_job = db.query(TranslationJob).filter(TranslationJob.id == str(job_id)).first()
    if not initial_job:
        raise HTTPException(status_code=404, detail="Job not found")
    if initial_job.user_id != user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this job")

    async def _event_generator():
        last_sig = ""
        ticks = 0
        while ticks < 1800:
            with SessionLocal() as poll_db:
                row = (
                    poll_db.query(
                        TranslationJob.status,
                        TranslationJob.progress,
                        TranslationJob.current_step,
                        TranslationJob.usage_stats,
                        TranslationJob.error,
                    )
                    .filter(TranslationJob.id == str(job_id))
                    .first()
                )
            if not row:
                yield f"data: {json.dumps({'status': 'not_found'})}\n\n"
                break
            st, prog, step, ustats, err = row
            tel = (ustats or {}).get("live_telemetry") if isinstance(ustats, dict) else None
            payload = {
                "job_id": str(job_id),
                "status": st,
                "progress": prog,
                "current_step": step,
                "telemetry": tel,
                "failed_batches_count": int((ustats or {}).get("failed_batches_count", 0)) if isinstance(ustats, dict) else 0,
                "warnings": (ustats or {}).get("warnings", []) if isinstance(ustats, dict) else [],
                "error": err,
            }
            sig = json.dumps(payload, sort_keys=True)
            if sig != last_sig:
                last_sig = sig
                yield f"data: {json.dumps(payload)}\n\n"
            if st in {"completed", "failed", "cancelled"}:
                break
            ticks += 1
            await asyncio.sleep(0.8)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/jobs/{job_id}/download", tags=["Translation"])
async def download_translated_document(
    job_id: UUID,
    format: str = Query("pdf", description="Output format: pdf, docx, or txt"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Download the translated PDF, DOCX, or TXT file for a completed job."""
    fmt = format.lower().strip()
    if fmt not in ALLOWED_OUTPUT_FORMATS:
        raise HTTPException(status_code=400, detail="format must be one of: pdf, docx, txt")

    job = db.query(TranslationJob).filter(TranslationJob.id == str(job_id)).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this job")
    if job.status != "completed":
        raise HTTPException(status_code=409, detail=f"Job is not completed yet (status: {job.status})")

    filename_map = {
        "pdf": job.output_pdf,
        "docx": job.output_docx,
        "txt": job.output_txt,
    }
    out_filename = filename_map.get(fmt)
    if not out_filename:
        raise HTTPException(status_code=404, detail=f"No {fmt.upper()} output found for this job")

    file_path = Path(settings.OUTPUT_DIR) / out_filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Output file missing from disk")

    media_types = {
        "pdf": "application/pdf",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "txt": "text/plain; charset=utf-8",
    }
    return FileResponse(
        path=str(file_path),
        media_type=media_types[fmt],
        filename=out_filename,
    )


@router.post("/jobs/{job_id}/cancel", response_model=JobResponse, tags=["Translation"])
async def cancel_translation_job(
    job_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Stop an active translation job cooperatively while keeping saved checkpoints intact."""
    job = db.query(TranslationJob).filter(TranslationJob.id == str(job_id)).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this job")
    if job.status == "completed":
        raise HTTPException(status_code=409, detail="Completed jobs cannot be stopped")
    if job.status in {"failed", "cancelled"}:
        return JobResponse(
            job_id=UUID(job.id),
            status=job.status,
            message=f"Translation job is already {job.status}.",
        )

    from datetime import datetime, timezone

    job.status = "cancelled"
    job.current_step = "Stopped by user"
    job.error = "Translation stopped by user."
    job.completed_at = datetime.now(timezone.utc)
    db.commit()

    return JobResponse(
        job_id=UUID(job.id),
        status="cancelled",
        message="Translation stopped. Saved progress is preserved if you want to retry later.",
    )


@router.post("/jobs/{job_id}/retry", response_model=JobResponse, tags=["Translation"])
async def retry_translation_job(
    job_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Resume a failed or stopped translation job from its last saved batch checkpoint."""
    job = db.query(TranslationJob).filter(TranslationJob.id == str(job_id)).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this job")
    if job.status not in {"failed", "cancelled"}:
        raise HTTPException(
            status_code=409,
            detail=f"Only failed or stopped jobs can be retried (current status: {job.status})",
        )

    job.status = "pending"
    job.error = None
    job.completed_at = None
    job.current_step = "Retrying from saved checkpoint"
    db.commit()

    dispatched_via = _dispatch_translation_job(job.id, background_tasks)

    return JobResponse(
        job_id=UUID(job.id),
        status="pending",
        message=f"Translation job retry queued ({dispatched_via}).",
    )


@router.post("/jobs/{job_id}/retry-failed-batches", response_model=JobResponse, tags=["Translation"])
async def retry_failed_batches(
    job_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retry ONLY failed batches saved in checkpoint while preserving completed segments."""
    job = db.query(TranslationJob).filter(TranslationJob.id == str(job_id)).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this job")
    cp = job.checkpoint_data or {}
    failed_list = cp.get("failed_batches") if isinstance(cp, dict) else None
    if not cp and job.status == "completed":
        raise HTTPException(status_code=409, detail="No failed batches recorded for this completed job.")

    job.status = "pending"
    job.error = None
    job.completed_at = None
    n_fail = len(failed_list) if isinstance(failed_list, list) else 0
    job.current_step = f"Retrying {n_fail or 'failed'} batch(es) using saved progress"
    db.commit()

    dispatched_via = _dispatch_translation_job(job.id, background_tasks)
    return JobResponse(
        job_id=UUID(job.id),
        status="pending",
        message=f"Failed-batch retry queued ({dispatched_via}).",
    )


@router.post("/jobs/{job_id}/corrections", tags=["Translation Memory"])
async def save_segment_correction(
    job_id: UUID,
    payload: CorrectionFeedbackRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Approve, edit, or reject a translated segment cleanly with explicit consent control."""
    from app.services.translation_memory import get_tm_store

    job = db.query(TranslationJob).filter(TranslationJob.id == str(job_id)).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this job")

    tm = get_tm_store()
    rec = tm.record_correction(
        user_id=current_user.id,
        job_id=str(job_id),
        segment_id=payload.segment_id,
        source_text=payload.source_text,
        original_translation=payload.original_translation,
        corrected_translation=payload.corrected_translation,
        source_lang=payload.source_lang,
        target_lang=payload.target_lang,
        status=payload.status,
        style=payload.style,
        consent_for_improvement=payload.consent_for_improvement,
    )
    return rec


@router.get("/jobs/{job_id}/corrections", tags=["Translation Memory"])
async def list_job_corrections(
    job_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List user-owned translation approvals and edits for a job."""
    from app.services.translation_memory import get_tm_store

    job = db.query(TranslationJob).filter(TranslationJob.id == str(job_id)).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this job")
    return {"corrections": get_tm_store().list_corrections(current_user.id, str(job_id))}


@router.get("/cache/stats", tags=["Cache"])
async def get_user_cache_stats(current_user: User = Depends(get_current_user)):
    """Inspect current user's isolated multi-level cache usage statistics."""
    from app.services.cache_manager import get_cache_manager

    return get_cache_manager().stats(current_user.id)


@router.delete("/cache", tags=["Cache"])
async def clear_user_cache(
    level: Optional[str] = Query(None, description="Optional level: extraction | terminology | translation | document"),
    current_user: User = Depends(get_current_user),
):
    """Clear the authenticated user's isolated translation/extraction cache cleanly."""
    from app.services.cache_manager import get_cache_manager

    removed = get_cache_manager().clear_user_cache(current_user.id, level=level)
    return {"cleared_entries": removed, "level": level or "all"}


@router.delete("/jobs/{job_id}", tags=["Translation"])
async def delete_translation_job(
    job_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a translation job and its generated output files."""
    job = db.query(TranslationJob).filter(TranslationJob.id == str(job_id)).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this job")

    for fname in (
        job.output_pdf,
        job.output_docx,
        job.output_txt,
        f"chat_index_{job.id}.json",
        f"comic_state_{job.id}.json",
        f"translated_{job.id}_annotated.pdf",
        f"translated_{job.id}_transcript.pdf",
    ):
        if fname:
            p = Path(settings.OUTPUT_DIR) / fname
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
    import shutil

    cache_dir = Path(settings.COMIC_CACHE_DIR) / str(job.id)
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    db.delete(job)
    db.commit()
    return {"deleted": True, "job_id": str(job_id)}


@router.delete("/documents/{file_id}", tags=["Documents"])
async def delete_uploaded_document(
    file_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete an uploaded document (if no active translation job is running on it)."""
    doc = db.query(UploadedDocument).filter(UploadedDocument.id == str(file_id)).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    if doc.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You do not have access to this document")

    active_job = (
        db.query(TranslationJob)
        .filter(
            TranslationJob.document_id == doc.id,
            TranslationJob.status.in_(["pending", "processing", "analyzing", "translating", "refining", "generating_output"]),
        )
        .first()
    )
    if active_job:
        raise HTTPException(status_code=409, detail="Cannot delete document while a translation job is active.")

    # Delete associated finished/failed jobs & outputs cleanly
    for job in db.query(TranslationJob).filter(TranslationJob.document_id == doc.id).all():
        for fname in (job.output_pdf, job.output_docx, job.output_txt, f"chat_index_{job.id}.json"):
            if fname:
                p = Path(settings.OUTPUT_DIR) / fname
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
        db.delete(job)

    src_path = Path(doc.stored_path)
    if src_path.exists():
        try:
            src_path.unlink()
        except OSError:
            pass

    db.delete(doc)
    db.commit()
    return {"deleted": True, "file_id": str(file_id)}


@router.post("/system/cleanup", tags=["System"])
async def trigger_retention_cleanup(
    retention_hours: Optional[int] = Query(None, ge=1, le=8760),
    current_user: User = Depends(get_current_user),
):
    """Delete expired finished jobs, documents, and orphaned files older than retention_hours."""
    return cleanup_expired_artifacts(retention_hours=retention_hours)
