from datetime import datetime
from typing import Any, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


# --- Auth & User Schemas ---

class UserCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=60)
    password: str = Field(..., min_length=4, max_length=128)
    email: Optional[str] = None


class UserResponse(BaseModel):
    id: str
    username: str
    email: Optional[str] = None
    full_name: Optional[str] = None
    avatar_url: Optional[str] = None
    auth_provider: str = "local"
    is_active: bool
    created_at: datetime


class GoogleAuthRequest(BaseModel):
    credential: str = Field(..., min_length=10, description="Google Identity Services ID token (JWT)")


class AuthConfigResponse(BaseModel):
    google_enabled: bool = False
    google_client_id: Optional[str] = None
    google_redirect_enabled: bool = False
    demo_admin_enabled: bool = True


class Token(BaseModel):
    access_token: str
    refresh_token: Optional[str] = None
    expires_in: Optional[int] = None
    token_type: str = "bearer"


class RefreshTokenRequest(BaseModel):
    refresh_token: Optional[str] = Field(default=None, min_length=10)


class TokenData(BaseModel):
    username: Optional[str] = None
    user_id: Optional[str] = None


# --- Request Schemas ---

class TranslateRequest(BaseModel):
    source_lang: str = Field(
        default="auto",
        description="Source language code, ISO alias, or 'auto' for automatic detection (e.g., 'auto', 'hin_Deva', 'hi', 'eng_Latn')",
    )
    target_lang: str = Field(
        ...,
        description="Target language code or ISO alias (e.g., 'eng_Latn', 'en', 'hin_Deva', 'tel_Telu')",
    )
    document_type: str = Field(
        default="auto",
        description="Document genre: auto, comic, novel, documentary, educational, marketing, business, general",
    )
    tone: str = Field(
        default="auto",
        description="Preferred tone: auto, natural, formal, conversational, humorous, dramatic, persuasive",
    )
    audience: str = Field(
        default="general",
        description="Intended target audience (e.g., 'general', 'young adults', 'engineers', 'executives')",
    )
    output_mode: str = Field(
        default="both",
        description="Output style: preserve_layout, clean, or both",
    )
    include_explanations: bool = Field(
        default=False,
        description="Include optional target-language reading notes underneath translated paragraphs",
    )
    summarize: bool = Field(
        default=False,
        description="Whether to generate a target-language summary",
    )
    custom_instructions: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Custom AI instructions or requirements (e.g., keep names in English, simplify technical terms)",
    )
    document_mode: str = Field(
        default="auto",
        description="Document mode: auto, standard, comic, illustrated, scanned",
    )
    reading_direction: str = Field(
        default="auto",
        description="Comic reading direction: auto, rtl, ltr",
    )
    ocr_mode: str = Field(
        default="auto",
        description="OCR quality mode: auto, high_accuracy",
    )
    translation_style: str = Field(
        default="natural",
        description="Comic/document translation style: natural, literal, localized",
    )
    preserve_names: bool = Field(
        default=True,
        description="Preserve original character names where appropriate",
    )
    sfx_mode: str = Field(
        default="replace",
        description="Sound effect handling: replace, preserve_annotate, meaning_only",
    )
    export_mode: str = Field(
        default="reconstructed",
        description="Comic PDF export mode: reconstructed, annotated, transcript, both",
    )
    use_cache: bool = Field(
        default=True,
        description="Use user-isolated multi-level cache and translation memory",
    )


class CorrectionFeedbackRequest(BaseModel):
    segment_id: str = Field(..., min_length=1, max_length=120)
    source_text: str = Field(..., min_length=1, max_length=5000)
    original_translation: str = Field(..., max_length=5000)
    corrected_translation: str = Field(..., min_length=1, max_length=5000)
    source_lang: str = Field(default="auto")
    target_lang: str = Field(default="eng_Latn")
    status: str = Field(default="edited", description="approved | edited | rejected")
    style: str = Field(default="natural")
    consent_for_improvement: bool = Field(
        default=False,
        description="Explicit user opt-in consent for anonymized quality improvement logs",
    )


class DetectLanguageRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


# --- Response Schemas ---

class JobResponse(BaseModel):
    job_id: UUID
    status: str
    message: str


class JobStatusResponse(BaseModel):
    job_id: UUID
    status: str
    progress: int = 0
    current_step: str = "Queued"
    source_lang: Optional[str] = None
    target_lang: Optional[str] = None
    document_type: Optional[str] = None
    include_explanations: bool = False
    context_profile: Optional[dict[str, Any]] = None
    output_files: Optional[dict[str, Optional[str]]] = None
    usage_stats: Optional[dict[str, Any]] = None
    telemetry: Optional[dict[str, Any]] = None
    failed_batches: Optional[List[dict[str, Any]]] = None
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class JobListItem(BaseModel):
    job_id: str
    filename: str
    status: str
    progress: int
    source_lang: str
    target_lang: str
    document_type: str
    created_at: datetime
    completed_at: Optional[datetime] = None


class DocumentListItem(BaseModel):
    file_id: str
    filename: str
    file_ext: str
    file_size_bytes: int
    page_count: Optional[int] = None
    detected_language: Optional[str] = None
    created_at: datetime


class DocumentAnalysisResponse(BaseModel):
    file_id: str
    filename: str
    page_count: int
    segment_count: int
    detected_language: str
    detected_language_name: str
    detection_method: str = "script_and_text"
    detection_confidence: str = "high"
    detection_reason: str = ""
    extraction_method: str
    ocr_pages: List[int] = []
    recommended_genre: str
    recommended_tone: str
    subject_summary: str
    characters_and_entities: List[str] = []
    glossary_preview: dict[str, str] = {}
    sample_segments: List[str] = []
    warnings: List[str] = []
    llm_used: bool = False


class SupportedLanguage(BaseModel):
    code: str
    name: str
    region: str = "Global"
    iso_code: Optional[str] = None
    native_name: Optional[str] = None
    script: Optional[str] = None
    ocr_available: bool = True
    translation_available: bool = True
    rendering_available: bool = True
    supported_for_standard_doc: bool = True
    supported_for_comic: bool = True
    providers: Optional[dict[str, List[str]]] = None
    warning: Optional[str] = None


class LanguagesResponse(BaseModel):
    total: int
    active_translation_engine: Optional[str] = None
    active_ocr_engines: List[str] = []
    languages: List[SupportedLanguage]


# --- AI Agent Engine Schemas ---

class AgentRunRequest(BaseModel):
    goal: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Natural-language request (e.g., 'Summarize in 5 bullets in Hindi' or 'Translate casually & list takeaways')",
    )
    action: str = Field(
        default="auto",
        description="Agent action: auto | translate_and_summarize | summarize_only | translate_only",
    )
    source_lang: str = Field(default="auto")
    target_lang: str = Field(default="eng_Latn")
    summary_style: str = Field(
        default="executive",
        description="Summary style: executive | bullets | study_notes | action_items | eli5",
    )
    document_type: str = Field(default="auto")
    tone: str = Field(default="auto")
    audience: str = Field(default="general")
    output_mode: str = Field(default="both")
    include_explanations: bool = Field(default=False)
    custom_instructions: Optional[str] = Field(default=None, max_length=2000)


class AgentStepTrace(BaseModel):
    step: str
    status: str
    engine: str
    detail: str


class AgentSummaryResult(BaseModel):
    headline: str
    executive_summary: str
    key_points: List[str] = []
    action_items: List[str] = []
    entities: List[str] = []
    answer: Optional[str] = None
    style: str = "executive"
    source_language: str
    target_language: str
    target_language_name: str
    formatted_text: str
    llm_used: bool = False
    trace: List[AgentStepTrace] = []


class AgentRunResponse(BaseModel):
    file_id: str
    filename: str
    action: str
    status: str
    source_lang: str
    target_lang: str
    summary_style: str
    job_id: Optional[UUID] = None
    message: str
    summary: Optional[AgentSummaryResult] = None
    trace: List[AgentStepTrace] = []


# --- AI Document Chat Assistant Schemas ---

class ChatMessageTurn(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., min_length=1, max_length=2000)


class DocumentChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    file_id: Optional[UUID] = Field(default=None, description="Uploaded document ID to query")
    job_id: Optional[UUID] = Field(default=None, description="Completed/active job ID for bilingual context")
    target_lang: str = Field(default="auto", description="Answer language ('auto' matches question or doc)")
    history: List[ChatMessageTurn] = Field(default_factory=list, max_length=12)


class DocumentChatCitation(BaseModel):
    page_number: int = 1
    snippet: str


class DocumentChatResponse(BaseModel):
    answer: str
    target_lang: str
    target_lang_name: str
    engine: str
    degraded: bool = False
    filename: Optional[str] = None
    citations: List[DocumentChatCitation] = []

