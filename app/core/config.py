from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "AI-DOC Translator"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = True

    # Security
    SECRET_KEY: str = "change-this-in-production-to-a-long-random-secret-key"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 720
    REFRESH_TOKEN_EXPIRE_DAYS: int = 30
    DEMO_ADMIN_ENABLED: bool = True
    DEMO_ADMIN_USERNAME: str = "admin"
    DEMO_ADMIN_PASSWORD: str = "admin"
    CORS_ORIGINS: str = "*"
    STRICT_PROD_CONFIG: bool = False

    # Google OAuth 2.0 / Google Identity Services
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""
    GOOGLE_REDIRECT_URI: str = ""

    # Rate Limiting
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_AUTH_PER_MIN: int = 20
    RATE_LIMIT_UPLOAD_PER_MIN: int = 30
    RATE_LIMIT_TRANSLATE_PER_MIN: int = 20

    # Database
    DATABASE_URL: str = "sqlite:///./aidoc.db"

    # Redis / Celery
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"
    USE_CELERY: bool = False

    # Storage
    UPLOAD_DIR: str = "./uploads"
    OUTPUT_DIR: str = "./outputs"
    MAX_FILE_SIZE_MB: int = 250
    FILE_RETENTION_HOURS: int = 72

    # Translation Engines (zero-key local/free options + optional LLM providers)
    TRANSLATION_MODEL: str = "facebook/nllb-200-distilled-600M"
    DEVICE: str = "cpu"
    ENABLE_LOCAL_NLLB: bool = True
    ENABLE_FREE_TRANSLATOR: bool = True

    # LLM Provider: auto | gemini | ollama | openai | anthropic | none
    LLM_PROVIDER: str = "auto"

    # Google Gemini (optional free/paid API)
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_TIMEOUT_SECONDS: int = 90

    # Local Ollama (zero-API-key local LLM)
    OLLAMA_ENABLED: bool = False
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434/v1"
    OLLAMA_MODEL: str = "qwen2.5:3b"

    # OpenAI-compatible (optional)
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_MODEL: str = "gpt-4o-mini"
    LLM_TIMEOUT_SECONDS: int = 180

    # Anthropic (optional)
    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_MODEL: str = "claude-sonnet-4-5"
    ANTHROPIC_MAX_TOKENS: int = 8192
    ANTHROPIC_TIMEOUT_SECONDS: int = 120

    # OCR Configuration
    OCR_ENABLED: bool = True
    OCR_DPI: int = 200
    OCR_MIN_PAGE_CHARS: int = 25
    TESSERACT_CMD: str = ""

    # Comic / Manga Engine Configuration
    COMIC_OCR_PROVIDERS: str = "auto"
    COMIC_DEFAULT_DPI: int = 180
    COMIC_HIGH_ACCURACY_DPI: int = 280
    COMIC_MAX_WORKERS: int = 4
    COMIC_INPAINT_METHOD: str = "auto"
    COMIC_CACHE_DIR: str = "./outputs/comic_cache"
    COMIC_CONFIDENCE_REVIEW_THRESHOLD: float = 0.68

    # Cost / Scale Processing Guardrails (supports up to ~1,500-page documents)
    MAX_DOCUMENT_PAGES: int = 1500
    MAX_DOCUMENT_CHARS: int = 5_000_000
    LLM_BATCH_CHARS: int = 12000
    LLM_CONCURRENCY: int = 6
    MAX_LLM_CALLS_PER_JOB: int = 2500
    MAX_INLINE_RESULT_CHARS: int = 250_000

    def cors_origins_list(self) -> list[str]:
        raw = (self.CORS_ORIGINS or "*").strip()
        if raw == "*":
            return ["*"]
        return [o.strip() for o in raw.split(",") if o.strip()]

    def validate_production_safety(self) -> list[str]:
        warnings_list: list[str] = []
        if not self.DEBUG:
            if self.SECRET_KEY.startswith("change-this-in-production"):
                warnings_list.append("Default SECRET_KEY is active while DEBUG=False.")
            if self.DEMO_ADMIN_ENABLED:
                warnings_list.append("DEMO_ADMIN_ENABLED=True while DEBUG=False.")
            if "*" in self.cors_origins_list():
                warnings_list.append("CORS_ORIGINS='*' while DEBUG=False.")
            if self.STRICT_PROD_CONFIG and warnings_list:
                raise RuntimeError("Production config check failed: " + " ".join(warnings_list))
        return warnings_list

    @staticmethod
    def _is_real_key(val: str) -> bool:
        key = (val or "").strip()
        return bool(key) and key not in {
            "your_api_key",
            "sk-...",
            "sk-ant-...",
            "changeme",
        }

    def has_gemini_key(self) -> bool:
        return self._is_real_key(self.GEMINI_API_KEY)

    def has_anthropic_key(self) -> bool:
        return self._is_real_key(self.ANTHROPIC_API_KEY)

    def has_openai_key(self) -> bool:
        return self._is_real_key(self.OPENAI_API_KEY)

    def has_google_client_id(self) -> bool:
        val = (self.GOOGLE_CLIENT_ID or "").strip()
        return bool(val) and not val.startswith("your_") and val != "changeme"

    def has_google_oauth_secret(self) -> bool:
        val = (self.GOOGLE_CLIENT_SECRET or "").strip()
        return bool(val) and not val.startswith("your_") and val != "changeme"

    def active_llm_provider(self) -> str | None:
        preferred = (self.LLM_PROVIDER or "auto").strip().lower()
        if preferred == "none":
            return None
        if preferred == "gemini" and self.has_gemini_key():
            return "gemini"
        if preferred == "ollama":
            return "ollama"
        if preferred == "openai" and self.has_openai_key():
            return "openai"
        if preferred == "anthropic" and self.has_anthropic_key():
            return "anthropic"

        # Auto priority: Gemini -> OpenAI -> Anthropic -> Ollama (if explicitly enabled)
        if self.has_gemini_key():
            return "gemini"
        if self.has_openai_key():
            return "openai"
        if self.has_anthropic_key():
            return "anthropic"
        if self.OLLAMA_ENABLED:
            return "ollama"
        return None


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
Path(settings.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
