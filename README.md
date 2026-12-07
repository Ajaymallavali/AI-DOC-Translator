# AI-DOC Translator

An AI-powered, **context-aware multilingual document translation and grammar refinement platform** built with **FastAPI**, **Python**, **PyMuPDF**, **Tesseract OCR**, **SQLAlchemy**, and **Celery + Redis**—working **out-of-the-box in Zero-Key Multilingual mode** or with optional **Google Gemini**, **Local Ollama**, **OpenAI**, **Anthropic Claude**, or **offline NLLB-200**.

Unlike literal sentence-by-sentence translators, **AI-DOC Translator** reads and analyzes the entire document first—understanding its genre (comics, novels, documentaries, educational textbooks, marketing copy, business reports), characters, tone, and terminology—before translating the complete document naturally into the reader's language while preserving original layout.

## Key Capabilities

- **Whole-Document Context Analysis**: Extracts genre, subject summary, audience, tone, character/entity names, and a consistent bilingual glossary before translating.
- **Claude Sonnet Contextual Translation & Grammar Refinement**: Translates meaning and polishes grammar, idioms, and sentence flow using Anthropic Claude Sonnet (configured via `ANTHROPIC_API_KEY`, plus OpenAI-compatible and local NLLB-200 support).
- **Local ↔ Global Multilingual Support (70+ Core + 200+ NLLB Languages)**: Supports Indian regional languages (Hindi, Telugu, Tamil, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi, Odia, Assamese, Urdu, etc.) and global languages (English, Spanish, French, German, Japanese, Korean, Chinese, Arabic, Russian, etc.) with automatic Unicode script + `langdetect` language detection (`source_lang="auto"`).
- **Layout-Preserving PDF & DOCX Output**:
  - Redacts source text boxes on PDF pages and inserts translated text inside original bounding boxes while keeping artwork, images, and comic panels intact.
  - Preserves DOCX heading/paragraph structure and tables.
  - Generates downloadable **PDF**, **DOCX**, and **TXT** files.
- **OCR for Scanned PDFs & Comics**: Falls back to `pytesseract` when PDF pages contain scanned/image-only text.
- **Optional Reading Companion Notes**: Users can optionally enable subtle, shaded reading-assistance notes underneath translated paragraphs (disabled by default).
- **Persistent Jobs, Ownership Security & Async Queue**:
  - SQLAlchemy database persistence (`User`, `UploadedDocument`, `TranslationJob`).
  - Bcrypt password hashing + OAuth2 JWT authentication with per-user document/job ownership enforcement.
  - Celery + Redis worker support (`USE_CELERY=True`) and local FastAPI `BackgroundTasks` mode (`USE_CELERY=False`).
- **Interactive Web Studio (`/ui`)**: Built-in browser interface to upload documents, configure genre/tone/languages, monitor live job progress, compare original vs. translated segments, and download outputs.

## Project Structure

```text
AI-DOC Translator/
├── app/
│   ├── main.py                      # FastAPI entrypoint & /ui web studio
│   ├── api/routes.py                # Auth, upload, translate, job status, download, languages
│   ├── core/
│   │   ├── config.py                # Pydantic v2 settings (.env)
│   │   └── security.py              # bcrypt hashing & PyJWT tokens
│   ├── db/
│   │   ├── database.py              # SQLAlchemy engine, sessions & init_db
│   │   └── models.py                # User, UploadedDocument, TranslationJob
│   ├── models/schemas.py            # Pydantic request/response schemas
│   ├── services/
│   │   ├── extractor.py             # PyMuPDF layout extraction + Tesseract OCR + DOCX
│   │   ├── languages.py             # Dynamic multilingual catalog & script-aware detection
│   │   ├── llm_client.py            # Anthropic Claude Sonnet & OpenAI-compatible client
│   │   ├── translator.py            # Local NLLB-200 & BART fallback service
│   │   ├── contextual_pipeline.py   # Whole-document context, glossary & grammar refinement
│   │   ├── layout_output.py         # Layout-preserving PDF, clean PDF, DOCX & TXT generator
│   │   └── job_runner.py            # Shared DB-backed job runner
│   └── static/index.html            # Interactive Web Studio UI
├── workers/translate_worker.py      # Celery worker task
├── tests/
│   ├── test_api.py                  # API, auth, ownership & end-to-end tests
│   └── test_pipeline.py             # Language detection, extraction & output tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Quick Start

### 1. Configure environment (Optional — works out-of-the-box without API keys!)

```bash
cp .env.example .env
```

By default, **AI-DOC Translator** runs in **Zero-Key Multilingual Mode** (`free-multilingual` + heuristic context & grammar polish, or local `NLLB-200`). To enable deeper LLM context/glossary/grammar refinement, optionally set any of:

```env
# Option A: Google Gemini
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_key

# Option B: Local Ollama (Zero API Key)
LLM_PROVIDER=ollama
OLLAMA_ENABLED=True
OLLAMA_MODEL=qwen2.5:7b
```

> **Security:** Never commit `.env` to GitHub. `.gitignore` excludes `.env`, database files, `uploads/`, and `outputs/`.

### 2. Run Locally (Development)

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open:
- **Web Studio UI**: http://localhost:8000/ui
- **Swagger API Docs**: http://localhost:8000/docs

### 3. Run with Docker Compose (API + Celery Worker + Redis + Flower)

```bash
docker compose up --build
```

For production with **PostgreSQL 16 + Alembic migrations**:

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

- **Web Studio UI**: http://localhost:8000/ui
- **API Docs**: http://localhost:8000/docs
- **Flower (Celery Monitor)**: http://localhost:5555

## Running Tests

```bash
pytest tests/
```
