"""End-to-end API tests for AI-DOC Translator."""
from __future__ import annotations

import io
import zipfile
from unittest.mock import patch

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from app.db.database import init_db
from app.main import app

init_db()
client = TestClient(app)


def _make_sample_pdf_bytes(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 780
    for line in lines:
        c.drawString(72, y, line)
        y -= 28
    c.showPage()
    c.save()
    return buf.getvalue()


def _get_token(username: str = "admin", password: str = "admin") -> str:
    res = client.post(
        "/api/v1/auth/token",
        data={"username": username, "password": password},
    )
    assert res.status_code == 200
    return res.json()["access_token"]


def test_root_health_and_ui():
    res = client.get("/")
    assert res.status_code == 200
    data = res.json()
    assert "message" in data
    assert data["ui"] == "/ui"

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    ui = client.get("/ui")
    assert ui.status_code == 200
    assert "AI-DOC Translator" in ui.text
    assert "Saved Documents" in ui.text
    assert "toastStack" in ui.text
    assert "apiFetch" in ui.text
    assert "viewConfigure" in ui.text
    assert "viewProcessing" in ui.text
    assert "viewResult" in ui.text
    assert "Open PDF in New Tab" in ui.text
    assert "Fill Demo" not in ui.text
    assert 'value="admin"' not in ui.text


def test_languages_and_search():
    res = client.get("/api/v1/languages")
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 50
    assert len(data["languages"]) == data["total"]

    filtered = client.get("/api/v1/languages?q=telugu")
    assert filtered.status_code == 200
    codes = [item["code"] for item in filtered.json()["languages"]]
    assert "tel_Telu" in codes


def test_system_status_does_not_leak_secrets():
    res = client.get("/api/v1/system/status")
    assert res.status_code == 200
    body = res.json()
    assert "llm_configured" in body
    assert "anthropic_api_key" not in str(body).lower()


def test_login_and_wrong_password():
    res = client.post(
        "/api/v1/auth/token",
        data={"username": "admin", "password": "admin"},
    )
    assert res.status_code == 200
    assert "access_token" in res.json()

    bad = client.post(
        "/api/v1/auth/token",
        data={"username": "admin", "password": "wrong"},
    )
    assert bad.status_code == 401


def test_upload_validation_and_ownership():
    token_a = _get_token("admin", "admin")

    # Reject invalid magic bytes disguised as .pdf
    bad_pdf = client.post(
        "/api/v1/upload",
        headers={"Authorization": f"Bearer {token_a}"},
        files={"file": ("fake.pdf", io.BytesIO(b"not-a-pdf"), "application/pdf")},
    )
    assert bad_pdf.status_code == 400

    # Valid PDF upload
    pdf_bytes = _make_sample_pdf_bytes(["Chapter 1: The Journey Begins", "Hero: Let us go!"])
    up = client.post(
        "/api/v1/upload",
        headers={"Authorization": f"Bearer {token_a}"},
        files={"file": ("comic_sample.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert up.status_code == 200
    file_id = up.json()["job_id"]

    # Register second user and verify ownership isolation
    client.post(
        "/api/v1/auth/register",
        json={"username": "reader_b", "password": "secret123"},
    )
    token_b = _get_token("reader_b", "secret123")
    forbidden = client.post(
        f"/api/v1/translate?file_id={file_id}",
        headers={"Authorization": f"Bearer {token_b}"},
        json={"source_lang": "eng_Latn", "target_lang": "hin_Deva"},
    )
    assert forbidden.status_code == 403


def test_end_to_end_translation_with_mocked_claude():
    token = _get_token("admin", "admin")
    pdf_bytes = _make_sample_pdf_bytes(
        [
            "Chapter 1: The Sun Over Jaipur",
            "Ravi looked at the old map and smiled.",
        ]
    )
    up = client.post(
        "/api/v1/upload",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("story.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert up.status_code == 200
    file_id = up.json()["job_id"]

    def fake_complete_json(self, system_prompt: str, user_prompt: str, **kwargs):
        if '"characters_and_entities"' in user_prompt:
            return {
                "genre": "novel",
                "subject_summary": "A story about Ravi discovering an old map in Jaipur.",
                "target_audience": "general",
                "tone_and_style": "warm narrative",
                "characters_and_entities": ["Ravi", "Jaipur"],
                "glossary": {"Jaipur": "जयपुर"},
                "translation_guidelines": "Preserve character names and storytelling warmth.",
            }
        # Translation batch response
        import json as _json
        marker = "segments:\n"
        idx = user_prompt.find(marker)
        segs = _json.loads(user_prompt[idx + len(marker) :])
        return {
            "translations": [
                {
                    "segment_id": s["segment_id"],
                    "translated_text": f"[HI] {s['text']}",
                    "explanation": f"Natural Hindi rendering for: {s['text']}",
                }
                for s in segs
            ]
        }

    with patch("app.services.llm_client.LLMClient.is_configured", new=True), patch(
        "app.services.llm_client.LLMClient.complete_json", new=fake_complete_json
    ):
        tr = client.post(
            f"/api/v1/translate?file_id={file_id}",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "source_lang": "auto",
                "target_lang": "hin_Deva",
                "document_type": "novel",
                "output_mode": "both",
                "include_explanations": True,
                "summarize": False,
            },
        )
        assert tr.status_code == 200
        job_id = tr.json()["job_id"]

        status_res = client.get(
            f"/api/v1/jobs/{job_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert status_res.status_code == 200
        job_data = status_res.json()
        assert job_data["status"] == "completed"
        assert job_data["progress"] == 100
        assert job_data["context_profile"]["genre"] == "novel"
        assert "[HI]" in job_data["result"]["translated_text"]

        # Verify PDF, DOCX, TXT downloads
        pdf_dl = client.get(
            f"/api/v1/jobs/{job_id}/download?format=pdf",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert pdf_dl.status_code == 200
        assert pdf_dl.content[:5] == b"%PDF-"

        docx_dl = client.get(
            f"/api/v1/jobs/{job_id}/download?format=docx",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert docx_dl.status_code == 200
        assert docx_dl.content[:2] == b"PK"
        with zipfile.ZipFile(io.BytesIO(docx_dl.content)) as zf:
            assert "word/document.xml" in zf.namelist()

        txt_dl = client.get(
            f"/api/v1/jobs/{job_id}/download?format=txt",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert txt_dl.status_code == 200
        assert "[HI]" in txt_dl.text

        # Delete job cleans up record and files
        del_res = client.delete(
            f"/api/v1/jobs/{job_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True

        missing = client.get(
            f"/api/v1/jobs/{job_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert missing.status_code == 404


def test_retry_failed_job_endpoint():
    from app.db.database import SessionLocal
    from app.db.models import TranslationJob

    token = _get_token("admin", "admin")
    pdf_bytes = _make_sample_pdf_bytes(["Hello retry test"])
    up = client.post(
        "/api/v1/upload",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("retry_doc.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert up.status_code == 200
    file_id = up.json()["job_id"]

    with patch(
        "app.services.contextual_pipeline.ContextualTranslationPipeline.process_document",
        side_effect=RuntimeError("Simulated transient failure"),
    ):
        tr = client.post(
            f"/api/v1/translate?file_id={file_id}",
            headers={"Authorization": f"Bearer {token}"},
            json={"source_lang": "eng_Latn", "target_lang": "eng_Latn"},
        )
        assert tr.status_code == 200
        job_id = tr.json()["job_id"]

    failed_res = client.get(f"/api/v1/jobs/{job_id}", headers={"Authorization": f"Bearer {token}"})
    assert failed_res.json()["status"] == "failed"

    retry_res = client.post(
        f"/api/v1/jobs/{job_id}/retry",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert retry_res.status_code == 200

    done_res = client.get(f"/api/v1/jobs/{job_id}", headers={"Authorization": f"Bearer {token}"})
    assert done_res.json()["status"] == "completed"

    with SessionLocal() as db:
        assert db.query(TranslationJob).filter(TranslationJob.id == job_id).first() is not None


def test_rate_limit_and_production_safety(monkeypatch):
    from app.core.config import Settings, settings
    from app.core.rate_limit import reset_rate_limits

    reset_rate_limits()
    monkeypatch.setattr(settings, "RATE_LIMIT_AUTH_PER_MIN", 2)
    try:
        r1 = client.post("/api/v1/auth/token", data={"username": "admin", "password": "wrong"})
        r2 = client.post("/api/v1/auth/token", data={"username": "admin", "password": "wrong"})
        r3 = client.post("/api/v1/auth/token", data={"username": "admin", "password": "wrong"})
        assert r1.status_code == 401
        assert r2.status_code == 401
        assert r3.status_code == 429
    finally:
        reset_rate_limits()

    prod_cfg = Settings(
        DEBUG=False,
        SECRET_KEY="change-this-in-production-to-a-long-random-secret-key",
        DEMO_ADMIN_ENABLED=True,
        CORS_ORIGINS="https://app.example.com, https://admin.example.com",
    )
    assert prod_cfg.cors_origins_list() == ["https://app.example.com", "https://admin.example.com"]
    warnings = prod_cfg.validate_production_safety()
    assert len(warnings) == 2


def test_legacy_doc_rejected_and_document_delete_and_cleanup():
    from datetime import datetime, timedelta, timezone
    from pathlib import Path
    from app.db.database import SessionLocal
    from app.db.models import UploadedDocument
    from app.services.cleanup import cleanup_expired_artifacts

    token = _get_token("admin", "admin")

    # 1. Legacy binary .doc is cleanly rejected with 400
    bad_doc = client.post(
        "/api/v1/upload",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("legacy.doc", io.BytesIO(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"), "application/msword")},
    )
    assert bad_doc.status_code == 400

    # 2. Upload PDF then delete document via DELETE /documents/{file_id}
    pdf_bytes = _make_sample_pdf_bytes(["Delete document test"])
    up = client.post(
        "/api/v1/upload",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("to_delete.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert up.status_code == 200
    file_id = up.json()["job_id"]

    del_res = client.delete(
        f"/api/v1/documents/{file_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    # 3. Retention cleanup deletes expired documents
    up2 = client.post(
        "/api/v1/upload",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("expired.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert up2.status_code == 200
    exp_id = up2.json()["job_id"]

    with SessionLocal() as db:
        doc = db.query(UploadedDocument).filter(UploadedDocument.id == exp_id).first()
        assert doc is not None
        stored = Path(doc.stored_path)
        assert stored.exists()
        doc.created_at = datetime.now(timezone.utc) - timedelta(hours=100)
        db.commit()

    stats = cleanup_expired_artifacts(retention_hours=72)
    assert stats["removed_documents"] >= 1
    assert not stored.exists()


def test_db_wal_indexes_pagination_and_lightweight_poll(tmp_path):
    from sqlalchemy import inspect, text
    from alembic.config import Config
    from alembic import command
    from app.db.database import engine

    # 1. Verify SQLite WAL mode and composite indexes exist
    with engine.connect() as conn:
        mode = conn.execute(text("PRAGMA journal_mode")).scalar()
        assert str(mode).lower() == "wal"

    inspector = inspect(engine)
    job_idx = {i["name"] for i in inspector.get_indexes("translation_jobs")}
    doc_idx = {i["name"] for i in inspector.get_indexes("uploaded_documents")}
    assert "ix_translation_jobs_user_created" in job_idx
    assert "ix_translation_jobs_status_created" in job_idx
    assert "ix_uploaded_docs_user_created" in doc_idx

    # 2. Verify /documents, /jobs filtering, and lightweight ?include_result=false
    token = _get_token("admin", "admin")
    pdf_bytes = _make_sample_pdf_bytes(["Database optimization test"])
    up = client.post(
        "/api/v1/upload",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("db_test.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert up.status_code == 200
    file_id = up.json()["job_id"]

    docs = client.get("/api/v1/documents?limit=10&offset=0", headers={"Authorization": f"Bearer {token}"})
    assert docs.status_code == 200
    assert any(d["file_id"] == file_id for d in docs.json())

    tr = client.post(
        f"/api/v1/translate?file_id={file_id}",
        headers={"Authorization": f"Bearer {token}"},
        json={"source_lang": "eng_Latn", "target_lang": "eng_Latn"},
    )
    assert tr.status_code == 200
    job_id = tr.json()["job_id"]

    light = client.get(
        f"/api/v1/jobs/{job_id}?include_result=false",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert light.status_code == 200
    assert light.json()["status"] == "completed"
    assert light.json()["result"] is None

    filtered = client.get(
        "/api/v1/jobs?status=completed&limit=5&offset=0",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert filtered.status_code == 200
    assert any(j["job_id"] == job_id for j in filtered.json())

    # 3. Verify Alembic upgrade -> downgrade -> upgrade on isolated DB
    alembic_db = tmp_path / "alembic_roundtrip.db"
    cfg = Config("alembic.ini")
    import os
    old_url = os.environ.get("DATABASE_URL")
    from app.core.config import settings
    orig_db_url = settings.DATABASE_URL
    settings.DATABASE_URL = f"sqlite:///{alembic_db.as_posix()}"
    try:
        command.upgrade(cfg, "head")
        command.downgrade(cfg, "base")
        command.upgrade(cfg, "head")
    finally:
        settings.DATABASE_URL = orig_db_url
        if old_url is not None:
            os.environ["DATABASE_URL"] = old_url


def test_document_analyze_and_custom_instructions():
    token = _get_token("admin", "admin")
    pdf_bytes = _make_sample_pdf_bytes(["Hello world, this is a short test document."])
    files = {"file": ("analysis_test.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
    upload_res = client.post(
        "/api/v1/upload",
        files=files,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert upload_res.status_code == 200
    file_id = upload_res.json()["job_id"]

    # 1. Analyze document before translating (with mocked LLM response)
    fake_analysis_json = {
        "genre": "educational",
        "tone_and_style": "formal educational",
        "subject_summary": "A short greeting test document.",
        "characters_and_entities": ["Hello"],
        "glossary": {"Hello": "नमस्ते"},
    }
    with patch("app.services.llm_client.LLMClient.is_configured", new=True), \
         patch("app.services.llm_client.LLMClient.complete_json", return_value=fake_analysis_json):
        analyze_res = client.post(
            f"/api/v1/documents/{file_id}/analyze?target_lang=Bhojpuri&custom_instructions=Keep+technical+terms+in+English",
            headers={"Authorization": f"Bearer {token}"},
        )
    assert analyze_res.status_code == 200, analyze_res.text
    analysis = analyze_res.json()
    assert analysis["file_id"] == file_id
    assert analysis["page_count"] >= 1
    assert analysis["segment_count"] >= 1
    assert analysis["recommended_genre"] == "educational"
    assert analysis["llm_used"] is True
    assert analysis["glossary_preview"].get("Hello") == "नमस्ते"

    # Confirm DB persisted analysis_summary
    docs_res = client.get("/api/v1/documents", headers={"Authorization": f"Bearer {token}"})
    assert docs_res.status_code == 200
    matching = [d for d in docs_res.json() if d["file_id"] == file_id]
    assert matching and matching[0]["detected_language"]

    # 2. Translate using custom target language + custom_instructions
    captured_prompts = []

    def fake_complete_json(self, system_prompt, user_prompt, temperature=0.2, max_tokens=2048):
        captured_prompts.append(user_prompt)
        if "translations" in user_prompt and "segments:" in user_prompt:
            import json as _json
            marker = "segments:\n"
            segs = _json.loads(user_prompt[user_prompt.find(marker) + len(marker) :])
            return {
                "translations": [
                    {"segment_id": s["segment_id"], "translated_text": "नमस्ते दुनिया", "explanation": None}
                    for s in segs
                ]
            }
        return fake_analysis_json

    with patch("app.services.llm_client.LLMClient.is_configured", new=True), \
         patch("app.services.llm_client.LLMClient.complete_json", new=fake_complete_json):
        tr_res = client.post(
            f"/api/v1/translate?file_id={file_id}",
            json={
                "source_lang": "eng_Latn",
                "target_lang": "Bhojpuri",
                "custom_instructions": "Use polite rural Bhojpuri honorifics and keep technical nouns.",
                "output_mode": "clean",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
    assert tr_res.status_code == 200, tr_res.text
    job_id = tr_res.json()["job_id"]
    job_res = client.get(f"/api/v1/jobs/{job_id}", headers={"Authorization": f"Bearer {token}"})
    assert job_res.status_code == 200
    assert job_res.json()["status"] == "completed"
    assert any("polite rural Bhojpuri honorifics" in p for p in captured_prompts)


def test_ai_agent_summarize_and_translate_dispatch():
    token = _get_token("admin", "admin")
    pdf_bytes = _make_sample_pdf_bytes([
        "Project Orion Weekly Status Update.",
        "We must finish the database migration before Friday deadline.",
        "Ravi will review the API security tests and share feedback.",
    ])
    up = client.post(
        "/api/v1/upload",
        files={"file": ("orion_report.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert up.status_code == 200
    file_id = up.json()["job_id"]

    # 1. Agent intent planning ("auto" -> summarize_only) survives LLM crash without failing
    with patch("app.services.llm_client.LLMClient.is_configured", new=True), \
         patch("app.services.llm_client.LLMClient.complete_json", side_effect=RuntimeError("LLM offline")), \
         patch("app.services.llm_client.LLMClient.complete_text", side_effect=RuntimeError("LLM offline")):
        sum_res = client.post(
            f"/api/v1/agent/run?file_id={file_id}",
            json={
                "action": "auto",
                "goal": "Summarize key points in bullet format",
                "target_lang": "eng_Latn",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
    assert sum_res.status_code == 200, sum_res.text
    sum_data = sum_res.json()
    assert sum_data["action"] == "summarize_only"
    assert sum_data["summary_style"] == "bullets"
    assert sum_data["status"] == "completed"
    assert sum_data["summary"]["headline"]
    assert len(sum_data["summary"]["key_points"]) >= 1
    assert any(t["status"] == "degraded" for t in sum_data["trace"])

    # 2. Agent full translate_and_summarize with mocked LLM populates structured summary on job result
    def fake_complete_json(self, system_prompt, user_prompt, **kwargs):
        if "glossary" in user_prompt and "segments:" not in user_prompt and "key_points" not in user_prompt:
            return {
                "genre": "business",
                "tone_and_style": "formal",
                "subject_summary": "Project Orion status update.",
                "characters_and_entities": ["Project Orion", "Ravi"],
                "glossary": {},
            }
        if "key_points" in user_prompt:
            return {
                "headline": "प्रोजेक्ट ओरियन अपडेट",
                "executive_summary": "डेटाबेस माइग्रेशन शुक्रवार से पहले पूरा करना है।",
                "key_points": ["डेटाबेस माइग्रेशन पूरा करें", "रवि सुरक्षा परीक्षण की समीक्षा करेंगे"],
                "action_items": ["शुक्रवार तक माइग्रेशन पूरा करें"],
                "entities": ["Project Orion", "Ravi"],
                "answer": None,
            }
        import json as _json
        marker = "segments:\n"
        segs = _json.loads(user_prompt[user_prompt.find(marker) + len(marker) :])
        return {
            "translations": [
                {"segment_id": s["segment_id"], "translated_text": f"अनुवाद: {s['text']}", "explanation": None}
                for s in segs
            ]
        }

    with patch("app.services.llm_client.LLMClient.is_configured", new=True), \
         patch("app.services.llm_client.LLMClient.complete_json", new=fake_complete_json):
        ag_res = client.post(
            f"/api/v1/agent/run?file_id={file_id}",
            json={
                "action": "translate_and_summarize",
                "goal": "Translate formally and summarize action items",
                "target_lang": "hin_Deva",
                "output_mode": "clean",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
    assert ag_res.status_code == 200, ag_res.text
    job_id = ag_res.json()["job_id"]
    job_data = client.get(f"/api/v1/jobs/{job_id}", headers={"Authorization": f"Bearer {token}"}).json()
    assert job_data["status"] == "completed"
    assert job_data["result"]["agent_summary"]["headline"] == "प्रोजेक्ट ओरियन अपडेट"
    assert len(job_data["result"]["agent_summary"]["action_items"]) == 1


def test_document_chat_assistant():
    token = _get_token("admin", "admin")

    # 1. Verify UI renders dedicated floating AI Chat icon & drawer
    ui = client.get("/ui")
    assert ui.status_code == 200
    assert 'id="aiChatFab"' in ui.text
    assert 'id="aiChatDrawer"' in ui.text

    # 2. Upload PDF and ask grounded question with mocked LLM
    pdf_bytes = _make_sample_pdf_bytes([
        "Resume: Ajay Mallavali",
        "Technical Skills: Python, FastAPI, PostgreSQL, Docker, SQL.",
        "Career Objective: Building scalable software engineering solutions.",
    ])
    up = client.post(
        "/api/v1/upload",
        files={"file": ("resume_chat.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert up.status_code == 200
    file_id = up.json()["job_id"]

    captured_user_prompts = []

    def fake_complete_text(self, system_prompt, user_prompt, **kwargs):
        captured_user_prompts.append(user_prompt)
        return "The document lists Python, FastAPI, PostgreSQL, Docker, and SQL (Page 1)."

    with patch("app.services.llm_client.LLMClient.is_configured", new=True), \
         patch("app.services.llm_client.LLMClient.complete_text", new=fake_complete_text):
        chat_res = client.post(
            "/api/v1/chat",
            json={
                "question": "What technical skills are mentioned in this resume?",
                "file_id": file_id,
                "target_lang": "eng_Latn",
                "history": [{"role": "user", "content": "Hello"}],
            },
            headers={"Authorization": f"Bearer {token}"},
        )
    assert chat_res.status_code == 200, chat_res.text
    data = chat_res.json()
    assert "FastAPI" in data["answer"]
    assert data["degraded"] is False
    assert data["filename"] == "resume_chat.pdf"
    assert len(data["citations"]) >= 1
    assert any("PostgreSQL" in p for p in captured_user_prompts)

    # 3. Verify fail-safe graceful degradation when LLM crashes
    with patch("app.services.llm_client.LLMClient.is_configured", new=True), \
         patch("app.services.llm_client.LLMClient.complete_text", side_effect=RuntimeError("Ollama offline")):
        fb_res = client.post(
            "/api/v1/chat",
            json={
                "question": "What skills does Ajay have?",
                "file_id": file_id,
                "target_lang": "eng_Latn",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
    assert fb_res.status_code == 200, fb_res.text
    fb_data = fb_res.json()
    assert fb_data["degraded"] is True
    assert "extractive_qa" in fb_data["engine"]
    assert "Page 1" in fb_data["answer"]

    # 4. System status advertises 1500-page / 250MB scale limits cleanly
    st = client.get("/api/v1/system/status").json()
    assert st["max_document_pages"] == 1500
    assert st["max_file_size_mb"] == 250
    assert st["max_document_chars"] == 5000000


def test_scanned_japanese_manga_pdf_language_detection():
    from reportlab.pdfgen import canvas as rl_canvas

    token = _get_token("admin", "admin")

    # Build a scanned-style image/graphic-only PDF with zero selectable text
    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf)
    c.rect(50, 50, 400, 600)
    c.showPage()
    c.rect(50, 50, 400, 600)
    c.showPage()
    c.save()

    up = client.post(
        "/api/v1/upload",
        files={"file": ("dragon ball comic manga.pdf", io.BytesIO(buf.getvalue()), "application/pdf")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert up.status_code == 200
    file_id = up.json()["job_id"]

    # 1. With AI Engine active -> returns jpn_Jpan without crashing on 0 selectable text
    ai_reply = {
        "language_code": "jpn_Jpan",
        "confidence": "high",
        "reason": "Identified Japanese comic manga PDF.",
        "genre": "comic",
    }
    with patch("app.services.llm_client.LLMClient.is_configured", new=True), \
         patch("app.services.llm_client.LLMClient.complete_json", return_value=ai_reply):
        res_ai = client.post(
            f"/api/v1/documents/{file_id}/analyze?target_lang=eng_Latn",
            headers={"Authorization": f"Bearer {token}"},
        )
    assert res_ai.status_code == 200, res_ai.text
    d_ai = res_ai.json()
    assert d_ai["detected_language"] == "jpn_Jpan"
    assert d_ai["detected_language_name"] == "Japanese"
    assert d_ai["recommended_genre"] == "comic"
    assert d_ai["page_count"] == 2

    # 2. Without LLM (zero-key fallback) -> still infers jpn_Jpan from hints cleanly
    with patch("app.services.llm_client.LLMClient.is_configured", new=False):
        res_fb = client.post(
            f"/api/v1/documents/{file_id}/analyze?target_lang=eng_Latn",
            headers={"Authorization": f"Bearer {token}"},
        )
    assert res_fb.status_code == 200, res_fb.text
    assert res_fb.json()["detected_language"] == "jpn_Jpan"


def test_ui_contains_google_signin_and_auth_config(monkeypatch):
    from app.core.config import settings

    ui = client.get("/ui")
    assert ui.status_code == 200
    assert "Continue with Google" in ui.text
    assert "/auth/google" in ui.text
    assert "/auth/config" in ui.text

    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", "")
    cfg = client.get("/api/v1/auth/config")
    assert cfg.status_code == 200
    cfg_data = cfg.json()
    assert cfg_data["google_enabled"] is False
    assert cfg_data["google_client_id"] is None
    assert cfg_data["google_redirect_enabled"] is False

    unconfigured = client.post("/api/v1/auth/google", json={"credential": "dummy.google.credential.token"})
    assert unconfigured.status_code == 503


def test_google_id_token_rs256_verification_and_login(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    import jwt as pyjwt
    from cryptography.hazmat.primitives.asymmetric import rsa
    from app.core.config import settings
    from app.services import google_auth

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    client_id = "unit-test-client.apps.googleusercontent.com"

    fake_jwk_client = SimpleNamespace(
        get_signing_key_from_jwt=lambda _tok: SimpleNamespace(key=public_key)
    )
    monkeypatch.setattr(google_auth, "_get_jwk_client", lambda: fake_jwk_client)
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", client_id)

    now = datetime.now(timezone.utc)
    valid_token = pyjwt.encode(
        {
            "iss": "https://accounts.google.com",
            "aud": client_id,
            "sub": "google-sub-9991",
            "email": "Manga.Reader@Example.com",
            "email_verified": True,
            "name": "Manga Reader",
            "picture": "https://example.com/avatar.png",
            "exp": now + timedelta(minutes=5),
        },
        private_key,
        algorithm="RS256",
    )

    res1 = client.post("/api/v1/auth/google", json={"credential": valid_token})
    assert res1.status_code == 200, res1.text
    app_jwt = res1.json()["access_token"]

    me_res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {app_jwt}"})
    assert me_res.status_code == 200
    me_data = me_res.json()
    assert me_data["email"] == "manga.reader@example.com"
    assert me_data["full_name"] == "Manga Reader"
    assert me_data["avatar_url"] == "https://example.com/avatar.png"
    assert me_data["auth_provider"] == "google"

    # Re-login with same Google sub returns the same user account
    res2 = client.post("/api/v1/auth/google", json={"credential": valid_token})
    assert res2.status_code == 200
    me_res2 = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {res2.json()['access_token']}"})
    assert me_res2.json()["id"] == me_data["id"]

    # Reject unverified email tokens
    unverified_token = pyjwt.encode(
        {
            "iss": "https://accounts.google.com",
            "aud": client_id,
            "sub": "google-sub-unverified",
            "email": "unverified@example.com",
            "email_verified": False,
            "exp": now + timedelta(minutes=5),
        },
        private_key,
        algorithm="RS256",
    )
    bad_res = client.post("/api/v1/auth/google", json={"credential": unverified_token})
    assert bad_res.status_code == 401


def test_google_oauth_redirect_and_callback_flow(monkeypatch):
    from urllib.parse import parse_qs, urlparse
    from app.core.config import settings

    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "oauth-client-id")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", "oauth-client-secret")
    monkeypatch.setattr(settings, "GOOGLE_REDIRECT_URI", "")

    cfg = client.get("/api/v1/auth/config").json()
    assert cfg["google_enabled"] is True
    assert cfg["google_redirect_enabled"] is True

    login_redir = client.get("/api/v1/auth/google/login", follow_redirects=False)
    assert login_redir.status_code == 302
    loc = login_redir.headers["location"]
    assert loc.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    state = parse_qs(urlparse(loc).query)["state"][0]

    async def _fake_exchange(**kwargs):
        return "mocked.google.id.token"

    monkeypatch.setattr("app.api.routes.exchange_google_auth_code", _fake_exchange)
    monkeypatch.setattr(
        "app.api.routes.verify_google_id_token",
        lambda _tok, _cid: {
            "sub": "google-sub-oauth-42",
            "email": "oauth.user@example.com",
            "name": "OAuth User",
            "picture": None,
        },
    )

    cb = client.get(
        f"/api/v1/auth/google/callback?code=sample-code&state={state}",
        follow_redirects=False,
    )
    assert cb.status_code == 302
    frag = urlparse(cb.headers["location"]).fragment
    issued_token = parse_qs(frag)["google_token"][0]
    me_res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {issued_token}"})
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "oauth.user@example.com"
    assert me_res.json()["auth_provider"] == "google"

    bad_cb = client.get(
        "/api/v1/auth/google/callback?code=sample-code&state=tampered-state",
        follow_redirects=False,
    )
    assert bad_cb.status_code == 302
    assert "google_error=" in bad_cb.headers["location"]


def test_chat_summarization_cached_job_and_language_detection():
    from app.db.database import SessionLocal
    from app.db.models import TranslationJob, UploadedDocument

    ui = client.get("/ui")
    assert ui.status_code == 200
    assert 'id="chatDocSelect"' in ui.text
    assert "formatAssistantBubbleHtml" in ui.text

    token = _get_token("admin", "admin")
    pdf_bytes = _make_sample_pdf_bytes([
        "Chapter 1: Shenron Quest",
        "Son Goku and Bulma search for the seven Dragon Balls while confronting King Gourmet.",
        "Master Roshi teaches important martial arts lessons along the adventure.",
    ])
    up = client.post(
        "/api/v1/upload",
        files={"file": ("shenron_adventure.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert up.status_code == 200
    file_id = up.json()["job_id"]

    # 1. Whole-doc summary via short typo English prompt ("sumarize the previous doc")
    # must stay eng_Latn, cap OCR with max_ocr_pages=4, and produce structured summary
    seen_kwargs = []
    from app.api import routes as api_routes
    real_extract = api_routes.extract_document

    def wrapped_extract(*args, **kwargs):
        seen_kwargs.append(kwargs)
        return real_extract(*args, **kwargs)

    with patch("app.api.routes.extract_document", side_effect=wrapped_extract), \
         patch("app.services.llm_client.LLMClient.is_configured", new=False):
        res1 = client.post(
            "/api/v1/chat",
            json={
                "question": "sumarize the previous doc",
                "file_id": file_id,
                "target_lang": "auto",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
    assert res1.status_code == 200, res1.text
    d1 = res1.json()
    assert d1["target_lang"] == "eng_Latn"
    assert d1["target_lang_name"] == "English"
    assert "Summary of" in d1["answer"]
    assert "shenron_adventure.pdf" in d1["answer"]
    assert seen_kwargs and seen_kwargs[0].get("max_ocr_pages") == 4

    # 2. When a completed job has cached extraction & summary, /chat must NOT re-run extract_document
    with SessionLocal() as db:
        doc = db.query(UploadedDocument).filter(UploadedDocument.id == file_id).first()
        cached_job = TranslationJob(
            user_id=doc.user_id,
            document_id=doc.id,
            status="completed",
            progress=100,
            current_step="Completed",
            source_lang="eng_Latn",
            target_lang="eng_Latn",
            context_profile={"genre": "comic", "subject_summary": "Dragon Ball adventure quest."},
            checkpoint_data={
                "extracted_cache": {
                    "text": "Cached Goku and Bulma story.",
                    "pages": 12,
                    "segments": [{"segment_id": "c1", "page_number": 1, "text": "Cached Goku story."}],
                }
            },
            result={
                "agent_summary": {
                    "headline": "Dragon Ball Adventure Brief",
                    "executive_summary": "Goku and Bulma search for Dragon Balls together.",
                    "key_points": ["Search for the seven Dragon Balls", "Defeat King Gourmet"],
                    "action_items": [],
                    "entities": ["Son Goku", "Bulma"],
                    "style": "executive",
                    "target_language": "eng_Latn",
                    "llm_used": True,
                }
            },
        )
        db.add(cached_job)
        db.commit()

    with patch("app.api.routes.extract_document", side_effect=AssertionError("Should use cached job!")):
        res2 = client.post(
            "/api/v1/chat",
            json={
                "question": "summarize this pdf",
                "file_id": file_id,
                "target_lang": "eng_Latn",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
    assert res2.status_code == 200, res2.text
    d2 = res2.json()
    assert "Dragon Ball Adventure Brief" in d2["answer"]
    assert "Defeat King Gourmet" in d2["answer"]
    assert d2["degraded"] is False


def test_post_translation_chat_sidecar_output_txt_and_topic_summary(tmp_path):
    from pathlib import Path
    from uuid import uuid4
    from app.core.config import settings
    from app.db.database import SessionLocal
    from app.db.models import TranslationJob, UploadedDocument
    from app.services.job_runner import _write_chat_index

    ui = client.get("/ui")
    assert ui.status_code == 200
    assert "openPostTranslationChat" in ui.text

    token = _get_token("admin", "admin")
    pdf_bytes = _make_sample_pdf_bytes(["Page 1 intro line"])
    up = client.post(
        "/api/v1/upload",
        files={"file": ("full_translated_saga.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert up.status_code == 200
    file_id = up.json()["job_id"]

    # 1. Test chat_index sidecar written by job_runner after completion (with checkpoint_data=None)
    job_id_sidecar = str(uuid4())
    _write_chat_index(
        job_id_sidecar,
        pages=50,
        pipeline_result={
            "source_lang": "jpn_Jpan",
            "target_lang": "eng_Latn",
            "segments": [
                {"segment_id": "s1", "page_number": 1, "text": "はじまり", "translated_text": "The story begins in the mountains."},
                {"segment_id": "s45", "page_number": 45, "text": "グルメ王との決戦", "translated_text": "King Gourmet demands blood rubies before Shenron grants Pansy's village peace."},
            ],
        },
    )

    with SessionLocal() as db:
        doc = db.query(UploadedDocument).filter(UploadedDocument.id == file_id).first()
        job1 = TranslationJob(
            id=job_id_sidecar,
            user_id=doc.user_id,
            document_id=doc.id,
            status="completed",
            progress=100,
            current_step="Translation completed",
            source_lang="jpn_Jpan",
            target_lang="eng_Latn",
            context_profile={"genre": "comic", "subject_summary": "Dragon Ball adventure."},
            checkpoint_data=None,
            result={
                "source_lang_name": "Japanese",
                "target_lang_name": "English",
                "pages": 50,
                "segments_preview": [{"segment_id": "s1", "page_number": 1, "text": "はじまり", "translated_text": "The story begins in the mountains."}],
                "agent_summary": {
                    "headline": "Generic Whole-Doc Headline",
                    "executive_summary": "Generic overall summary.",
                    "style": "executive",
                    "target_language": "eng_Latn",
                    "llm_used": True,
                },
            },
        )
        db.add(job1)
        db.commit()

    captured_prompts: list[str] = []

    def _fake_llm(self, system_prompt, user_prompt, **kwargs):
        captured_prompts.append(user_prompt)
        return "**King Gourmet & Final Wish Summary:**\n- King Gourmet demanded blood rubies before Shenron restored peace to Pansy's village (Page 45)."

    # Topic-focused summary ("summarize the King Gourmet battle...") must retrieve Page 45 from sidecar without calling extract_document
    with patch("app.api.routes.extract_document", side_effect=AssertionError("Should use chat_index sidecar!")), \
         patch("app.services.llm_client.LLMClient.is_configured", new=True), \
         patch("app.services.llm_client.LLMClient.complete_text", new=_fake_llm):
        res_topic = client.post(
            "/api/v1/chat",
            json={
                "question": "summarize the King Gourmet battle and Shenron wish",
                "job_id": job_id_sidecar,
                "target_lang": "eng_Latn",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
    assert res_topic.status_code == 200, res_topic.text
    dt = res_topic.json()
    assert "King Gourmet" in dt["answer"]
    assert "(Page 45)" in dt["answer"]
    assert any("blood rubies" in p and "Page 45" in p for p in captured_prompts)

    # 2. Test older completed job without sidecar reconstructs full text from output_txt
    job_id_txt = str(uuid4())
    txt_name = f"translated_{job_id_txt}.txt"
    out_dir = Path(settings.OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / txt_name).write_text(
        "Opening scene at Mt. Paozu.\n\nFinal battle in Gurumes Castle where Oolong and Goku rescue Pansy.",
        encoding="utf-8",
    )
    with SessionLocal() as db:
        doc = db.query(UploadedDocument).filter(UploadedDocument.id == file_id).first()
        job2 = TranslationJob(
            id=job_id_txt,
            user_id=doc.user_id,
            document_id=doc.id,
            status="completed",
            progress=100,
            current_step="Translation completed",
            source_lang="jpn_Jpan",
            target_lang="eng_Latn",
            checkpoint_data=None,
            output_txt=txt_name,
            result={"source_lang_name": "Japanese", "target_lang_name": "English", "pages": 20, "segments_preview": []},
        )
        db.add(job2)
        db.commit()

    with patch("app.api.routes.extract_document", side_effect=AssertionError("Should read output_txt!")), \
         patch("app.services.llm_client.LLMClient.is_configured", new=False):
        res_txt = client.post(
            "/api/v1/chat",
            json={"question": "What happened at Gurumes Castle?", "job_id": job_id_txt, "target_lang": "eng_Latn"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert res_txt.status_code == 200, res_txt.text
    assert "Gurumes Castle" in res_txt.json()["answer"]

    # Clean up generated sidecar & txt test artifacts
    client.delete(f"/api/v1/jobs/{job_id_sidecar}", headers={"Authorization": f"Bearer {token}"})
    client.delete(f"/api/v1/jobs/{job_id_txt}", headers={"Authorization": f"Bearer {token}"})
    assert not (out_dir / f"chat_index_{job_id_sidecar}.json").exists()


def test_session_refresh_flow_and_token_separation():
    from datetime import timedelta
    from app.core.config import settings
    from app.core.rate_limit import reset_rate_limits
    from app.core.security import create_access_token, create_refresh_token

    reset_rate_limits()

    # Default session TTL should support multi-hour translations cleanly
    assert settings.ACCESS_TOKEN_EXPIRE_MINUTES >= 720
    assert settings.REFRESH_TOKEN_EXPIRE_DAYS >= 7

    # 1. Login returns access_token + refresh_token + expires_in
    username = f"refreshuser_{id(object())}"
    client.post("/api/v1/auth/register", json={"username": username, "password": "StrongPassword123!"})
    login_res = client.post(
        "/api/v1/auth/token",
        data={"username": username, "password": "StrongPassword123!"},
    )
    assert login_res.status_code == 200, login_res.text
    tokens = login_res.json()
    assert tokens["access_token"]
    assert tokens["refresh_token"]
    assert tokens["expires_in"] == settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60

    # 2. A refresh token must NOT be accepted directly as an API Bearer access token
    bad_use = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {tokens['refresh_token']}"},
    )
    assert bad_use.status_code == 401

    # 3. Refresh endpoint returns a fresh valid pair via refresh_token
    ref_res = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": tokens["refresh_token"]},
    )
    assert ref_res.status_code == 200, ref_res.text
    refreshed = ref_res.json()
    assert refreshed["access_token"]
    assert refreshed["refresh_token"]
    me_res = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {refreshed['access_token']}"},
    )
    assert me_res.status_code == 200
    assert me_res.json()["username"] == username

    # 4. Active unexpired access token without body upgrades cleanly to refresh_token
    upgrade_res = client.post(
        "/api/v1/auth/refresh",
        json={},
        headers={"Authorization": f"Bearer {refreshed['access_token']}"},
    )
    assert upgrade_res.status_code == 200, upgrade_res.text
    assert upgrade_res.json()["refresh_token"]

    # 5. Expired access token alone fails, whereas expired refresh token also fails
    expired_access = create_access_token({"sub": username}, expires_delta=timedelta(seconds=-10))
    expired_upgrade = client.post(
        "/api/v1/auth/refresh",
        json={},
        headers={"Authorization": f"Bearer {expired_access}"},
    )
    assert expired_upgrade.status_code == 401

    expired_refresh = create_refresh_token({"sub": username}, expires_delta=timedelta(seconds=-10))
    bad_ref = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": expired_refresh},
    )
    assert bad_ref.status_code == 401

    # 6. UI contains silent token refresh & keep-alive logic
    ui_html = client.get("/ui").text
    assert "/auth/refresh" in ui_html
    assert "refreshAccessToken" in ui_html
    assert "aidoc_refresh_token" in ui_html


def test_cancel_translation_job_retry_and_ui_stop_controls():
    from pathlib import Path
    from unittest.mock import patch
    from uuid import uuid4
    from app.core.rate_limit import reset_rate_limits
    from app.db.database import SessionLocal
    from app.db.models import TranslationJob, UploadedDocument
    from app.services.job_runner import execute_translation_job

    reset_rate_limits()
    client.post(
        "/api/v1/auth/register",
        json={"username": "canceluser_tester", "password": "CancelTestPassword123!"},
    )
    token = _get_token("canceluser_tester", "CancelTestPassword123!")

    up = client.post(
        "/api/v1/upload",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("cancel_sample.pdf", _make_sample_pdf_bytes(["Hello world.", "Second line."]), "application/pdf")},
    )
    assert up.status_code == 200, up.text
    file_id = up.json()["job_id"]

    job_id = str(uuid4())
    with SessionLocal() as db:
        doc = db.query(UploadedDocument).filter(UploadedDocument.id == file_id).first()
        job = TranslationJob(
            id=job_id,
            user_id=doc.user_id,
            document_id=doc.id,
            status="translating",
            progress=48,
            current_step="Translating & refining grammar",
            source_lang="eng_Latn",
            target_lang="tel_Telu",
            checkpoint_data={"translated_by_id": {"seg_1": {"text": "Hello", "translated_text": "నమస్కారం"}}},
        )
        db.add(job)
        db.commit()

    # 1. Stop / cancel active job preserves checkpoint & transitions cleanly
    cancel_res = client.post(
        f"/api/v1/jobs/{job_id}/cancel",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert cancel_res.status_code == 200, cancel_res.text
    assert cancel_res.json()["status"] == "cancelled"

    with SessionLocal() as db:
        refreshed_job = db.query(TranslationJob).filter(TranslationJob.id == job_id).first()
        assert refreshed_job.status == "cancelled"
        assert refreshed_job.checkpoint_data is not None

    # 2. Executing a cancelled job exits cleanly as cancelled without failing/overwriting
    exec_res = execute_translation_job(job_id)
    assert exec_res["status"] == "cancelled"

    # 3. Cancelled job can be retried from saved checkpoint
    with patch("app.api.routes._dispatch_translation_job", return_value="background_tasks"):
        retry_res = client.post(
            f"/api/v1/jobs/{job_id}/retry",
            headers={"Authorization": f"Bearer {token}"},
        )
    assert retry_res.status_code == 200, retry_res.text
    assert retry_res.json()["status"] == "pending"

    # 4. Completed jobs cannot be cancelled (409 Conflict)
    with SessionLocal() as db:
        j = db.query(TranslationJob).filter(TranslationJob.id == job_id).first()
        j.status = "completed"
        db.commit()
    done_cancel = client.post(
        f"/api/v1/jobs/{job_id}/cancel",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert done_cancel.status_code == 409

    # 5. UI exposes Stop Translation controls & accurate job created_at elapsed helper
    ui_html = client.get("/ui").text
    assert "stopExecBtn" in ui_html
    assert "stopActiveJob" in ui_html
    assert "cancelJob" in ui_html
    assert "parseJobCreatedAtMs" in ui_html
    assert "/cancel" in ui_html

    client.delete(f"/api/v1/jobs/{job_id}", headers={"Authorization": f"Bearer {token}"})










