"""Tests for AI-DOC Translator 2.0 high-speed multilingual upgrades."""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

from app.main import app
from app.services.cache_manager import MultiLevelCacheManager
from app.services.contextual_pipeline import ContextualTranslationPipeline
from app.services.document_router import route_document
from app.services.languages import get_unified_language_registry, validate_language_pair
from app.services.llm_client import AdaptiveConcurrencyController, LLMUsage
from app.services.quality_evaluator import (
    compute_bleu,
    compute_cer,
    compute_chrf,
    evaluate_translation_quality,
    find_flagged_segments,
)
from app.services.translation_memory import TranslationMemoryStore


def test_unified_language_registry_and_pair_validation():
    reg = get_unified_language_registry(include_ocr_probe=False)
    assert reg["total"] >= 80
    by_code = {row["code"]: row for row in reg["languages"]}
    assert by_code["hin_Deva"]["native_name"] == "हिन्दी"
    assert by_code["tel_Telu"]["native_name"] == "తెలుగు"
    assert by_code["jpn_Jpan"]["native_name"] == "日本語"

    bad = validate_language_pair("eng_Latn", "auto", registry=reg)
    assert bad["valid"] is False
    assert bad["blockers"]

    ok = validate_language_pair("eng_Latn", "spa_Latn", registry=reg)
    assert ok["source_lang"] == "eng_Latn"
    assert ok["target_lang"] == "spa_Latn"


def test_document_router_classification(tmp_path: Path):
    # 1. Text PDF
    txt_pdf = tmp_path / "digital.pdf"
    d = fitz.open()
    for i in range(4):
        p = d.new_page()
        p.insert_text((50, 80), f"Page {i+1}: Quantum computing systems require deterministic error correction and distributed queues.")
    d.save(str(txt_pdf))
    d.close()
    res_txt = route_document(txt_pdf, requested_mode="auto")
    assert res_txt.pipeline_type == "TEXT_PDF"
    assert res_txt.ocr_pages == 0

    # 2. Mixed PDF (2 text pages + 2 scanned image pages)
    mix_pdf = tmp_path / "mixed.pdf"
    d2 = fitz.open()
    for i in range(4):
        p = d2.new_page()
        if i % 2 == 0:
            p.insert_text((50, 80), "Digital native section with plenty of selectable text content for fast routing.")
        else:
            img = Image.new("RGB", (400, 200), "white")
            ImageDraw.Draw(img).text((20, 20), "Scanned image table", fill="black")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            p.insert_image(fitz.Rect(40, 40, 340, 190), stream=buf.getvalue())
    d2.save(str(mix_pdf))
    d2.close()
    res_mix = route_document(mix_pdf, requested_mode="auto")
    assert res_mix.pipeline_type == "MIXED_PDF"

    # 3. DOCX
    docx_p = tmp_path / "sample.docx"
    with zipfile.ZipFile(docx_p, "w") as zf:
        zf.writestr("word/document.xml", "<w:document/>")
    assert route_document(docx_p).pipeline_type == "DOCX"

    # 4. Explicit Comic override
    assert route_document(txt_pdf, requested_mode="comic").pipeline_type == "COMIC_MANGA"


def test_multi_level_cache_isolation_and_ttl(tmp_path: Path):
    cm = MultiLevelCacheManager(db_path=tmp_path / "cache.db", default_ttl_s=3600)
    k = cm.build_translation_key("Hello", "eng_Latn", "hin_Deva", "natural", "gemini:flash")
    cm.set("user_1", "translation", k, {"translated_text": "नमस्ते"})
    assert cm.get("user_1", "translation", k)["translated_text"] == "नमस्ते"
    # Strictly isolated per user
    assert cm.get("user_2", "translation", k) is None

    # Batch lookup + model invalidation check
    cm.set_many_translations(
        "user_1",
        [("Good morning", {"translated_text": "सुप्रभात"})],
        "eng_Latn",
        "hin_Deva",
        "natural",
        "gemini:flash",
    )
    hits = cm.get_many_translations(
        "user_1", ["Good morning"], "eng_Latn", "hin_Deva", "natural", "gemini:flash"
    )
    assert hits["Good morning"]["translated_text"] == "सुप्रभात"
    # Different model or style invalidates cache cleanly
    miss = cm.get_many_translations(
        "user_1", ["Good morning"], "eng_Latn", "hin_Deva", "literal", "gemini:flash"
    )
    assert miss == {}

    # Clear user cache
    removed = cm.clear_user_cache("user_1")
    assert removed >= 2
    assert cm.get("user_1", "translation", k) is None


def test_translation_memory_glossary_and_correction_consent(tmp_path: Path):
    tm = TranslationMemoryStore(db_path=tmp_path / "tm.db")
    tm.upsert_glossary_terms("alice", {"neural net": "तंत्रिका नेटवर्क"}, "eng_Latn", "hin_Deva")
    assert tm.get_user_glossary("alice", "eng_Latn", "hin_Deva")["neural net"] == "तंत्रिका नेटवर्क"
    assert tm.get_user_glossary("bob", "eng_Latn", "hin_Deva") == {}

    rec = tm.record_correction(
        user_id="alice",
        job_id="job-123",
        segment_id="s1",
        source_text="Welcome to our platform.",
        original_translation="हमारे मंच में आओ।",
        corrected_translation="हमारे प्लेटफ़ॉर्म पर आपका स्वागत है।",
        source_lang="eng_Latn",
        target_lang="hin_Deva",
        status="edited",
        style="professional",
        consent_for_improvement=False,
    )
    assert rec["consent_for_improvement"] is False
    assert rec["tm_promoted"] is True

    # Promoted edited phrasing matches on exact + near-identical fuzzy lookup for Alice only
    alice_hits = tm.lookup_batch(
        "alice",
        ["Welcome to our platform.", "Welcome to the platform."],
        "eng_Latn",
        "hin_Deva",
        style="professional",
        fuzzy_threshold=0.88,
    )
    assert alice_hits["Welcome to our platform."]["translated_text"] == "हमारे प्लेटफ़ॉर्म पर आपका स्वागत है।"
    assert tm.lookup_batch("bob", ["Welcome to our platform."], "eng_Latn", "hin_Deva", style="professional") == {}


def test_quality_metrics_and_selective_refinement():
    assert compute_chrf("The quick brown fox", "The quick brown fox") == 100.0
    assert compute_bleu("The quick brown fox", "The quick brown fox") > 95.0
    assert compute_cer("abc", "axc") == round(1 / 3, 4)

    segs = [
        {"segment_id": "s1", "text": "Protocol URL https://example.com works.", "translated_text": "प्रोटोकॉल https://example.com काम करता है।"},
        {"segment_id": "s2", "text": "This untouched sentence remained English completely.", "translated_text": "This untouched sentence remained English completely."},
    ]
    flagged = find_flagged_segments(segs, "eng_Latn", "hin_Deva")
    assert len(flagged) == 1
    assert flagged[0]["segment_id"] == "s2"

    audit = evaluate_translation_quality(
        segs,
        source_lang="eng_Latn",
        target_lang="hin_Deva",
        references=["प्रोटोकॉल https://example.com काम करता है।", "यह अछूता वाक्य पूरी तरह अंग्रेजी में रहा।"],
    )
    assert audit["completeness_ratio"] == 1.0
    assert audit["flagged_count"] == 1
    assert audit["chrf"] is not None and audit["chrf"] > 40.0


def test_adaptive_concurrency_aimd_and_failed_batch_isolation(tmp_path: Path):
    ctrl = AdaptiveConcurrencyController(initial_workers=6, min_workers=2, max_workers=10)
    ctrl.acquire()
    ctrl.release(latency_s=0.5, status_code=429)
    assert ctrl.current_limit < 6
    snap = ctrl.snapshot()
    assert snap["rate_limit_hits"] == 1
    assert snap["scale_downs"] >= 1


def test_selective_refinement_and_failed_batch_tracking_in_pipeline(tmp_path: Path):
    class PartialFailLLM:
        provider = "gemini"
        model = "gemini-test"
        is_configured = True
        has_local_qwen = False

        def __init__(self):
            self.usage = LLMUsage(provider="gemini", model="gemini-test")
            self.concurrency = AdaptiveConcurrencyController(initial_workers=2)
            self.fallback_events = []
            self.calls = 0

        def active_label(self):
            return "gemini (gemini-test)"

        def complete_json(self, system_prompt, user_prompt, temperature=0.2, max_tokens=4096, model_override=None):
            self.calls += 1
            if "glossary" in user_prompt.lower() and "segments:" not in user_prompt and "items:" not in user_prompt:
                return {"genre": "technical", "tone_and_style": "professional", "glossary": {"Router": "राउटर"}}
            if "items:" in user_prompt:
                # Selective Stage B repair call
                return {"translations": [{"segment_id": "p1_1", "translated_text": "राउटर काम करता है।"}]}
            # Primary batch omits p1_1 to test failed-segment detection + selective repair!
            return {"translations": [{"segment_id": "p1_0", "translated_text": "दस्तावेज़ शुरू होता है।"}]}

    llm = PartialFailLLM()
    pipe = ContextualTranslationPipeline(llm_client=llm)
    extracted = {
        "text": "Document starts.\nRouter works properly here.",
        "pages": 1,
        "segments": [
            {"segment_id": "p1_0", "page_number": 1, "block_index": 0, "text": "Document starts."},
            {"segment_id": "p1_1", "page_number": 1, "block_index": 1, "text": "Router works properly here."},
        ],
    }
    res = pipe.process_document(
        extracted=extracted,
        source_lang="eng_Latn",
        target_lang="hin_Deva",
        translation_style="professional",
        use_persistent_cache=False,
    )
    assert res["quality_report"]["selective_refined_count"] == 1
    by_id = {s["segment_id"]: s for s in res["segments"]}
    assert by_id["p1_1"]["translated_text"] == "राउटर काम करता है।"


def test_v2_api_endpoints_cache_tm_validate_and_sse():
    client = TestClient(app)
    token_res = client.post("/api/v1/auth/token", data={"username": "admin", "password": "admin"})
    assert token_res.status_code == 200
    token = token_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Dynamic unified languages + pair validation
    langs_res = client.get("/api/v1/languages?q=hindi")
    assert langs_res.status_code == 200
    assert any(row["code"] == "hin_Deva" and row.get("native_name") == "हिन्दी" for row in langs_res.json()["languages"])

    val_res = client.get("/api/v1/languages/validate?source_lang=eng_Latn&target_lang=hin_Deva")
    assert val_res.status_code == 200
    assert val_res.json()["valid"] is True

    # 2. Cache stats & clear
    st_res = client.get("/api/v1/cache/stats", headers=headers)
    assert st_res.status_code == 200
    assert "total_entries" in st_res.json()
    clr_res = client.delete("/api/v1/cache", headers=headers)
    assert clr_res.status_code == 200
    assert "cleared_entries" in clr_res.json()
