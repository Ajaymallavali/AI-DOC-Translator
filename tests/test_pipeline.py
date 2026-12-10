"""Unit tests for language detection, extraction, context pipeline, and output generation."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from reportlab.pdfgen import canvas

from app.services.contextual_pipeline import ContextualTranslationPipeline
from app.services.extractor import extract_document
from app.services.languages import detect_language, resolve_language_code
from app.services.layout_output import _write_minimal_docx_fallback, generate_outputs


def test_language_detection_and_resolution():
    assert resolve_language_code("hi") == "hin_Deva"
    assert resolve_language_code("Telugu") == "tel_Telu"
    assert resolve_language_code("en") == "eng_Latn"

    assert detect_language("नमस्ते दोस्त, यह एक किताब का पहला अध्याय है।") == "hin_Deva"
    assert detect_language("నమస్కారం, ఇది ఒక తెలుగు కథ పుస్తకం.") == "tel_Telu"
    assert detect_language("This is an English adventure comic book.") == "eng_Latn"


def test_pdf_extraction_with_bboxes(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    c = canvas.Canvas(str(pdf_path))
    c.drawString(72, 760, "Episode 1: Mystery")
    c.drawString(72, 720, "Where did the ancient scroll go?")
    c.showPage()
    c.save()

    extracted = extract_document(str(pdf_path))
    assert extracted["pages"] == 1
    assert extracted["method"] in {"pymupdf", "pdf-stream-fallback"}
    assert "Mystery" in extracted["text"]
    assert len(extracted["segments"]) >= 1
    assert all(seg["bbox"] and len(seg["bbox"]) == 4 for seg in extracted["segments"])


def test_docx_extraction_fallback(tmp_path: Path):
    docx_path = tmp_path / "sample.docx"
    _write_minimal_docx_fallback(
        dest_docx=docx_path,
        title="Comic Script",
        segments=[
            {"translated_text": "Scene One", "is_heading": True},
            {"translated_text": "Hero enters the village.", "is_heading": False},
        ],
        summary=None,
        include_explanations=False,
    )

    extracted = extract_document(str(docx_path))
    assert "Comic Script" in extracted["text"]
    assert "Hero enters the village." in extracted["text"]
    assert len(extracted["segments"]) == 3


def test_contextual_pipeline_heuristic_zero_key_mode():
    from unittest.mock import patch

    extracted = {
        "text": "Ravi : Hello , my friend !\nMeera : Let us read this comic !",
        "pages": 1,
        "method": "pymupdf",
        "ocr_pages": [],
        "warnings": [],
        "segments": [
            {"segment_id": "p1_b0", "page_number": 1, "text": "Ravi : Hello , my friend !", "bbox": [50, 50, 260, 85], "font_size": 12, "is_heading": False},
            {"segment_id": "p1_b1", "page_number": 1, "text": "Meera : Let us read this comic !", "bbox": [50, 100, 280, 135], "font_size": 12, "is_heading": False},
        ],
    }

    fake_llm = MagicMock()
    fake_llm.is_configured = False
    fake_llm.usage.to_dict.return_value = {
        "provider": "none",
        "model": "none",
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }

    with patch("app.services.translator.FreeTranslatorFallback.translate_batch", return_value=["रवि : नमस्ते , मेरे दोस्त !", "मीरा : आइए यह कॉमिक पढ़ें !"]):
        pipeline = ContextualTranslationPipeline(llm_client=fake_llm)
        result = pipeline.process_document(
            extracted=extracted,
            source_lang="eng_Latn",
            target_lang="hin_Deva",
            document_type="auto",
            include_explanations=False,
        )

    assert result["context_profile"]["llm_used"] is False
    assert result["context_profile"]["genre"] == "comic"
    assert "Ravi" in result["context_profile"]["characters_and_entities"]
    assert result["segments"][0]["translated_text"] == "रवि: नमस्ते, मेरे दोस्त!"


def test_contextual_pipeline_comic_with_translation_memory(tmp_path: Path):
    fake_llm = MagicMock()
    fake_llm.is_configured = True
    fake_llm.usage.to_dict.return_value = {
        "provider": "anthropic",
        "model": "claude-sonnet-4-5",
        "calls": 2,
        "input_tokens": 200,
        "output_tokens": 150,
        "total_tokens": 350,
    }

    def _complete_json(system_prompt: str, user_prompt: str, **kwargs):
        if '"characters_and_entities"' in user_prompt:
            return {
                "genre": "comic",
                "subject_summary": "A lighthearted adventure comic.",
                "target_audience": "all ages",
                "tone_and_style": "punchy comic dialogue",
                "characters_and_entities": ["Arjun"],
                "glossary": {"अरे वाह!": "Whoa!"},
                "translation_guidelines": "Keep speech bubbles crisp and expressive.",
            }
        marker = "segments:\n"
        segs = json.loads(user_prompt[user_prompt.find(marker) + len(marker) :])
        return {
            "translations": [
                {
                    "segment_id": s["segment_id"],
                    "translated_text": "Whoa!" if "अरे वाह" in s["text"] else "Arjun: Look at that sky!",
                    "explanation": None,
                }
                for s in segs
            ]
        }

    fake_llm.complete_json.side_effect = _complete_json

    extracted = {
        "text": "अरे वाह!\nअर्जुन: उस आसमान को देखो!\nअरे वाह!",
        "pages": 1,
        "method": "pymupdf",
        "ocr_pages": [],
        "warnings": [],
        "segments": [
            {"segment_id": "p1_b0", "page_number": 1, "text": "अरे वाह!", "bbox": [50, 50, 200, 90], "font_size": 12, "is_heading": False},
            {"segment_id": "p1_b1", "page_number": 1, "text": "अर्जुन: उस आसमान को देखो!", "bbox": [50, 110, 300, 150], "font_size": 11, "is_heading": False},
            {"segment_id": "p1_b2", "page_number": 1, "text": "अरे वाह!", "bbox": [50, 170, 200, 210], "font_size": 12, "is_heading": False},
        ],
    }

    pipeline = ContextualTranslationPipeline(llm_client=fake_llm)
    result = pipeline.process_document(
        extracted=extracted,
        source_lang="auto",
        target_lang="eng_Latn",
        document_type="comic",
        include_explanations=False,
    )

    assert result["source_lang"] == "hin_Deva"
    assert result["target_lang"] == "eng_Latn"
    assert result["context_profile"]["genre"] == "comic"
    assert len(result["segments"]) == 3
    assert result["segments"][0]["translated_text"] == "Whoa!"
    assert result["segments"][2]["translated_text"] == "Whoa!"
    assert result["segments"][1]["explanation"] is None

    # Verify PDF + DOCX + TXT output generation
    src_pdf = tmp_path / "comic.pdf"
    c = canvas.Canvas(str(src_pdf))
    c.drawString(50, 750, "Test block 1")
    c.drawString(50, 710, "Test block 2")
    c.showPage()
    c.save()

    outputs = generate_outputs(
        job_id="unit-test-job",
        source_path=str(src_pdf),
        original_filename="comic.pdf",
        pipeline_result=result,
        output_mode="preserve_layout",
        include_explanations=False,
    )
    assert outputs["pdf"].endswith(".pdf")
    assert outputs["docx"].endswith(".docx")
    assert outputs["txt"].endswith(".txt")


def test_checkpoint_resume_skips_completed_segments():
    fake_llm = MagicMock()
    fake_llm.is_configured = True
    fake_llm.usage.to_dict.return_value = {
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "calls": 1,
        "input_tokens": 50,
        "output_tokens": 40,
        "total_tokens": 90,
    }

    calls_seen: list[list[str]] = []

    def _complete_json(system_prompt: str, user_prompt: str, **kwargs):
        marker = "segments:\n"
        segs = json.loads(user_prompt[user_prompt.find(marker) + len(marker) :])
        calls_seen.append([s["segment_id"] for s in segs])
        return {
            "translations": [
                {"segment_id": s["segment_id"], "translated_text": f"Translated {s['segment_id']}", "explanation": None}
                for s in segs
            ]
        }

    fake_llm.complete_json.side_effect = _complete_json

    extracted = {
        "text": "Line 1\nLine 2",
        "pages": 1,
        "segments": [
            {"segment_id": "s1", "page_number": 1, "text": "Line 1", "bbox": None, "font_size": 11, "is_heading": False},
            {"segment_id": "s2", "page_number": 1, "text": "Line 2", "bbox": None, "font_size": 11, "is_heading": False},
        ],
    }

    checkpoint = {
        "context_profile": {"llm_used": True, "genre": "novel", "glossary": {}, "characters_and_entities": []},
        "translated_by_id": {
            "s1": {"segment_id": "s1", "page_number": 1, "text": "Line 1", "translated_text": "Cached Line 1", "explanation": None}
        },
    }
    saved_checkpoints: list[dict] = []

    pipeline = ContextualTranslationPipeline(llm_client=fake_llm)
    res = pipeline.process_document(
        extracted=extracted,
        source_lang="eng_Latn",
        target_lang="hin_Deva",
        checkpoint_data=checkpoint,
        checkpoint_cb=saved_checkpoints.append,
    )

    assert calls_seen == [["s2"]]
    assert res["segments"][0]["translated_text"] == "Cached Line 1"
    assert res["segments"][1]["translated_text"] == "Translated s2"
    assert len(saved_checkpoints) == 1


def test_sample_box_colors_light_and_dark():
    from types import SimpleNamespace
    from app.services.layout_output import _sample_box_colors

    class FakePix:
        def __init__(self, rgb):
            self.width = 400
            self.height = 400
            self._rgb = rgb

        def pixel(self, x, y):
            return self._rgb

    rect = SimpleNamespace(x0=20, y0=20, x1=180, y1=80)

    # Light yellow comic speech bubble -> dark text
    bg_light, hex_light, _ = _sample_box_colors(FakePix((254, 240, 138)), rect)
    assert hex_light == "#111827"
    assert round(bg_light[0], 2) == round(254 / 255.0, 2)
    assert round(bg_light[2], 2) == round(138 / 255.0, 2)

    # Dark navy caption box -> light text
    bg_dark, hex_dark, _ = _sample_box_colors(FakePix((15, 23, 42)), rect)
    assert hex_dark == "#f8fafc"
    assert round(bg_dark[0], 2) == round(15 / 255.0, 2)


def test_ocr_dual_and_auto_language_selection(monkeypatch):
    import io
    from PIL import Image
    from app.services.extractor import _ocr_pdf_page

    img_buf = io.BytesIO()
    Image.new("RGB", (200, 80), "white").save(img_buf, format="PNG")
    png_bytes = img_buf.getvalue()

    class FakePix:
        def tobytes(self, fmt="png"):
            return png_bytes

    class FakePage:
        def get_pixmap(self, dpi=200):
            return FakePix()

    seen_langs: list[str] = []

    class FakePytesseract:
        class Output:
            DICT = "dict"

        class TesseractError(Exception):
            pass

        class TesseractNotFoundError(Exception):
            pass

        class pytesseract:
            tesseract_cmd = ""

        @staticmethod
        def get_languages(config=""):
            return ["eng", "hin", "osd", "tel"]

        @staticmethod
        def image_to_data(img, lang="eng", output_type=None):
            seen_langs.append(lang)
            if lang == "hin+eng":
                raise FakePytesseract.TesseractError("missing combined pack")
            return {
                "text": ["Namaste"],
                "conf": ["95"],
                "block_num": [1],
                "par_num": [1],
                "left": [10],
                "top": [10],
                "width": [80],
                "height": [20],
            }

    import sys
    monkeypatch.setitem(sys.modules, "pytesseract", FakePytesseract)

    # 1. Explicit Hindi falls back cleanly from hin+eng -> hin
    segs_hi, ok_hi, _ = _ocr_pdf_page(FakePage(), 1, source_lang="hin_Deva")
    assert ok_hi is True
    assert seen_langs[:2] == ["hin+eng", "hin"]
    assert segs_hi[0]["text"] == "Namaste"

    # 2. Auto language detects installed packs -> eng+hin+tel
    seen_langs.clear()
    segs_auto, ok_auto, _ = _ocr_pdf_page(FakePage(), 1, source_lang="auto")
    assert ok_auto is True
    assert seen_langs == ["eng+hin+tel"]
    assert segs_auto[0]["source"] == "ocr"


def test_ollama_uses_smaller_reliable_batches():
    fake_llm = MagicMock()
    fake_llm.is_configured = True
    fake_llm.provider = "ollama"
    fake_llm.model = "qwen2.5:3b"
    fake_llm.usage.to_dict.return_value = {
        "provider": "ollama",
        "model": "qwen2.5:3b",
        "calls": 2,
        "input_tokens": 100,
        "output_tokens": 80,
        "total_tokens": 180,
    }

    batch_sizes: list[int] = []

    def _complete_json(system_prompt: str, user_prompt: str, **kwargs):
        if '"characters_and_entities"' in user_prompt:
            return {"genre": "novel", "glossary": {}, "characters_and_entities": []}
        marker = "segments:\n"
        segs = json.loads(user_prompt[user_prompt.find(marker) + len(marker) :])
        batch_sizes.append(len(segs))
        return {
            "translations": [
                {"segment_id": s["segment_id"], "translated_text": f"T:{s['segment_id']}", "explanation": None}
                for s in segs
            ]
        }

    fake_llm.complete_json.side_effect = _complete_json

    segments = [
        {"segment_id": f"s{i}", "page_number": 1, "text": f"Sentence number {i}.", "bbox": None, "font_size": 11, "is_heading": False}
        for i in range(12)
    ]
    extracted = {"text": "\n".join(s["text"] for s in segments), "pages": 1, "segments": segments}

    pipeline = ContextualTranslationPipeline(llm_client=fake_llm)
    res = pipeline.process_document(extracted=extracted, source_lang="eng_Latn", target_lang="hin_Deva")

    assert batch_sizes == [8, 4]
    assert len(res["segments"]) == 12


def test_expected_script_matches_and_llm_echo_fallback():
    from unittest.mock import patch
    from app.services.languages import expected_script_matches, resolve_language_code, nllb_to_iso

    # Newly added regional & custom languages resolve cleanly
    assert resolve_language_code("Bhojpuri") == "bho_Deva"
    assert resolve_language_code("Konkani") == "kok_Deva"
    assert resolve_language_code("Tulu") == "tcy_Knda"
    assert resolve_language_code("Klingon") == "Klingon"
    assert nllb_to_iso("bho_Deva") == "bho"
    assert nllb_to_iso("Japanese") == "ja"

    # Script match helper catches non-Latin vs English echoes
    assert expected_script_matches("नमस्ते दुनिया", "hin_Deva") is True
    assert expected_script_matches("Hello world in English only", "hin_Deva") is False
    assert expected_script_matches("హలో ప్రపంచం", "tel_Telu") is True
    assert expected_script_matches("Only ASCII text here", "tel_Telu") is False
    assert expected_script_matches("Bonjour tout le monde", "fra_Latn") is True
    assert expected_script_matches("こんにちは世界", "jpn_Jpan") is True

    extracted = {
        "pages": 1,
        "extraction_method": "pdf_text",
        "ocr_pages": [],
        "text": "This long English sentence must not come back untouched.\nAnother sentence.",
        "segments": [
            {"segment_id": "s1", "page_number": 1, "text": "This long English sentence must not come back untouched."},
            {"segment_id": "s2", "page_number": 1, "text": "Another sentence."},
        ],
    }

    fake_llm = MagicMock()
    fake_llm.is_configured = True
    fake_llm.provider = "ollama"
    fake_llm.usage.to_dict.return_value = {"provider": "ollama", "model": "qwen2.5:3b", "calls": 1}

    def fake_complete_json(system_prompt, user_prompt, temperature=0.2, max_tokens=2048):
        if "glossary" in user_prompt and "segments:" not in user_prompt:
            return {
                "genre": "general",
                "tone_and_style": "neutral",
                "subject_summary": "Greeting test.",
                "characters_and_entities": [],
                "glossary": {},
            }
        # Intentionally echo English source untouched on s1 -> triggers fallback
        return {
            "translations": [
                {"segment_id": "s1", "translated_text": "This long English sentence must not come back untouched.", "explanation": None},
                {"segment_id": "s2", "translated_text": "दूसरा वाक्य।", "explanation": None},
            ]
        }

    fake_llm.complete_json.side_effect = fake_complete_json
    pipeline = ContextualTranslationPipeline(llm_client=fake_llm)

    preview = pipeline.analyze_document_preview(
        extracted=extracted,
        target_lang="hin_Deva",
        custom_instructions="Use simple everyday Hindi.",
    )
    assert preview["segment_count"] == 2
    assert preview["recommended_genre"] == "general"

    with patch("app.services.translator.FreeTranslatorFallback.translate_batch", return_value=["यह लंबा अंग्रेजी वाक्य अनुवादित है।"]) as mock_fb:
        res = pipeline.process_document(
            extracted=extracted,
            source_lang="eng_Latn",
            target_lang="hin_Deva",
            custom_instructions="Use simple everyday Hindi.",
        )

    assert mock_fb.called
    assert res["segments"][0]["translated_text"] == "यह लंबा अंग्रेजी वाक्य अनुवादित है।"
    assert res["segments"][1]["translated_text"] == "दूसरा वाक्य।"


def test_document_ai_agent_map_reduce_and_crash_resilience():
    from app.services.agent_engine import DocumentAIAgent

    # Long document forcing hierarchical Map-Reduce chunking
    long_segments = [
        {"segment_id": f"s{i}", "page_number": (i // 20) + 1, "text": f"Section {i}: Important operational finding number {i} for the annual review."}
        for i in range(180)
    ]
    extracted = {
        "pages": 9,
        "text": "\n".join(s["text"] for s in long_segments),
        "segments": long_segments,
    }

    fake_llm = MagicMock()
    fake_llm.is_configured = True
    fake_llm.provider = "ollama"
    fake_llm.complete_text.return_value = "- Key map takeaway bullet"
    fake_llm.complete_json.return_value = {
        "headline": "Annual Review Executive Brief",
        "executive_summary": "All operational findings were synthesized cleanly across 9 pages.",
        "key_points": ["Finding 1 reviewed", "Finding 2 verified", "Action plan aligned"],
        "action_items": ["Finalize quarterly review"],
        "entities": ["Annual Review"],
        "answer": "All sections processed smoothly.",
    }

    agent = DocumentAIAgent(llm_client=fake_llm)
    plan = agent.build_plan(
        extracted=extracted,
        requested_action="auto",
        target_lang="eng_Latn",
        goal="Give me study notes for this report",
    )
    assert plan.action == "summarize_only"
    assert plan.summary_style == "study_notes"

    summary = agent.summarize_document(
        extracted=extracted,
        source_lang=plan.source_lang,
        target_lang=plan.target_lang,
        summary_style=plan.summary_style,
        goal="Give me study notes for this report",
    )
    assert fake_llm.complete_text.call_count >= 2
    assert summary["llm_used"] is True
    assert summary["style"] == "study_notes"
    assert "Annual Review Executive Brief" in summary["formatted_text"]
    assert len(summary["trace"]) >= 2


def test_large_1500_page_scale_and_checkpoint_throttling():
    import pytest
    from app.core.config import settings

    assert settings.MAX_DOCUMENT_PAGES >= 1500
    assert settings.MAX_DOCUMENT_CHARS >= 5_000_000
    assert settings.MAX_FILE_SIZE_MB >= 250

    # Verify 1,500 pages is accepted and checkpoints are throttled cleanly (~25 saves max instead of per-batch)
    segments = [
        {"segment_id": f"s{i}", "page_number": (i % 1500) + 1, "text": f"Paragraph number {i} for large book translation."}
        for i in range(420)  # 420 unique lines -> 53 Ollama batches (8 per batch)
    ]
    extracted_1500 = {
        "pages": 1500,
        "text": "\n".join(s["text"] for s in segments),
        "segments": segments,
    }

    fake_llm = MagicMock()
    fake_llm.is_configured = True
    fake_llm.provider = "ollama"
    fake_llm.usage.to_dict.return_value = {"provider": "ollama", "model": "qwen2.5:3b", "calls": 53}

    def _complete_json(system_prompt, user_prompt, **kwargs):
        if "segments:" not in user_prompt:
            return {"genre": "novel", "tone_and_style": "natural", "subject_summary": "Large book.", "characters_and_entities": [], "glossary": {}}
        marker = "segments:\n"
        segs = json.loads(user_prompt[user_prompt.find(marker) + len(marker) :])
        return {
            "translations": [
                {"segment_id": s["segment_id"], "translated_text": f"अनुवाद {s['segment_id']}", "explanation": None}
                for s in segs
            ]
        }

    fake_llm.complete_json.side_effect = _complete_json
    checkpoints_saved: list[dict] = []

    pipeline = ContextualTranslationPipeline(llm_client=fake_llm)
    res = pipeline.process_document(
        extracted=extracted_1500,
        source_lang="eng_Latn",
        target_lang="hin_Deva",
        checkpoint_cb=checkpoints_saved.append,
    )
    assert len(res["segments"]) == 420
    # 53 batches -> checkpoint_interval=2 -> ~27 saves instead of 53
    assert 1 <= len(checkpoints_saved) <= 30

    # Pages above MAX_DOCUMENT_PAGES (e.g., 1501) raise a clear validation ValueError
    extracted_over = {**extracted_1500, "pages": settings.MAX_DOCUMENT_PAGES + 1}
    with pytest.raises(ValueError, match="pages"):
        pipeline.process_document(
            extracted=extracted_over,
            source_lang="eng_Latn",
            target_lang="hin_Deva",
        )


def test_ai_source_language_detection_from_hints_and_text():
    from app.services.languages import detect_language_from_hints

    # Font & metadata hints identify non-Latin PDFs even with zero OCR text
    assert detect_language_from_hints(font_names=["YuMincho-Regular"])[0] == "jpn_Jpan"
    assert detect_language_from_hints(font_names=["Mangal"])[0] == "hin_Deva"
    assert detect_language_from_hints(filename="naruto_manga_vol1.pdf")[0] == "jpn_Jpan"

    # AI context preview refines Devanagari script accurately (e.g. Marathi vs Hindi)
    extracted = {
        "pages": 1,
        "method": "pymupdf",
        "text": "मराठी भाषेतील ही एक सुंदर कथा आहे आणि गावातील लोक आनंदाने राहतात.",
        "segments": [
            {
                "segment_id": "s1",
                "page_number": 1,
                "text": "मराठी भाषेतील ही एक सुंदर कथा आहे आणि गावातील लोक आनंदाने राहतात.",
            }
        ],
    }
    fake_llm = MagicMock()
    fake_llm.is_configured = True
    fake_llm.provider = "ollama"
    fake_llm.complete_json.return_value = {
        "detected_source_language": "mar_Deva",
        "language_confidence": "high",
        "language_reason": "Recognized Marathi vocabulary and grammar.",
        "genre": "novel",
        "subject_summary": "A short Marathi story.",
        "characters_and_entities": [],
        "glossary": {},
    }
    pipeline = ContextualTranslationPipeline(llm_client=fake_llm)
    preview = pipeline.analyze_document_preview(extracted=extracted, target_lang="eng_Latn")
    assert preview["detected_language"] == "mar_Deva"
    assert preview["detected_language_name"] == "Marathi"
    assert preview["detection_method"] == "ai_engine"


def test_manga_reading_order_and_vision_ocr_fallback():
    import io
    from PIL import Image
    from app.services.extractor import _ocr_pdf_page, _sort_blocks_reading_order

    # 1. Manga RTL reading order: Top-Right -> Top-Left -> Bottom-Right -> Bottom-Left
    bubbles = [
        {"text": "bottom-left", "bbox": [50.0, 420.0, 180.0, 500.0]},
        {"text": "top-left", "bbox": [60.0, 40.0, 170.0, 120.0]},
        {"text": "top-right", "bbox": [350.0, 40.0, 480.0, 120.0]},
        {"text": "bottom-right", "bbox": [340.0, 420.0, 490.0, 500.0]},
    ]
    rtl_ordered = [b["text"] for b in _sort_blocks_reading_order(bubbles, "jpn_Jpan")]
    assert rtl_ordered == ["top-right", "top-left", "bottom-right", "bottom-left"]

    ltr_ordered = [b["text"] for b in _sort_blocks_reading_order(bubbles, "eng_Latn")]
    assert ltr_ordered == ["top-left", "top-right", "bottom-left", "bottom-right"]

    # 2. Vision AI OCR fallback extracts scanned manga bubbles cleanly when Tesseract is missing
    img = Image.new("RGB", (500, 700), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    class FakeRect:
        width = 500.0
        height = 700.0

    class FakePix:
        def tobytes(self, fmt="png"):
            return png_bytes

    class FakePage:
        rect = FakeRect()
        def get_pixmap(self, dpi=200):
            return FakePix()

    fake_vision = MagicMock()
    fake_vision.supports_vision = True
    fake_vision.complete_json_with_image.return_value = {
        "blocks": [
            {"text": "あの鳥がか？", "box_2d": [50, 100, 150, 300], "kind": "dialogue"},
            {"text": "きっとあいつらだわ！", "box_2d": [45, 700, 145, 900], "kind": "dialogue"},
        ]
    }
    state = {
        "tesseract_ok": False,
        "vision_client": fake_vision,
        "rapidocr_attempted": True,
        "rapidocr_reader": None,
        "winocr_checked": True,
        "winocr_tag": None,
    }
    segs, ok, warn = _ocr_pdf_page(FakePage(), 1, source_lang="jpn_Jpan", ocr_state=state)
    assert ok is True
    assert warn is None
    assert len(segs) == 2
    assert segs[0]["source"] == "vision_ocr"
    # Japanese RTL puts right-side bubble first
    assert segs[0]["text"] == "きっとあいつらだわ！"
    assert segs[1]["text"] == "あの鳥がか？"
    assert segs[0]["bbox"] == [350.0, 31.5, 450.0, 101.5]
    assert fake_vision.complete_json_with_image.call_args.kwargs["mime_type"] == "image/jpeg"


def test_gemini_vision_retry_json_mode_and_token_accounting(monkeypatch):
    from app.services.llm_client import LLMClient
    from app.core.config import settings

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key-123")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")

    calls_payload = []

    class FakeResp:
        def __init__(self, status_code, body, text=""):
            self.status_code = status_code
            self._body = body
            self.text = text

        def json(self):
            return self._body

    class FakeHttpxClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, headers=None):
            calls_payload.append(json)
            if len(calls_payload) == 1:
                return FakeResp(429, {}, text="rate limit")
            return FakeResp(
                200,
                {
                    "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 45},
                    "candidates": [{"content": {"parts": [{"text": '{"blocks": []}'}]}}],
                },
            )

    monkeypatch.setattr("app.services.llm_client.httpx.Client", FakeHttpxClient)
    monkeypatch.setattr("app.services.llm_client.time.sleep", lambda *_args: None)
    from app.services.llm_client import reset_provider_cooldowns
    reset_provider_cooldowns()

    client = LLMClient()
    assert client.provider == "gemini"
    assert client.supports_vision is True
    out = client.complete_json_with_image(
        system_prompt="OCR",
        user_prompt="Extract",
        image_bytes=b"\xff\xd8\xff\xe0dummyjpg",
        mime_type="image/jpeg",
    )
    assert out == {"blocks": []}
    assert len(calls_payload) == 2
    assert calls_payload[0]["generationConfig"]["responseMimeType"] == "application/json"
    assert client.usage.calls == 1
    assert client.usage.input_tokens == 120
    assert client.usage.output_tokens == 45


def test_truncated_json_salvage_nested_boxes_and_ocr_progress(tmp_path):
    from reportlab.pdfgen import canvas
    from app.services.llm_client import extract_json_object
    from app.services.extractor import _ocr_page_vision, extract_document

    # 1. Truncated JSON array recovers completed bubble objects cleanly
    truncated = '{"blocks": [{"text": "Hello", "box_2d": [10, 20, 100, 200]}, {"text": "World", "box_2d": [200, 300, 400, 500]}, {"text": "cut off'
    salvaged = extract_json_object(truncated)
    assert len(salvaged["blocks"]) == 2
    assert salvaged["blocks"][1]["text"] == "World"

    # 2. Nested box_2d list & non-numeric values do not crash Vision OCR
    fake_vision = MagicMock()
    fake_vision.complete_json_with_image.return_value = {
        "blocks": [
            {"text": "Bubble 1", "box_2d": [[50, 100, 150, 300]], "kind": "dialogue"},
            {"text": "Bad box", "box_2d": ["not_a_number", 0, 10, 20], "kind": "dialogue"},
        ]
    }
    segs, warn = _ocr_page_vision(
        vision_client=fake_vision,
        image_bytes=b"\xff\xd8\xff\xe0",
        page_num=1,
        page_width=500.0,
        page_height=700.0,
        source_lang="jpn_Jpan",
    )
    assert warn is None
    assert len(segs) == 1
    assert segs[0]["text"] == "Bubble 1"
    assert segs[0]["bbox"] == [50.0, 35.0, 150.0, 105.0]

    # 3. extract_document emits live OCR progress (5%..14%) & resumes cleanly from ocr_resume
    pdf_file = tmp_path / "multi.pdf"
    c = canvas.Canvas(str(pdf_file))
    for i in range(1, 5):
        c.drawString(72, 740, f"Page {i} readable content line.")
        c.showPage()
    c.save()

    seen_progress = []
    saved_ocr_cp = []
    res_full = extract_document(
        str(pdf_file),
        progress_cb=lambda pct, st, msg: seen_progress.append((pct, msg)),
        ocr_checkpoint_cb=saved_ocr_cp.append,
    )
    assert res_full["pages"] == 4
    assert len(seen_progress) == 4
    assert all(5 <= p <= 14 for p, _ in seen_progress)
    assert len(saved_ocr_cp) >= 1

    # Resume skipping pages 1-2
    res_resumed = extract_document(
        str(pdf_file),
        ocr_resume={
            "last_page": 2,
            "segments": res_full["segments"][:2],
            "pages_meta": res_full["pages_meta"][:2],
            "ocr_pages": [],
        },
    )
    assert len(res_resumed["segments"]) == len(res_full["segments"])


def test_comic_sfx_bubble_color_and_short_japanese_echo_guard(monkeypatch):
    import fitz
    from app.services.layout_output import _sample_box_colors
    from app.services.translator import FreeTranslatorFallback

    class _BubblePix:
        width = 100
        height = 100

        def pixel(self, x: int, y: int):
            if x <= 14 or x >= 86 or y <= 14 or y >= 86:
                return (25, 45, 95)
            if x in (40, 50) and 30 <= y <= 70:
                return (10, 10, 10)
            return (250, 250, 250)

    fill_rgb, text_hex, text_rgb = _sample_box_colors(_BubblePix(), fitz.Rect(10, 10, 90, 90))
    assert all(ch >= 0.85 for ch in fill_rgb)
    assert text_hex == "#111827"
    assert text_rgb[0] < 0.2

    fake_llm = MagicMock()
    fake_llm.is_configured = True
    fake_llm.usage.to_dict.return_value = {
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "calls": 2,
        "input_tokens": 50,
        "output_tokens": 20,
        "total_tokens": 70,
    }

    def _complete_json(system_prompt: str, user_prompt: str, **kwargs):
        if "context" in system_prompt.lower() and "segments:\n" not in user_prompt:
            return {
                "genre": "comic",
                "tone": "energetic",
                "summary": "Manga action scene.",
                "glossary": {},
                "characters_and_entities": [],
            }
        return {
            "translations": [
                {"segment_id": "s1", "translated_text": "パッ", "explanation": None},
                {"segment_id": "s2", "translated_text": "ダメだ", "explanation": None},
                {"segment_id": "s3", "translated_text": "Look out!", "explanation": None},
            ]
        }

    fake_llm.complete_json.side_effect = _complete_json

    fallback_calls: list[list[str]] = []
    monkeypatch.setattr(FreeTranslatorFallback, "is_available", property(lambda self: True))

    def _fake_translate_batch(self, texts: list[str], source_lang: str, target_lang: str) -> list[str]:
        fallback_calls.append(list(texts))
        mapping = {"パッ": "POOF!", "ダメだ": "No good!"}
        return [mapping.get(t, t) for t in texts]

    monkeypatch.setattr(FreeTranslatorFallback, "translate_batch", _fake_translate_batch)

    extracted = {
        "text": "パッ\nダメだ\n気をつけろ！",
        "pages": 1,
        "segments": [
            {"segment_id": "s1", "page_number": 1, "text": "パッ", "bbox": [10, 10, 90, 90], "font_size": 14, "is_heading": False},
            {"segment_id": "s2", "page_number": 1, "text": "ダメだ", "bbox": [10, 100, 90, 160], "font_size": 12, "is_heading": False},
            {"segment_id": "s3", "page_number": 1, "text": "気をつけろ！", "bbox": [10, 170, 90, 230], "font_size": 12, "is_heading": False},
        ],
    }

    pipeline = ContextualTranslationPipeline(llm_client=fake_llm)
    res = pipeline.process_document(
        extracted=extracted,
        source_lang="jpn_Jpan",
        target_lang="eng_Latn",
        document_type="comic",
        include_explanations=False,
    )

    assert fallback_calls == [["パッ", "ダメだ"]]
    assert [seg["translated_text"] for seg in res["segments"]] == ["POOF!", "No good!", "Look out!"]


def test_max_ocr_pages_cap_and_gemini_503_model_fallback(tmp_path, monkeypatch):
    from app.core.config import settings
    from app.services import extractor
    from app.services.llm_client import LLMClient

    # 1. Verify max_ocr_pages caps OCR invocations on large scanned PDFs
    scanned_pdf = tmp_path / "scanned_6p.pdf"
    c = canvas.Canvas(str(scanned_pdf))
    for _ in range(6):
        c.rect(50, 50, 400, 600)
        c.showPage()
    c.save()

    ocr_calls: list[int] = []

    def _fake_ocr(page, page_num, source_lang=None, ocr_state=None):
        ocr_calls.append(page_num)
        return (
            [{"segment_id": f"p{page_num}_ocr_1", "page_number": page_num, "block_index": 0, "text": f"Line {page_num}", "bbox": [10, 10, 80, 30], "font_size": 12.0, "is_heading": False}],
            True,
            None,
        )

    monkeypatch.setattr(extractor, "_ocr_pdf_page", _fake_ocr)
    res = extractor.extract_document(str(scanned_pdf), max_ocr_pages=2)
    assert ocr_calls == [1, 2]
    assert res["pages"] == 6
    assert any("Sampled OCR on first 2 scanned page(s)" in w for w in res["warnings"])

    # 2. Verify Gemini 503 rotates to fallback model cleanly without failing immediately
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key-503")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-3.5-flash-lite")

    urls_called: list[str] = []

    class FakeResp:
        def __init__(self, status_code, body, text=""):
            self.status_code = status_code
            self._body = body
            self.text = text

        def json(self):
            return self._body

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, headers=None):
            urls_called.append(url)
            if len(urls_called) == 1:
                return FakeResp(503, {}, text="high demand")
            return FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "Fallback OK"}]}}]})

    monkeypatch.setattr("app.services.llm_client.httpx.Client", FakeClient)
    from app.services.llm_client import reset_provider_cooldowns
    reset_provider_cooldowns()
    client_llm = LLMClient()
    out = client_llm.complete_text("sys", "usr")
    assert out == "Fallback OK"
    assert len(urls_called) == 2
    assert "gemini-3.5-flash-lite" in urls_called[0]
    assert "gemini-3.1-flash-lite" in urls_called[1]
    reset_provider_cooldowns()


def test_dual_engine_parallel_waves_429_rotation_and_qwen_failover(monkeypatch):
    from types import SimpleNamespace
    from app.core.config import settings
    from app.services import llm_client as llm_mod
    from app.services.translator import FreeTranslatorFallback

    llm_mod.reset_provider_cooldowns()
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key-dual")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "OLLAMA_ENABLED", True)
    monkeypatch.setattr(settings, "LLM_BATCH_CHARS", 8500)
    monkeypatch.setattr(settings, "LLM_CONCURRENCY", 4)

    # 1. Verify Qwen target-language routing guard: Latin/CJK enabled, Indic kept on Gemini+GoogleTranslator
    assert ContextualTranslationPipeline._is_qwen_strong_target("eng_Latn") is True
    assert ContextualTranslationPipeline._is_qwen_strong_target("spa_Latn") is True
    assert ContextualTranslationPipeline._is_qwen_strong_target("tel_Telu") is False
    assert ContextualTranslationPipeline._is_qwen_strong_target("hin_Deva") is False

    # 2. Verify Gemini 429 cooldown rotates immediately to next Flash Lite bucket
    seen_models: list[str] = []

    class _FakeResp:
        def __init__(self, status_code, body, text=""):
            self.status_code = status_code
            self._body = body
            self.text = text

        def json(self):
            return self._body

    class _FakeHttp:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, headers=None):
            seen_models.append(url)
            if "gemini-3.5-flash-lite" in url:
                return _FakeResp(429, {}, text="quota")
            return _FakeResp(
                200,
                {
                    "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 25},
                    "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}],
                },
            )

    monkeypatch.setattr("app.services.llm_client.httpx.Client", _FakeHttp)
    monkeypatch.setattr(llm_mod, "resolve_ollama_base_url", lambda force_refresh=False: ("http://127.0.0.1:11434/v1", True))

    real_client = llm_mod.LLMClient()
    assert real_client.has_local_qwen is True
    assert real_client.complete_json("sys", "usr") == {"ok": True}
    assert any("gemini-3.5-flash-lite" in u for u in seen_models)
    assert any("gemini-3.1-flash-lite" in u for u in seen_models)

    # 3. Verify Dual-Engine cooperative wave splits batches between Gemini and Qwen for Spanish target
    fake_dual_llm = MagicMock()
    fake_dual_llm.is_configured = True
    fake_dual_llm.provider = "gemini"
    fake_dual_llm.model = "gemini-3.5-flash-lite"
    fake_dual_llm.has_local_qwen = True
    fake_dual_llm.gemini_ready = True
    fake_dual_llm.usage.to_dict.return_value = {"provider": "gemini", "model": "gemini-3.5-flash-lite", "calls": 4}

    engines_used: list[str] = []

    def _dual_gemini(system_prompt, user_prompt, **kwargs):
        if "characters_and_entities" in user_prompt:
            return {"genre": "novel", "tone_and_style": "literary", "subject_summary": "Mystery novel.", "characters_and_entities": ["Poirot"], "glossary": {}}
        engines_used.append("gemini")
        segs = json.loads(user_prompt[user_prompt.find("segments:\n") + len("segments:\n") :])
        return {"translations": [{"segment_id": s["segment_id"], "translated_text": f"ES_G:{s['segment_id']}", "explanation": None} for s in segs]}

    def _dual_qwen(system_prompt, user_prompt, **kwargs):
        engines_used.append("qwen")
        segs = json.loads(user_prompt[user_prompt.find("segments:\n") + len("segments:\n") :])
        return {"translations": [{"segment_id": s["segment_id"], "translated_text": f"ES_Q:{s['segment_id']}", "explanation": None} for s in segs]}

    fake_dual_llm.complete_json.side_effect = _dual_gemini
    fake_dual_llm.complete_json_via_qwen.side_effect = _dual_qwen

    # Build 125 segments -> 4 batches (40, 40, 40, 5) in 1 parallel wave where batch 4 (5 segs) goes to Qwen
    segs_125 = [
        {"segment_id": f"s{i}", "page_number": (i // 5) + 1, "text": f"Novel line {i}: Hercule Poirot examined the clue carefully.", "bbox": None, "font_size": 11, "is_heading": False}
        for i in range(125)
    ]
    pipeline = ContextualTranslationPipeline(llm_client=fake_dual_llm)
    assert "qwen" in pipeline._active_engine_name()
    res = pipeline.process_document(
        extracted={"text": "\n".join(s["text"] for s in segs_125), "pages": 25, "segments": segs_125},
        source_lang="eng_Latn",
        target_lang="spa_Latn",
    )
    assert len(res["segments"]) == 125
    assert "gemini" in engines_used
    assert "qwen" in engines_used

    # 4. Verify FreeTranslatorFallback sub-batches > 4000 chars through GoogleTranslator without MyMemory stall
    fb = FreeTranslatorFallback()
    big_texts = [f"Segment {i}: " + ("narrative sentence " * 12) for i in range(30)]  # > 6,500 chars total
    gt_calls: list[int] = []

    class _FakeGT:
        def __init__(self, source=None, target=None):
            pass

        def translate(self, joined: str):
            gt_calls.append(len(joined))
            parts = joined.split("\n§§§\n")
            return "\n§§§\n".join(f"TR[{i}]" for i, _ in enumerate(parts))

    monkeypatch.setattr("deep_translator.GoogleTranslator", _FakeGT)
    out_fb = fb.translate_batch(big_texts, "eng_Latn", "tel_Telu")
    assert len(gt_calls) >= 2
    assert all(c <= 4500 for c in gt_calls)
    assert all(x.startswith("TR[") for x in out_fb)
    llm_mod.reset_provider_cooldowns()


def test_500_to_1000_page_scale_batching_and_blank_page_ocr_skip(tmp_path, monkeypatch):
    from app.services import extractor

    # 1. Verify image-free blank/divider pages (< 25 chars, 0 images, 0 drawings) skip wasted OCR calls
    mixed_pdf = tmp_path / "blank_divider_book.pdf"
    c = canvas.Canvas(str(mixed_pdf))
    c.drawString(72, 740, "Chapter 1")  # < 25 chars, 0 images, 0 drawings
    c.showPage()
    c.drawString(72, 740, "This body page contains enough selectable text to skip OCR completely.")
    c.showPage()
    c.save()

    ocr_seen: list[int] = []
    monkeypatch.setattr(extractor, "_ocr_pdf_page", lambda page, pnum, **kw: (ocr_seen.append(pnum) or [], True, None))
    ext_res = extractor.extract_document(str(mixed_pdf))
    assert ocr_seen == []
    assert ext_res["pages"] == 2

    # 2. Verify 1,000-page scale (14,000 segments) packs cleanly into large batches (<= 110 calls, zero races)
    fake_llm = MagicMock()
    fake_llm.is_configured = True
    fake_llm.provider = "gemini"
    fake_llm.model = "gemini-3.5-flash-lite"
    fake_llm.has_local_qwen = False
    fake_llm.gemini_ready = True
    fake_llm.usage.to_dict.return_value = {"provider": "gemini", "model": "gemini-3.5-flash-lite", "calls": 100}

    batch_sizes: list[int] = []

    def _scale_reply(system_prompt, user_prompt, **kwargs):
        if "characters_and_entities" in user_prompt:
            return {"genre": "novel", "tone_and_style": "natural", "subject_summary": "Long novel.", "characters_and_entities": [], "glossary": {}}
        segs = json.loads(user_prompt[user_prompt.find("segments:\n") + len("segments:\n") :])
        batch_sizes.append(len(segs))
        return {"translations": [{"segment_id": s["segment_id"], "translated_text": f"TE:{s['segment_id']}"} for s in segs]}

    fake_llm.complete_json.side_effect = _scale_reply
    segs_14k = [
        {"segment_id": f"s{i}", "page_number": (i // 14) + 1, "text": f"Sentence {i}: Narrative paragraph text.", "bbox": None, "font_size": 11, "is_heading": False}
        for i in range(14000)
    ]
    checkpoints: list[int] = []
    pipeline = ContextualTranslationPipeline(llm_client=fake_llm)
    out = pipeline.process_document(
        extracted={"text": "Narrative text.", "pages": 1000, "segments": segs_14k},
        source_lang="eng_Latn",
        target_lang="tel_Telu",
        checkpoint_cb=lambda cp: checkpoints.append(len(cp.get("translated_by_id") or {})),
    )
    assert len(out["segments"]) == 14000
    assert out["segments"][-1]["translated_text"] == "TE:s13999"
    assert len(batch_sizes) <= 105  # Large-scale batch packing (~140 items / 20k chars per batch)
    assert max(batch_sizes) == 140
    assert len(checkpoints) >= 1 and checkpoints[-1] == 14000











