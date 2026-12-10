"""Comprehensive unit, reconstruction, evaluator & end-to-end tests for the Comic/Manga Engine."""
from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pymupdf as fitz

from app.db.database import init_db
from app.main import app
from app.models.comic_schemas import ComicPanel, ComicRegion
from app.services.comic.contextual_translator import ComicContextualTranslator
from app.services.comic.document_classifier import classify_document
from app.services.comic.image_inpainting import inpaint_masked_region
from app.services.comic.layout_reconstructor import reconstruct_comic_page
from app.services.comic.ocr_engine import ComicOCREngine, get_ocr_capabilities, preprocess_crop_for_ocr
from app.services.comic.ocr_evaluator import (
    OCREvalSample,
    compute_cer,
    compute_wer,
    evaluate_ocr_predictions,
    load_ocr_eval_dataset,
)
from app.services.comic.panel_detector import detect_comic_panels
from app.services.comic.quality_checker import evaluate_comic_quality
from app.services.comic.reading_order import reconstruct_page_reading_order, resolve_reading_direction
from app.services.comic.region_classifier import deduplicate_and_classify_regions
from app.services.comic.text_masking import build_region_text_mask
from app.services.comic.text_renderer import render_region_text_on_image

init_db()
client = TestClient(app)


def _make_2x2_comic_page_png(dest: Path) -> Path:
    """Create a realistic synthetic 4-panel manga/comic page with white gutters and dark art + white bubbles."""
    w, h = 800, 1100
    im = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    # Four shaded comic panels separated by crisp white gutters (horizontal at y=530..570, vertical at x=385..415)
    panels = [
        (30, 30, 385, 530),
        (415, 30, 770, 530),
        (30, 570, 385, 1070),
        (415, 570, 770, 1070),
    ]
    for px1, py1, px2, py2 in panels:
        draw.rectangle([px1, py1, px2, py2], fill=(215, 220, 228), outline=(15, 15, 20), width=4)
        # Draw white speech bubble inside each panel with dark outline + pseudo glyph strokes
        bx1, by1, bx2, by2 = px1 + 40, py1 + 40, px1 + 190, py1 + 210
        draw.ellipse([bx1, by1, bx2, by2], fill=(255, 255, 255), outline=(10, 10, 12), width=3)
        for dy in range(30, 130, 22):
            draw.line([(bx1 + 50, by1 + dy), (bx2 - 50, by1 + dy)], fill=(15, 15, 20), width=4)
    im.save(str(dest), format="PNG")
    return dest


def _make_synthetic_comic_pdf(dest: Path, img_path: Path, pages: int = 2) -> Path:
    doc = fitz.open()
    try:
        for _ in range(pages):
            p = doc.new_page(width=800, height=1100)
            p.insert_image(p.rect, filename=str(img_path))
        doc.save(str(dest))
    finally:
        doc.close()
    return dest


def _auth_token() -> str:
    res = client.post("/api/v1/auth/token", data={"username": "admin", "password": "admin"})
    assert res.status_code == 200
    return res.json()["access_token"]


def test_document_classification_comic_vs_standard_and_overrides(tmp_path):
    img_p = _make_2x2_comic_page_png(tmp_path / "page.png")
    comic_pdf = _make_synthetic_comic_pdf(tmp_path / "dragon_ball_manga_vol1.pdf", img_p, pages=2)

    cls_auto = classify_document(comic_pdf, original_filename="dragon_ball_manga_vol1.pdf", requested_mode="auto")
    assert cls_auto.is_comic is True
    assert cls_auto.mode == "comic"
    assert cls_auto.document_type in {"comic_manga", "graphic_novel"}
    assert cls_auto.recommended_reading_direction == "rtl"
    assert cls_auto.panel_density > 0.0

    # User override -> standard
    cls_std_override = classify_document(comic_pdf, original_filename="dragon_ball_manga_vol1.pdf", requested_mode="standard")
    assert cls_std_override.is_comic is False
    assert cls_std_override.mode == "standard"

    # Selectable text PDF -> standard_pdf
    std_pdf = tmp_path / "contract.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_text((50, 72), "Master Services Agreement between Acme Corp and Beta LLC.\n" * 8, fontsize=11)
    doc.save(str(std_pdf))
    doc.close()
    cls_text = classify_document(std_pdf, original_filename="contract.pdf", requested_mode="auto")
    assert cls_text.is_comic is False
    assert cls_text.mode == "standard"


def test_panel_detection_and_rtl_vs_ltr_reading_order(tmp_path):
    img_p = _make_2x2_comic_page_png(tmp_path / "panels.png")

    panels_rtl = detect_comic_panels(img_p, page_number=1, pdf_width=800.0, pdf_height=1100.0, reading_direction="rtl")
    assert len(panels_rtl) == 4
    # Top row RTL: right panel (x1 > 390) must come BEFORE left panel (x1 < 100)
    assert panels_rtl[0].bounding_box[0] > panels_rtl[1].bounding_box[0]
    # Bottom row RTL: right panel before left panel
    assert panels_rtl[2].bounding_box[0] > panels_rtl[3].bounding_box[0]

    panels_ltr = detect_comic_panels(img_p, page_number=1, pdf_width=800.0, pdf_height=1100.0, reading_direction="ltr")
    assert len(panels_ltr) == 4
    assert panels_ltr[0].bounding_box[0] < panels_ltr[1].bounding_box[0]

    # Regions inside multi-panel page keep panel reading sequence + right-to-left bubble order
    raw_regions = [
        {"text": "左下!", "bbox": [75.0, 620.0, 180.0, 760.0], "confidence": 0.92, "orientation": "vertical", "region_type": "speech_bubble", "ocr_provider": "paddleocr", "detected_language": "Japanese"},
        {"text": "右上だ!", "bbox": [460.0, 80.0, 560.0, 220.0], "confidence": 0.95, "orientation": "vertical", "region_type": "speech_bubble", "ocr_provider": "paddleocr", "detected_language": "Japanese"},
        {"text": "左上?!", "bbox": [75.0, 80.0, 180.0, 220.0], "confidence": 0.89, "orientation": "vertical", "region_type": "speech_bubble", "ocr_provider": "paddleocr", "detected_language": "Japanese"},
        {"text": "ダダダ!!", "bbox": [460.0, 620.0, 580.0, 760.0], "confidence": None, "orientation": "horizontal", "region_type": "sfx", "ocr_provider": "vision_llm", "detected_language": "Japanese"},
    ]
    _, ordered_rtl = reconstruct_page_reading_order(1, panels_rtl, raw_regions, reading_direction="rtl")
    assert [r.original_text for r in ordered_rtl] == ["右上だ!", "左上?!", "ダダダ!!", "左下!"]
    assert ordered_rtl[0].confidence == 0.95
    assert ordered_rtl[2].confidence is None  # Never fabricated when provider omits confidence

    _, ordered_ltr = reconstruct_page_reading_order(1, panels_ltr, raw_regions, reading_direction="ltr")
    assert [r.original_text for r in ordered_ltr] == ["左上?!", "右上だ!", "左下!", "ダダダ!!"]
    assert resolve_reading_direction("auto", "jpn_Jpan") == "rtl"
    assert resolve_reading_direction("auto", "eng_Latn") == "ltr"


def test_ocr_capabilities_crop_preprocessing_and_multilingual_translation(tmp_path):
    caps = get_ocr_capabilities()
    names = {c.provider for c in caps}
    assert {"paddleocr", "manga_ocr", "easyocr", "rapidocr", "tesseract", "vision_llm", "winocr"}.issubset(names)

    # Low-res bubble crop upscaling should preserve RGB mode and increase dimensions safely
    tiny = Image.new("RGB", (48, 64), (240, 240, 240))
    upscaled = preprocess_crop_for_ocr(tiny)
    assert upscaled.width >= 100 and upscaled.height >= 120

    # Multilingual contextual translation + all 3 SFX modes + preserve names
    fake_llm = MagicMock()
    fake_llm.is_configured = True
    fake_llm.complete_json.return_value = {
        "translations": [
            {"region_id": "r1", "translated_text": "గోకూ, ఆకాశంలో ఆ పక్షి ఏమిటి?", "sfx_category": None},
            {"region_id": "r2", "translated_text": "WHOOSH!", "sfx_category": "movement"},
        ]
    }
    translator = ComicContextualTranslator(llm_client=fake_llm)
    regs = [
        ComicRegion(page_number=1, panel_id="p1_panel_01", region_id="r1", region_type="speech_bubble", original_text="悟空、あの鳥はなんだ？", detected_language="Japanese", orientation="vertical", bounding_box=[50, 50, 150, 200], reading_order=1),
        ComicRegion(page_number=1, panel_id="p1_panel_01", region_id="r2", region_type="sfx", original_text="ギュオン!", detected_language="Japanese", orientation="horizontal", bounding_box=[200, 60, 320, 160], reading_order=2),
    ]
    out_te = translator.translate_page_regions(regs, "jpn_Jpan", "tel_Telu", {"characters_and_entities": ["Goku"]}, sfx_mode="preserve_annotate")
    assert "గోకూ" in out_te[0].translated_text
    assert out_te[1].translated_text == "ギュオン! (WHOOSH!)"
    assert out_te[1].sfx_category == "movement"

    out_meaning = translator.translate_page_regions(regs, "jpn_Jpan", "eng_Latn", {}, sfx_mode="meaning_only")
    assert out_meaning[1].translated_text == "[WHOOSH!]"


def test_masking_inpainting_bubble_fitting_overflow_and_qa(tmp_path):
    img_p = _make_2x2_comic_page_png(tmp_path / "recon.png")
    with Image.open(img_p) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

    # 1. Clean speech bubble masking preserves dark border and fills interior safely
    bubble_reg = ComicRegion(
        page_number=1,
        panel_id="p1_panel_01",
        region_id="r_bubble",
        region_type="speech_bubble",
        original_text="あの鳥がか？",
        translated_text="Is that a bird?!",
        bounding_box=[70, 70, 230, 240],
        polygon=[[72, 72], [228, 72], [228, 238], [72, 238]],
        reading_order=1,
        confidence=0.94,
    )
    mask, meta = build_region_text_mask(rgb, bubble_reg, 800.0, 1100.0)
    assert meta["safe_to_replace"] is True
    assert bool(mask.any()) is True
    rgb_repaired, inp_info = inpaint_masked_region(rgb.copy(), mask, meta)
    assert inp_info["inpaint_applied"] is True

    # 2. Tiny bounding box triggers bbox_overflow=True & QA catches low confidence + overflow
    tiny_im = Image.new("RGB", (400, 300), (255, 255, 255))
    draw = ImageDraw.Draw(tiny_im)
    tiny_reg = ComicRegion(
        page_number=1,
        panel_id="p1_panel_01",
        region_id="r_tiny",
        region_type="speech_bubble",
        original_text="こんにちは",
        translated_text="This is a very long translated dialogue line that cannot possibly fit inside a tiny 24x20 box.",
        bounding_box=[10, 10, 34, 30],
        reading_order=2,
        confidence=0.45,
    )
    render_info = render_region_text_on_image(draw, tiny_reg, [10, 10, 34, 30], "eng_Latn", safe_to_replace=True)
    assert render_info["bbox_overflow"] is True

    tiny_reg_flagged = tiny_reg.model_copy(update={"bbox_overflow": True})
    qa = evaluate_comic_quality("job_qa", 1, [ComicPanel(panel_id="p1_panel_01", page_number=1, bounding_box=[0, 0, 400, 300], reading_order=1)], [tiny_reg_flagged], "jpn_Jpan", "eng_Latn")
    assert qa.flagged_regions == 1
    assert qa.low_confidence_count == 1
    assert qa.overflow_count == 1

    # 3. Full page reconstruction produces real PNGs (overlay + translated)
    panels = detect_comic_panels(img_p, 1, 800.0, 1100.0, "rtl")
    ov_p, tr_p, updated_regs = reconstruct_comic_page(img_p, tmp_path, 1, 800.0, 1100.0, panels, [bubble_reg], target_lang="eng_Latn")
    assert ov_p.exists() and tr_p.exists()
    assert len(updated_regs) == 1


def test_ocr_evaluator_metrics_and_leakage_guard(tmp_path):
    manifest = tmp_path / "eval.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "page_id": "p1",
                "image_path": "p1.png",
                "split": "test",
                "regions": [
                    {"bounding_box": [10, 10, 100, 100], "transcription": "悟空だ!", "region_type": "speech_bubble", "reading_order": 1},
                    {"bounding_box": [120, 10, 220, 100], "transcription": "ギュオン!", "region_type": "sfx", "reading_order": 2},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    samples = load_ocr_eval_dataset(manifest)
    preds = {
        "p1": [
            {"bbox": [12, 12, 98, 98], "text": "悟空だ!", "region_type": "speech_bubble", "reading_order": 1},
            {"bbox": [122, 12, 218, 98], "text": "ギュオン", "region_type": "sfx", "reading_order": 2},
        ]
    }
    metrics = evaluate_ocr_predictions(samples, preds)
    assert metrics["detection_f1"] == 1.0
    assert metrics["region_classification_accuracy"] == 1.0
    assert metrics["reading_order_accuracy"] == 1.0
    assert 0.0 < metrics["mean_cer"] < 0.2
    assert compute_cer("abc", "abc") == 0.0
    assert compute_wer("hello world", "hello there") == 0.5

    # Ensure split leakage raises explicit ValueError
    leak_manifest = tmp_path / "leak.jsonl"
    leak_manifest.write_text(
        json.dumps({"page_id": "dup_p1", "image_path": "a.png", "split": "train", "regions": []})
        + "\n"
        + json.dumps({"page_id": "dup_p1", "image_path": "a.png", "split": "test", "regions": []})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="leakage"):
        load_ocr_eval_dataset(leak_manifest)


def test_end_to_end_comic_pipeline_api_edit_retry_and_pdf_exports(tmp_path):
    token = _auth_token()
    img_p = _make_2x2_comic_page_png(tmp_path / "e2e_comic.png")
    comic_pdf = _make_synthetic_comic_pdf(tmp_path / "e2e_dragon_manga.pdf", img_p, pages=1)

    # 1. Capabilities endpoint lists real OCR providers dynamically
    cap_res = client.get("/api/v1/comic/capabilities")
    assert cap_res.status_code == 200
    cap_data = cap_res.json()
    assert len(cap_data["providers"]) >= 5
    assert len(cap_data["supported_target_languages"]) >= 50

    # 2. Upload comic PDF
    up = client.post(
        "/api/v1/upload",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("e2e_dragon_manga.pdf", comic_pdf.read_bytes(), "application/pdf")},
    )
    assert up.status_code == 200, up.text
    file_id = up.json()["job_id"]

    # 3. Classify endpoint identifies comic_manga
    cls_res = client.post(
        f"/api/v1/comic/documents/{file_id}/classify",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert cls_res.status_code == 200, cls_res.text
    assert cls_res.json()["is_comic"] is True

    # 4. Run full end-to-end comic translation with mocked Vision OCR & LLM translation
    fake_ocr_regions = [
        {"text": "オラ悟空だ！", "bbox": [450.0, 65.0, 610.0, 220.0], "polygon": [[450, 65], [610, 65], [610, 220], [450, 220]], "confidence": 0.94, "orientation": "vertical", "detected_language": "Japanese", "region_type": "speech_bubble", "ocr_provider": "mock_ocr"},
        {"text": "ドン!!", "bbox": [70.0, 620.0, 210.0, 740.0], "polygon": [[70, 620], [210, 620], [210, 740], [70, 740]], "confidence": 0.91, "orientation": "horizontal", "detected_language": "Japanese", "region_type": "sfx", "ocr_provider": "mock_ocr"},
    ]

    def _fake_translate_llm(self, sys_p, usr_p, **kwargs):
        if "regions:" in usr_p:
            regs = json.loads(usr_p[usr_p.find("regions:\n") + len("regions:\n") :])
            return {
                "translations": [
                    {
                        "region_id": r["region_id"],
                        "translated_text": "Hey, I'm Goku!" if "悟空" in r["text"] else "BOOM!",
                        "sfx_category": "impact" if r["region_type"] == "sfx" else None,
                    }
                    for r in regs
                ]
            }
        return {}

    with patch("app.services.comic.ocr_engine.ComicOCREngine.extract_page_regions", return_value=fake_ocr_regions), \
         patch("app.services.comic.ocr_engine.ComicOCREngine.recognize_region_crop", return_value={"text": "オラ孫悟空だ！", "confidence": 0.97, "ocr_provider": "mock_crop", "detected_language": "Japanese"}), \
         patch("app.services.llm_client.LLMClient.is_configured", new=True), \
         patch("app.services.llm_client.LLMClient.complete_json", new=_fake_translate_llm):
        tr = client.post(
            f"/api/v1/translate?file_id={file_id}",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "source_lang": "jpn_Jpan",
                "target_lang": "eng_Latn",
                "document_mode": "comic",
                "reading_direction": "rtl",
                "translation_style": "natural",
                "sfx_mode": "replace",
            },
        )
        assert tr.status_code == 200, tr.text
        job_id = tr.json()["job_id"]

    # 5. Verify completed job & comic preview API + 3 image layers
    st = client.get(f"/api/v1/jobs/{job_id}", headers={"Authorization": f"Bearer {token}"})
    assert st.status_code == 200
    assert st.json()["status"] == "completed"
    assert st.json()["result"]["comic_summary"]["is_comic"] is True

    pg = client.get(f"/api/v1/comic/jobs/{job_id}/pages/1", headers={"Authorization": f"Bearer {token}"})
    assert pg.status_code == 200, pg.text
    pg_data = pg.json()
    assert len(pg_data["regions"]) == 2
    first_rid = pg_data["regions"][0]["region_id"]

    for layer in ("original", "ocr_overlay", "translated"):
        im_res = client.get(
            f"/api/v1/comic/jobs/{job_id}/pages/1/image?layer={layer}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert im_res.status_code == 200
        assert im_res.content[:4] == b"\x89PNG"

    # 6. Manual edit + re-render page
    ed = client.patch(
        f"/api/v1/comic/jobs/{job_id}/regions/{first_rid}",
        headers={"Authorization": f"Bearer {token}"},
        json={"translated_text": "Hey there, I'm Son Goku!", "approve_manual": True},
    )
    assert ed.status_code == 200, ed.text
    edited_reg = next(r for r in ed.json()["regions"] if r["region_id"] == first_rid)
    assert edited_reg["translated_text"] == "Hey there, I'm Son Goku!"
    assert edited_reg["manual_override"] is True

    # 7. Crop OCR retry + translation retry endpoints
    with patch("app.services.comic.ocr_engine.ComicOCREngine.recognize_region_crop", return_value={"text": "オラ孫悟空だ！", "confidence": 0.97, "ocr_provider": "mock_crop", "detected_language": "Japanese"}), \
         patch("app.services.llm_client.LLMClient.is_configured", new=True), \
         patch("app.services.llm_client.LLMClient.complete_json", new=_fake_translate_llm):
        r_ocr = client.post(
            f"/api/v1/comic/jobs/{job_id}/regions/{first_rid}/retry-ocr",
            headers={"Authorization": f"Bearer {token}"},
            json={"high_accuracy": True},
        )
        assert r_ocr.status_code == 200, r_ocr.text
        r_tr = client.post(
            f"/api/v1/comic/jobs/{job_id}/regions/{first_rid}/retry-translate",
            headers={"Authorization": f"Bearer {token}"},
            json={"translation_style": "localized"},
        )
        assert r_tr.status_code == 200, r_tr.text

    # 8. Quality report + all 3 PDF variants downloadable
    qa_res = client.get(f"/api/v1/comic/jobs/{job_id}/quality", headers={"Authorization": f"Bearer {token}"})
    assert qa_res.status_code == 200
    assert qa_res.json()["total_regions"] == 2

    for variant in ("reconstructed", "annotated", "transcript"):
        exp = client.get(
            f"/api/v1/comic/jobs/{job_id}/export?variant={variant}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert exp.status_code == 200, exp.text
        assert exp.content[:4] == b"%PDF"

    # 9. UI exposes comic controls & comparison studio
    ui_html = client.get("/ui").text
    for marker in ("documentModeSelect", "readingDirSelect", "ocrModeSelect", "translationStyleSelect", "sfxModeSelect", "comicStudioCard"):
        assert marker in ui_html

    client.delete(f"/api/v1/jobs/{job_id}", headers={"Authorization": f"Bearer {token}"})
