"""Document text, layout, and OCR extraction for PDF and DOCX files."""
from __future__ import annotations

import base64
import gc
import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import zipfile
import zlib
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)

# Map NLLB/ISO language prefixes to Tesseract language packs (manga uses jpn_vert first)
TESSERACT_LANG_MAP = {
    "eng": "eng",
    "hin": "hin",
    "tam": "tam",
    "tel": "tel",
    "ben": "ben",
    "mar": "mar",
    "guj": "guj",
    "kan": "kan",
    "mal": "mal",
    "pan": "pan",
    "urd": "urd",
    "spa": "spa",
    "fra": "fra",
    "deu": "deu",
    "ita": "ita",
    "por": "por",
    "rus": "rus",
    "ara": "ara",
    "jpn": "jpn_vert+jpn",
    "kor": "kor",
    "zho": "chi_sim",
}

_WINOCR_LANG_CACHE: list[str] | None = None


def _is_rtl_reading_order(source_lang: str | None) -> bool:
    if not source_lang or source_lang == "auto":
        return False
    prefix = source_lang.split("_")[0].lower()
    return prefix in {"jpn", "ara", "urd", "heb", "pes", "pus", "snd", "kas"}


def _sort_blocks_reading_order(blocks: list[dict[str, Any]], source_lang: str | None) -> list[dict[str, Any]]:
    """Sort blocks in authentic reading order (right-to-left manga/RTL vs left-to-right LTR)."""
    if _is_rtl_reading_order(source_lang):
        return sorted(blocks, key=lambda b: (round(b["bbox"][1] / 64.0), -b["bbox"][2], b["bbox"][1]))
    return sorted(blocks, key=lambda b: (round(b["bbox"][1] / 12.0), b["bbox"][0]))


def _resolve_tesseract_lang(source_lang: str | None) -> str:
    if not source_lang or source_lang == "auto":
        return "eng"
    prefix = source_lang.split("_")[0].lower()
    return TESSERACT_LANG_MAP.get(prefix, "eng")


def _clean_block_text(raw: str) -> str:
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    return " ".join(lines).strip()


def extract_document(
    file_path: str,
    source_lang: str | None = None,
    max_pages: int | None = None,
    max_ocr_pages: int | None = None,
    progress_cb: Any | None = None,
    ocr_resume: dict[str, Any] | None = None,
    ocr_checkpoint_cb: Any | None = None,
) -> dict[str, Any]:
    """
    Extract structured text segments, page geometry, and reading order from PDF or DOCX.

    Returns a JSON-serializable dictionary with:
        - text: full extracted text
        - pages: total page count
        - pages_meta: page metadata list
        - segments: list of segment dicts (id, page_number, text, bbox, font_size, is_heading, ...)
        - method: extraction method summary
        - ocr_pages: list of page numbers processed with OCR
        - ocr_available: whether Tesseract OCR is available
        - metadata_hints: PDF metadata, bookmarks, embedded font names, and filename
        - warnings: list of non-fatal extraction warnings
    """
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        return _extract_pdf(
            path,
            source_lang=source_lang,
            max_pages=max_pages,
            max_ocr_pages=max_ocr_pages,
            progress_cb=progress_cb,
            ocr_resume=ocr_resume,
            ocr_checkpoint_cb=ocr_checkpoint_cb,
        )
    if extension in {".docx", ".doc"}:
        res = _extract_docx(path)
        res.setdefault("metadata_hints", {"filename": path.name, "metadata": {}, "toc": [], "fonts": []})
        return res
    raise ValueError(f"Unsupported file extension: {extension}")


def extract_text(file_path: str) -> dict[str, Any]:
    """Backward-compatible alias returning structured extraction result."""
    return extract_document(file_path)


def _extract_pdf(
    path: Path,
    source_lang: str | None = None,
    max_pages: int | None = None,
    max_ocr_pages: int | None = None,
    progress_cb: Any | None = None,
    ocr_resume: dict[str, Any] | None = None,
    ocr_checkpoint_cb: Any | None = None,
) -> dict[str, Any]:
    segments: list[dict[str, Any]] = []
    pages_meta: list[dict[str, Any]] = []
    ocr_pages: list[int] = []
    warnings: list[str] = []
    ocr_available = True
    font_names: set[str] = set()
    toc_titles: list[str] = []
    pdf_meta: dict[str, str] = {}
    total_pages = 1
    start_page_idx = 0

    if ocr_resume and isinstance(ocr_resume, dict) and max_pages is None:
        segments = list(ocr_resume.get("segments") or [])
        pages_meta = list(ocr_resume.get("pages_meta") or [])
        ocr_pages = list(ocr_resume.get("ocr_pages") or [])
        start_page_idx = int(ocr_resume.get("last_page") or 0)

    try:
        import pymupdf as fitz  # PyMuPDF
    except (ImportError, OSError) as exc:
        logger.warning("PyMuPDF unavailable (%s); using pure-Python PDF text fallback.", exc)
        res = _extract_pdf_pure_python_fallback(path, str(exc))
        res.setdefault("metadata_hints", {"filename": path.name, "metadata": {}, "toc": [], "fonts": []})
        return res

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise RuntimeError(f"PDF extraction failed: {exc}") from exc

    try:
        total_pages = max(1, len(doc))
        if max_pages is None and total_pages > settings.MAX_DOCUMENT_PAGES:
            raise ValueError(
                f"Document has {total_pages:,} pages, exceeding maximum supported limit ({settings.MAX_DOCUMENT_PAGES:,} pages)."
            )
        raw_meta = doc.metadata or {}
        pdf_meta = {
            k: str(raw_meta.get(k) or "").strip()
            for k in ("title", "author", "subject", "keywords", "creator")
            if raw_meta.get(k)
        }
        try:
            toc_titles = [
                str(item[1]).strip()
                for item in (doc.get_toc(simple=True) or [])[:20]
                if len(item) >= 2 and str(item[1]).strip()
            ]
        except Exception:
            toc_titles = []

        from app.services.languages import detect_language_from_hints
        from app.services.llm_client import LLMClient

        llm_ocr_client = LLMClient()
        ocr_state: dict[str, Any] = {
            "lock": threading.Lock(),
            "tesseract_ok": True,
            "vision_client": llm_ocr_client if llm_ocr_client.supports_vision else None,
            "vision_blocked": False,
            "rapidocr_attempted": False,
            "rapidocr_reader": None,
            "winocr_checked": False,
            "winocr_tag": None,
        }

        limit = min(total_pages, max_pages) if max_pages else total_pages
        checkpoint_every = max(5, limit // 20)
        ocr_attempts = 0
        # Collect per-page results keyed by page_num so parallel OCR merges in exact page order
        page_slots: dict[int, dict[str, Any]] = {
            int(pm.get("page_number", 0)): {
                "meta": pm,
                "segments": [s for s in segments if int(s.get("page_number", 0)) == int(pm.get("page_number", 0))],
                "used_ocr": bool(pm.get("used_ocr")),
            }
            for pm in pages_meta
            if pm.get("page_number")
        }
        pending_ocr: list[dict[str, Any]] = []
        text_pages_count = 0
        scanned_pages_count = 0

        def _flush_pending_ocr() -> None:
            nonlocal ocr_available
            if not pending_ocr:
                return
            is_monkeypatched = _ocr_pdf_page is not _ORIG_OCR_PDF_PAGE
            if is_monkeypatched:
                batch_outcomes = []
                for t in pending_ocr:
                    p_idx = int(t["page_num"]) - 1
                    segs, ok, warn = _ocr_pdf_page(
                        doc[p_idx],
                        t["page_num"],
                        source_lang=t["inferred_lang"],
                        ocr_state=ocr_state,
                    )
                    batch_outcomes.append((t["page_num"], segs, ok, warn))
            else:
                workers = min(4, max(1, (os.cpu_count() or 2)), len(pending_ocr))

                def _run_ocr_task(task: dict[str, Any]) -> tuple[int, list[dict[str, Any]], bool, str | None]:
                    segs, ok, warn = _ocr_pdf_page_from_bytes(
                        png_bytes=task["png_bytes"],
                        page_w=task["width"],
                        page_h=task["height"],
                        page_num=task["page_num"],
                        dpi=task["dpi"],
                        source_lang=task["inferred_lang"],
                        ocr_state=ocr_state,
                    )
                    return task["page_num"], segs, ok, warn

                if workers <= 1:
                    batch_outcomes = [_run_ocr_task(t) for t in pending_ocr]
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        batch_outcomes = list(pool.map(_run_ocr_task, pending_ocr))

            for pnum, ocr_segs, ocr_ok, ocr_warn in batch_outcomes:
                if not ocr_ok:
                    ocr_available = False
                if ocr_warn and ocr_warn not in warnings:
                    warnings.append(ocr_warn)
                slot = page_slots[pnum]
                if ocr_segs:
                    slot["segments"] = ocr_segs
                    slot["used_ocr"] = True
                    slot["meta"]["used_ocr"] = True
                    slot["meta"]["segments_count"] = len(ocr_segs)
                    if pnum not in ocr_pages:
                        ocr_pages.append(pnum)
            pending_ocr.clear()

        for page_idx in range(start_page_idx, limit):
            page = doc[page_idx]
            page_num = page_idx + 1
            if progress_cb and max_pages is None:
                pct = 5 + int((page_num / max(1, limit)) * 9)
                progress_cb(
                    min(14, pct),
                    "processing",
                    f"Extracting page {page_num}/{limit}",
                )
            width = float(page.rect.width)
            height = float(page.rect.height)
            if page_idx < 5:
                try:
                    for f in page.get_fonts() or []:
                        if len(f) >= 4 and f[3]:
                            font_names.add(str(f[3]))
                except Exception:
                    pass

            inferred_lang = source_lang
            if (not inferred_lang or inferred_lang == "auto") and page_idx == 0:
                hint_code, _ = detect_language_from_hints(
                    filename=path.name,
                    toc_titles=toc_titles,
                    metadata=pdf_meta,
                    font_names=font_names,
                )
                if hint_code:
                    inferred_lang = hint_code

            page_segments = _extract_pdf_page_blocks(page, page_num, source_lang=inferred_lang)
            page_chars = sum(len(s["text"]) for s in page_segments)
            if page_chars >= settings.OCR_MIN_PAGE_CHARS:
                text_pages_count += 1

            has_visual_content = False
            if settings.OCR_ENABLED and ocr_available and page_chars < settings.OCR_MIN_PAGE_CHARS:
                try:
                    has_visual_content = bool(page.get_images(full=False)) or bool(page.get_drawings())
                except Exception:
                    has_visual_content = True

            page_slots[page_num] = {
                "meta": {
                    "page_number": page_num,
                    "width": width,
                    "height": height,
                    "used_ocr": False,
                    "segments_count": len(page_segments),
                },
                "segments": page_segments,
                "used_ocr": False,
            }

            if settings.OCR_ENABLED and ocr_available and page_chars < settings.OCR_MIN_PAGE_CHARS and has_visual_content:
                scanned_pages_count += 1
                if max_pages is not None and page_idx >= 2 and not ocr_state.get("tesseract_ok", True):
                    pass
                elif max_ocr_pages is not None and ocr_attempts >= max_ocr_pages:
                    sample_note = (
                        f"Sampled OCR on first {max_ocr_pages} scanned page(s) out of {total_pages} "
                        "for fast interactive response."
                    )
                    if sample_note not in warnings:
                        warnings.append(sample_note)
                else:
                    ocr_attempts += 1
                    use_vis_dpi = bool(
                        not ocr_state.get("tesseract_ok", True)
                        and ocr_state.get("vision_client")
                        and not ocr_state.get("vision_blocked")
                    )
                    dpi = min(144, settings.OCR_DPI) if use_vis_dpi else settings.OCR_DPI
                    pix = page.get_pixmap(dpi=dpi)
                    pending_ocr.append(
                        {
                            "page_num": page_num,
                            "width": width,
                            "height": height,
                            "dpi": dpi,
                            "inferred_lang": inferred_lang,
                            "png_bytes": pix.tobytes("png"),
                        }
                    )
                    # Flush parallel OCR in bounded batches of 8 pages to bound peak memory on 1000p docs
                    if len(pending_ocr) >= 8:
                        _flush_pending_ocr()

            if ocr_checkpoint_cb and max_pages is None and (page_num % checkpoint_every == 0 or page_num == limit):
                _flush_pending_ocr()
                ordered_keys = sorted(page_slots)
                ckpt_segments: list[dict[str, Any]] = []
                ckpt_meta: list[dict[str, Any]] = []
                for k in ordered_keys:
                    ckpt_segments.extend(page_slots[k]["segments"])
                    ckpt_meta.append(page_slots[k]["meta"])
                ocr_checkpoint_cb(
                    {
                        "last_page": page_num,
                        "segments": ckpt_segments,
                        "pages_meta": ckpt_meta,
                        "ocr_pages": sorted(ocr_pages),
                    }
                )
            if page_idx > 0 and page_idx % 100 == 0:
                gc.collect()

        _flush_pending_ocr()
        ordered_keys = sorted(page_slots)
        segments = []
        pages_meta = []
        for k in ordered_keys:
            segments.extend(page_slots[k]["segments"])
            pages_meta.append(page_slots[k]["meta"])
        ocr_pages.sort()
    finally:
        doc.close()

    full_text = "\n\n".join(seg["text"] for seg in segments if seg["text"].strip())
    if ocr_pages and len(ocr_pages) == len(pages_meta):
        method = "ocr"
        pipeline_route = "SCANNED_PDF"
    elif ocr_pages:
        method = "pymupdf+ocr"
        pipeline_route = "MIXED_PDF"
    elif not segments:
        method = "scanned-image-pdf"
        pipeline_route = "SCANNED_PDF"
    else:
        method = "pymupdf"
        pipeline_route = "MIXED_PDF" if scanned_pages_count > 0 and text_pages_count > 0 else "TEXT_PDF"

    return {
        "text": full_text,
        "pages": total_pages,
        "pages_meta": pages_meta,
        "segments": segments,
        "method": method,
        "pipeline_route": pipeline_route,
        "ocr_pages": ocr_pages,
        "ocr_available": ocr_available,
        "metadata_hints": {
            "filename": path.name,
            "metadata": pdf_meta,
            "toc": toc_titles,
            "fonts": sorted(font_names)[:25],
        },
        "warnings": warnings,
    }


def _extract_pdf_page_blocks(
    page: Any, page_num: int, source_lang: str | None = None
) -> list[dict[str, Any]]:
    """Extract text blocks with bounding boxes and reading order from a selectable PDF page."""
    raw_dict = page.get_text("dict")
    raw_blocks = []

    for block in raw_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines = block.get("lines", [])
        text_parts: list[str] = []
        font_sizes: list[float] = []
        bold_chars = 0
        total_chars = 0

        for line in lines:
            line_spans = []
            for span in line.get("spans", []):
                span_text = span.get("text", "")
                if span_text.strip():
                    line_spans.append(span_text)
                    size = float(span.get("size", 11.0))
                    font_sizes.append(size)
                    n_chars = len(span_text.strip())
                    total_chars += n_chars
                    if span.get("flags", 0) & 16:
                        bold_chars += n_chars
            if line_spans:
                text_parts.append(" ".join(line_spans).strip())

        cleaned = _clean_block_text("\n".join(text_parts))
        if not cleaned:
            continue

        bbox = [round(float(v), 2) for v in block.get("bbox", [0, 0, page.rect.width, page.rect.height])]
        avg_font = round(sum(font_sizes) / len(font_sizes), 2) if font_sizes else 11.0
        is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.6
        is_heading = (avg_font >= 14.5 or (is_bold and len(cleaned) <= 120)) and len(cleaned.splitlines()) <= 2

        raw_blocks.append(
            {
                "bbox": bbox,
                "text": cleaned,
                "font_size": avg_font,
                "is_bold": is_bold,
                "is_heading": is_heading,
            }
        )

    # Sort blocks in authentic reading order (Manga/RTL right-to-left vs LTR)
    raw_blocks = _sort_blocks_reading_order(raw_blocks, source_lang)

    segments: list[dict[str, Any]] = []
    for idx, b in enumerate(raw_blocks):
        segments.append(
            {
                "segment_id": f"p{page_num}_b{idx}",
                "page_number": page_num,
                "block_index": idx,
                "text": b["text"],
                "bbox": b["bbox"],
                "font_size": b["font_size"],
                "is_heading": b["is_heading"],
                "source": "pymupdf",
                "kind": "heading" if b["is_heading"] else "paragraph",
            }
        )
    return segments


def _ocr_pdf_page(
    page: Any,
    page_num: int,
    source_lang: str | None = None,
    ocr_state: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """
    Multi-tier scanned page OCR preserving speech-bubble bounding boxes and reading order:
      1. Tesseract OCR (with vertical Japanese jpn_vert+jpn & Indic support)
      2. Vision AI Engine OCR (Gemini / OpenAI / Anthropic / Ollama Vision)
      3. RapidOCR (if installed)
      4. Windows built-in WinRT OCR (when matching OS OCR pack is installed)
    """
    state = ocr_state if ocr_state is not None else {
        "lock": threading.Lock(),
        "tesseract_ok": True,
        "vision_client": None,
        "vision_blocked": False,
        "rapidocr_attempted": False,
        "rapidocr_reader": None,
        "winocr_checked": False,
        "winocr_tag": None,
    }

    dpi = (
        min(144, settings.OCR_DPI)
        if (not state.get("tesseract_ok", True) and state.get("vision_client") and not state.get("vision_blocked"))
        else settings.OCR_DPI
    )
    scale = 72.0 / float(dpi)
    pix = page.get_pixmap(dpi=dpi)
    png_bytes = pix.tobytes("png")
    rect_obj = getattr(page, "rect", None)
    page_w = float(rect_obj.width) if rect_obj is not None else float(getattr(pix, "width", 595)) * scale
    page_h = float(rect_obj.height) if rect_obj is not None else float(getattr(pix, "height", 842)) * scale
    return _ocr_pdf_page_from_bytes(
        png_bytes=png_bytes,
        page_w=page_w,
        page_h=page_h,
        page_num=page_num,
        dpi=dpi,
        source_lang=source_lang,
        ocr_state=state,
    )


_ORIG_OCR_PDF_PAGE = _ocr_pdf_page


def _ocr_pdf_page_from_bytes(
    png_bytes: bytes,
    page_w: float,
    page_h: float,
    page_num: int,
    dpi: int,
    source_lang: str | None = None,
    ocr_state: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Thread-safe OCR pipeline operating purely on pre-rendered PNG bytes."""
    state = ocr_state if ocr_state is not None else {
        "lock": threading.Lock(),
        "tesseract_ok": True,
        "vision_client": None,
        "vision_blocked": False,
        "rapidocr_attempted": False,
        "rapidocr_reader": None,
        "winocr_checked": False,
        "winocr_tag": None,
    }
    lock = state.get("lock") or threading.Lock()
    scale = 72.0 / float(dpi)
    img = None
    tess_warn: str | None = None

    try:
        from PIL import Image

        img = Image.open(io.BytesIO(png_bytes))

        # Tier 1: Tesseract OCR
        if state.get("tesseract_ok", True):
            segs, tess_ok, tess_warn = _ocr_page_tesseract(
                img=img,
                page_num=page_num,
                scale=scale,
                source_lang=source_lang,
            )
            with lock:
                state["tesseract_ok"] = tess_ok
            if segs:
                return segs, True, None

        # Tier 2: Vision AI Engine (circuit-broken immediately on auth/403 policy failures)
        vision_client = state.get("vision_client")
        if (
            vision_client is not None
            and getattr(vision_client, "supports_vision", False)
            and not state.get("vision_blocked")
        ):
            jpg_buf = io.BytesIO()
            img.convert("RGB").save(jpg_buf, format="JPEG", quality=88, optimize=True)
            segs, vis_warn = _ocr_page_vision(
                vision_client=vision_client,
                image_bytes=jpg_buf.getvalue(),
                mime_type="image/jpeg",
                page_num=page_num,
                page_width=page_w,
                page_height=page_h,
                source_lang=source_lang,
            )
            if segs:
                return segs, True, None
            if vis_warn:
                tess_warn = vis_warn
                low_warn = vis_warn.lower()
                if any(tok in low_warn for tok in ("403", "401", "not allowed by policy", "api key not valid", "permission_denied")):
                    with lock:
                        state["vision_blocked"] = True

        # Tier 3: RapidOCR (pure Python ONNX OCR if installed)
        with lock:
            segs, rapid_ok = _ocr_page_rapidocr(
                png_bytes=png_bytes,
                page_num=page_num,
                scale=scale,
                source_lang=source_lang,
                state=state,
            )
        if segs:
            return segs, True, None

        # Tier 4: Windows Built-in WinRT OCR (zero install for installed OS language packs)
        segs, win_ok, win_warn = _ocr_page_winocr(
            png_bytes=png_bytes,
            page_num=page_num,
            scale=scale,
            source_lang=source_lang,
            state=state,
        )
        if segs:
            return segs, True, None

        if state.get("tesseract_ok", True):
            return [], True, tess_warn

        # Neither Tesseract nor Vision/Rapid/WinOCR produced text for this scanned language
        actionable_msg = (
            tess_warn
            or win_warn
            or (
                f"Scanned page {page_num} detected, and no OCR engine for '{source_lang or 'auto'}' is active. "
                "Configure Vision AI (GEMINI_API_KEY / OPENAI_API_KEY / Ollama vision model like qwen2.5vl:3b), "
                "install Tesseract OCR, or run via Docker Compose."
            )
        )
        return [], bool(vision_client or rapid_ok or win_ok), actionable_msg

    except (ImportError, OSError):
        return (
            [],
            False,
            f"Scanned page {page_num} detected, but Pillow/OCR dependencies are unavailable.",
        )
    finally:
        if img is not None:
            try:
                img.close()
            except Exception:
                pass
        pix = None


def _ocr_page_tesseract(
    img: Any,
    page_num: int,
    scale: float,
    source_lang: str | None = None,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    try:
        import pytesseract
    except (ImportError, OSError):
        return (
            [],
            False,
            f"Scanned page {page_num} detected, but pytesseract is not installed.",
        )

    if settings.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

    tess_lang = _resolve_tesseract_lang(source_lang)

    def _run_ocr(lang_code: str):
        return pytesseract.image_to_data(
            img, lang=lang_code, output_type=pytesseract.Output.DICT
        )

    try:
        if not source_lang or source_lang == "auto":
            try:
                installed = [
                    l for l in pytesseract.get_languages(config="") if l and l != "osd"
                ]
                ordered = (["eng"] if "eng" in installed else []) + [
                    l for l in installed if l != "eng"
                ]
                lang_arg = "+".join(ordered[:5]) if ordered else "eng"
            except Exception:
                lang_arg = "eng"
        else:
            lang_arg = f"{tess_lang}+eng" if tess_lang != "eng" else "eng"

        try:
            data = _run_ocr(lang_arg)
        except pytesseract.TesseractError:
            try:
                data = _run_ocr(tess_lang)
            except pytesseract.TesseractError:
                base_lang = tess_lang.split("+")[-1]
                if base_lang != tess_lang:
                    try:
                        data = _run_ocr(base_lang)
                    except pytesseract.TesseractError:
                        data = _run_ocr("eng") if base_lang != "eng" else (_ for _ in ()).throw(
                            pytesseract.TesseractError("OCR language pack unavailable")
                        )
                elif tess_lang != "eng":
                    data = _run_ocr("eng")
                else:
                    raise
    except pytesseract.TesseractNotFoundError:
        return (
            [],
            False,
            f"Scanned page {page_num} detected, but the Tesseract OCR binary is not installed.",
        )
    except Exception as exc:
        logger.warning("Tesseract OCR failed on page %s: %s", page_num, exc)
        return [], True, f"OCR failed on page {page_num}: {exc}"

    grouped: dict[tuple[int, int], dict[str, Any]] = {}
    n_items = len(data.get("text", []))
    for i in range(n_items):
        word = (data["text"][i] or "").strip()
        if not word:
            continue
        conf = float(data["conf"][i]) if str(data["conf"][i]) != "-1" else 0.0
        if conf < 20:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]))
        x = float(data["left"][i]) * scale
        y = float(data["top"][i]) * scale
        w = float(data["width"][i]) * scale
        h = float(data["height"][i]) * scale

        entry = grouped.setdefault(
            key,
            {
                "words": [],
                "x0": x,
                "y0": y,
                "x1": x + w,
                "y1": y + h,
                "heights": [],
            },
        )
        entry["words"].append(word)
        entry["x0"] = min(entry["x0"], x)
        entry["y0"] = min(entry["y0"], y)
        entry["x1"] = max(entry["x1"], x + w)
        entry["y1"] = max(entry["y1"], y + h)
        entry["heights"].append(h)

    joiner = "" if _is_rtl_reading_order(source_lang) and str(source_lang).startswith("jpn") else " "
    raw_groups = []
    for g in grouped.values():
        text = joiner.join(g["words"]).strip()
        if text:
            avg_h = sum(g["heights"]) / len(g["heights"]) if g["heights"] else 11.0
            raw_groups.append(
                {
                    "text": text,
                    "bbox": [round(g["x0"], 2), round(g["y0"], 2), round(g["x1"], 2), round(g["y1"], 2)],
                    "avg_h": avg_h,
                }
            )

    sorted_groups = _sort_blocks_reading_order(raw_groups, source_lang)
    segments: list[dict[str, Any]] = []
    for idx, g in enumerate(sorted_groups):
        text = g["text"]
        avg_h = g["avg_h"]
        segments.append(
            {
                "segment_id": f"p{page_num}_ocr_{idx}",
                "page_number": page_num,
                "block_index": idx,
                "text": text,
                "bbox": g["bbox"],
                "font_size": round(max(8.0, min(22.0, avg_h * 0.85)), 2),
                "is_heading": avg_h >= 16.0 and len(text) <= 100,
                "source": "ocr",
                "kind": "dialogue" if len(text) <= 140 else "paragraph",
            }
        )
    return segments, True, None


def _ocr_page_vision(
    vision_client: Any,
    image_bytes: bytes,
    page_num: int,
    page_width: float,
    page_height: float,
    source_lang: str | None = None,
    mime_type: str = "image/jpeg",
) -> tuple[list[dict[str, Any]], str | None]:
    """Use a vision-capable LLM to extract comic speech bubbles & coordinates in reading order."""
    lang_hint = f" (expected language: {source_lang})" if source_lang and source_lang != "auto" else ""
    order_hint = (
        "Order bubbles in authentic manga reading order (panels top-to-bottom, right-to-left within each row)."
        if _is_rtl_reading_order(source_lang)
        else "Order blocks top-to-bottom, left-to-right."
    )
    sys_prompt = (
        "You are an expert OCR & comic speech-bubble detector. Extract ALL readable text on the page: "
        "every speech bubble, narration box, sign, AND bold/colored comic sound effect (SFX such as ダダダ!!, パッ, ドン, BAM) "
        "with accurate normalized bounding boxes [ymin, xmin, ymax, xmax] from 0 to 1000. "
        "If a page truly has no readable text, return {\"blocks\": []}. Return strictly valid JSON."
    )
    user_prompt = (
        f"Extract all speech bubbles, captions, and comic sound effects on page {page_num}{lang_hint}. {order_hint}\n"
        'Return ONLY JSON: {"blocks": [{"text": "...", "box_2d": [ymin, xmin, ymax, xmax], "kind": "dialogue|sfx|heading|paragraph"}]}'
    )
    last_exc: Exception | None = None
    for parse_try in range(2):
        try:
            parsed = vision_client.complete_json_with_image(
                system_prompt=sys_prompt,
                user_prompt=user_prompt if parse_try == 0 else user_prompt + '\nRespond ONLY with JSON object {"blocks": [...]}.',
                image_bytes=image_bytes,
                mime_type=mime_type,
                max_tokens=4096,
                temperature=0.05,
            )
            raw_list = parsed.get("blocks") or parsed.get("data") or []
            if not isinstance(raw_list, list):
                raw_list = []
            raw_blocks = []
            for row in raw_list:
                if not isinstance(row, dict):
                    continue
                txt = str(row.get("text") or "").strip()
                box = row.get("box_2d") or row.get("bbox")
                while isinstance(box, list) and len(box) == 1 and isinstance(box[0], list):
                    box = box[0]
                if not txt or not isinstance(box, list) or len(box) != 4:
                    continue
                try:
                    coords = [float(v) for v in box]
                except (TypeError, ValueError):
                    continue
                ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, c)) for c in coords]
                if xmax <= xmin or ymax <= ymin:
                    continue
                raw_blocks.append(
                    {
                        "text": txt,
                        "kind": str(row.get("kind") or "dialogue"),
                        "bbox": [
                            round((xmin / 1000.0) * page_width, 2),
                            round((ymin / 1000.0) * page_height, 2),
                            round((xmax / 1000.0) * page_width, 2),
                            round((ymax / 1000.0) * page_height, 2),
                        ],
                    }
                )
            ordered = _sort_blocks_reading_order(raw_blocks, source_lang)
            segments: list[dict[str, Any]] = []
            for idx, b in enumerate(ordered):
                h_pts = max(8.0, b["bbox"][3] - b["bbox"][1])
                segments.append(
                    {
                        "segment_id": f"p{page_num}_vis_{idx}",
                        "page_number": page_num,
                        "block_index": idx,
                        "text": b["text"],
                        "bbox": b["bbox"],
                        "font_size": round(max(8.5, min(16.0, h_pts * 0.22)), 2),
                        "is_heading": b["kind"] == "heading",
                        "source": "vision_ocr",
                        "kind": b["kind"],
                    }
                )
            return segments, None
        except ValueError as exc:
            last_exc = exc
            if parse_try == 0:
                continue
        except Exception as exc:
            last_exc = exc
            break
    logger.warning("Vision OCR failed on page %s: %s", page_num, last_exc)
    return [], f"Vision OCR failed on page {page_num}: {last_exc}"


def _ocr_page_rapidocr(
    png_bytes: bytes,
    page_num: int,
    scale: float,
    source_lang: str | None,
    state: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool]:
    if not state.get("rapidocr_attempted"):
        state["rapidocr_attempted"] = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            state["rapidocr_reader"] = RapidOCR()
        except Exception:
            state["rapidocr_reader"] = None
    reader = state.get("rapidocr_reader")
    if reader is None:
        return [], False
    try:
        result, _ = reader(png_bytes)
        raw_blocks = []
        for item in result or []:
            if len(item) < 2:
                continue
            pts, txt = item[0], str(item[1] or "").strip()
            if not txt or not pts:
                continue
            xs = [float(p[0]) * scale for p in pts]
            ys = [float(p[1]) * scale for p in pts]
            raw_blocks.append(
                {
                    "text": txt,
                    "bbox": [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)],
                }
            )
        ordered = _sort_blocks_reading_order(raw_blocks, source_lang)
        segments = [
            {
                "segment_id": f"p{page_num}_rapid_{idx}",
                "page_number": page_num,
                "block_index": idx,
                "text": b["text"],
                "bbox": b["bbox"],
                "font_size": 10.5,
                "is_heading": False,
                "source": "rapidocr",
                "kind": "dialogue" if len(b["text"]) <= 140 else "paragraph",
            }
            for idx, b in enumerate(ordered)
        ]
        return segments, True
    except Exception as exc:
        logger.warning("RapidOCR failed on page %s: %s", page_num, exc)
        return [], True


def _ocr_page_winocr(
    png_bytes: bytes,
    page_num: int,
    scale: float,
    source_lang: str | None,
    state: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Use built-in Windows 10/11 OCR when matching Windows OCR language pack is installed."""
    global _WINOCR_LANG_CACHE
    if sys.platform != "win32":
        return [], False, None

    if not state.get("winocr_checked"):
        state["winocr_checked"] = True
        if _WINOCR_LANG_CACHE is None:
            try:
                cmd = (
                    "[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null; "
                    "[Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages.LanguageTag"
                )
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", cmd],
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                _WINOCR_LANG_CACHE = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            except Exception:
                _WINOCR_LANG_CACHE = []

        prefix_map = {
            "eng": "en",
            "jpn": "ja",
            "kor": "ko",
            "zho": "zh",
            "hin": "hi",
            "tam": "ta",
            "tel": "te",
            "spa": "es",
            "fra": "fr",
            "deu": "de",
            "ara": "ar",
        }
        src_prefix = (source_lang or "eng").split("_")[0].lower()
        wanted = prefix_map.get(src_prefix, src_prefix[:2])
        matched = next((tag for tag in _WINOCR_LANG_CACHE if tag.lower().startswith(wanted)), None)
        if not matched and (not source_lang or source_lang == "auto") and _WINOCR_LANG_CACHE:
            matched = _WINOCR_LANG_CACHE[0]
        state["winocr_tag"] = matched

    lang_tag = state.get("winocr_tag")
    if not lang_tag:
        installed_str = ", ".join(_WINOCR_LANG_CACHE or []) or "none"
        return (
            [],
            False,
            f"Windows OCR does not have language pack for '{source_lang or 'auto'}' installed (installed: {installed_str}).",
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(png_bytes)
            tmp_path = tf.name
        ps_script = (
            "Add-Type -AssemblyName System.Runtime.WindowsRuntime;"
            "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0];"
            "function Await($op, $t) { $m = $asTask.MakeGenericMethod($t); $tsk = $m.Invoke($null, @($op)); $tsk.Wait(); return $tsk.Result };"
            "[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null;"
            "[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null;"
            "[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null;"
            "[Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime] | Out-Null;"
            f"$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{tmp_path}')) ([Windows.Storage.StorageFile]);"
            "$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream]);"
            "$dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder]);"
            "$bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]);"
            f"$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('{lang_tag}'));"
            "$res = Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult]);"
            "$lines = $res.Lines | ForEach-Object { "
            "$ws = $_.Words; $minX=($ws | ForEach-Object { $_.BoundingRect.X } | Measure-Object -Minimum).Minimum; "
            "$minY=($ws | ForEach-Object { $_.BoundingRect.Y } | Measure-Object -Minimum).Minimum; "
            "$maxX=($ws | ForEach-Object { $_.BoundingRect.X + $_.BoundingRect.Width } | Measure-Object -Maximum).Maximum; "
            "$maxY=($ws | ForEach-Object { $_.BoundingRect.Y + $_.BoundingRect.Height } | Measure-Object -Maximum).Maximum; "
            "[PSCustomObject]@{ text=$_.Text; bbox=@($minX,$minY,$maxX,$maxY) } };"
            "@($lines) | ConvertTo-Json -Compress"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=25,
        )
        raw_out = (proc.stdout or "").strip()
        if not raw_out:
            return [], True, None
        parsed = json.loads(raw_out)
        if isinstance(parsed, dict):
            parsed = [parsed]
        raw_blocks = []
        for item in parsed:
            txt = str(item.get("text") or "").strip()
            bb = item.get("bbox") or []
            if txt and len(bb) == 4:
                raw_blocks.append(
                    {
                        "text": txt,
                        "bbox": [round(float(v) * scale, 2) for v in bb],
                    }
                )
        ordered = _sort_blocks_reading_order(raw_blocks, source_lang)
        segments = [
            {
                "segment_id": f"p{page_num}_win_{idx}",
                "page_number": page_num,
                "block_index": idx,
                "text": b["text"],
                "bbox": b["bbox"],
                "font_size": 10.5,
                "is_heading": False,
                "source": "winocr",
                "kind": "dialogue" if len(b["text"]) <= 140 else "paragraph",
            }
            for idx, b in enumerate(ordered)
        ]
        return segments, True, None
    except Exception as exc:
        logger.warning("Windows OCR failed on page %s: %s", page_num, exc)
        return [], True, None
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _extract_docx(path: Path) -> dict[str, Any]:
    """Extract paragraphs and tables from DOCX using python-docx or OpenXML fallback."""
    try:
        from docx import Document

        doc = Document(str(path))
        segments: list[dict[str, Any]] = []
        idx = 0
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "Normal") or "Normal"
            is_heading = style_name.lower().startswith("heading") or style_name.lower() == "title"
            segments.append(
                {
                    "segment_id": f"docx_p{idx}",
                    "page_number": 1,
                    "block_index": idx,
                    "text": text,
                    "bbox": None,
                    "font_size": 14.0 if is_heading else 11.0,
                    "is_heading": is_heading,
                    "style": style_name,
                    "source": "python-docx",
                    "kind": "heading" if is_heading else "paragraph",
                }
            )
            idx += 1

        for t_idx, table in enumerate(doc.tables):
            for r_idx, row in enumerate(table.rows):
                for c_idx, cell in enumerate(row.cells):
                    text = cell.text.strip()
                    if not text:
                        continue
                    segments.append(
                        {
                            "segment_id": f"docx_t{t_idx}_r{r_idx}_c{c_idx}",
                            "page_number": 1,
                            "block_index": idx,
                            "text": text,
                            "bbox": None,
                            "font_size": 10.5,
                            "is_heading": False,
                            "style": "Table",
                            "source": "python-docx",
                            "kind": "table_cell",
                        }
                    )
                    idx += 1

        full_text = "\n\n".join(s["text"] for s in segments)
        return {
            "text": full_text,
            "pages": 1,
            "pages_meta": [{"page_number": 1, "width": 595.0, "height": 842.0, "used_ocr": False, "segments_count": len(segments)}],
            "segments": segments,
            "method": "python-docx",
            "ocr_pages": [],
            "ocr_available": True,
            "warnings": [],
        }
    except ImportError:
        return _extract_docx_xml_fallback(path)
    except Exception as exc:
        raise RuntimeError(f"DOCX extraction failed: {exc}") from exc


def _extract_docx_xml_fallback(path: Path) -> dict[str, Any]:
    """Pure-Python OpenXML DOCX reader when python-docx is not installed."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    segments: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        idx = 0
        for p in root.findall(".//w:body/w:p", ns):
            texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
            text = "".join(texts).strip()
            if not text:
                continue
            p_style = p.find("./w:pPr/w:pStyle", ns)
            style_val = p_style.attrib.get(f"{{{ns['w']}}}val", "Normal") if p_style is not None else "Normal"
            is_heading = "heading" in style_val.lower() or "title" in style_val.lower()
            segments.append(
                {
                    "segment_id": f"docx_p{idx}",
                    "page_number": 1,
                    "block_index": idx,
                    "text": text,
                    "bbox": None,
                    "font_size": 14.0 if is_heading else 11.0,
                    "is_heading": is_heading,
                    "style": style_val,
                    "source": "docx-xml",
                    "kind": "heading" if is_heading else "paragraph",
                }
            )
            idx += 1
    except Exception as exc:
        raise RuntimeError(f"DOCX extraction failed: {exc}") from exc

    full_text = "\n\n".join(s["text"] for s in segments)
    return {
        "text": full_text,
        "pages": 1,
        "pages_meta": [{"page_number": 1, "width": 595.0, "height": 842.0, "used_ocr": False, "segments_count": len(segments)}],
        "segments": segments,
        "method": "docx-xml",
        "ocr_pages": [],
        "ocr_available": True,
        "warnings": ["python-docx not installed; used built-in OpenXML extractor."],
    }


def _extract_pdf_pure_python_fallback(path: Path, reason: str) -> dict[str, Any]:
    """Minimal pure-Python PDF content-stream text extractor when PyMuPDF is unavailable."""
    raw = path.read_bytes()
    streams = re.findall(rb"stream\r?\n(.*?)\r?\n?endstream", raw, re.DOTALL)
    extracted_lines: list[str] = []

    for stream in streams:
        decoded = stream.strip()
        if decoded.endswith(b"~>"):
            try:
                decoded = base64.a85decode(decoded, adobe=True)
            except Exception:
                pass
        try:
            decoded = zlib.decompress(decoded)
        except zlib.error:
            pass
        text_str = decoded.decode("latin-1", errors="ignore")
        # Extract literal strings inside PDF text operators (Tj / TJ)
        for match in re.finditer(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*(?:Tj|'|\"|\])", text_str):
            token = (
                match.group(1)
                .replace(r"\(", "(")
                .replace(r"\)", ")")
                .replace(r"\\", "\\")
                .strip()
            )
            if token:
                extracted_lines.append(token)

    # Merge contiguous tokens cleanly into segments
    segments: list[dict[str, Any]] = []
    for idx, line in enumerate(extracted_lines):
        segments.append(
            {
                "segment_id": f"p1_fb_{idx}",
                "page_number": 1,
                "block_index": idx,
                "text": line,
                "bbox": [72.0, max(60.0, 760.0 - idx * 24.0), 520.0, max(78.0, 778.0 - idx * 24.0)],
                "font_size": 11.0,
                "is_heading": idx == 0 and len(line) < 90,
                "source": "pdf-stream-fallback",
                "kind": "heading" if (idx == 0 and len(line) < 90) else "paragraph",
            }
        )

    return {
        "text": "\n\n".join(s["text"] for s in segments),
        "pages": 1,
        "pages_meta": [{"page_number": 1, "width": 595.0, "height": 842.0, "used_ocr": False, "segments_count": len(segments)}],
        "segments": segments,
        "method": "pdf-stream-fallback",
        "ocr_pages": [],
        "ocr_available": False,
        "warnings": [f"PyMuPDF unavailable ({reason}); used pure-Python stream extractor."],
    }
