"""Output document generation: layout-preserving PDF, clean PDF, DOCX, and TXT."""
from __future__ import annotations

import html
import logging
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable
from xml.sax.saxutils import escape as xml_escape

from app.core.config import settings

logger = logging.getLogger(__name__)

# Candidate Unicode fonts on Windows and Linux containers
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\Nirmala.ttc",
    r"C:\Windows\Fonts\YuGothR.ttc",
    r"C:\Windows\Fonts\msgothic.ttc",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]

_NOTO_DIR = Path("/usr/share/fonts/truetype/noto")
_SCRIPT_FONT_FILES = {
    "Deva": "NotoSansDevanagari-Regular.ttf",
    "Telu": "NotoSansTelugu-Regular.ttf",
    "Taml": "NotoSansTamil-Regular.ttf",
    "Beng": "NotoSansBengali-Regular.ttf",
    "Gujr": "NotoSansGujarati-Regular.ttf",
    "Knda": "NotoSansKannada-Regular.ttf",
    "Mlym": "NotoSansMalayalam-Regular.ttf",
    "Guru": "NotoSansGurmukhi-Regular.ttf",
    "Orya": "NotoSansOriya-Regular.ttf",
    "Sinh": "NotoSansSinhala-Regular.ttf",
    "Arab": "NotoNaskhArabic-Regular.ttf",
    "Hebr": "NotoSerifHebrew-Regular.ttf",
    "Thai": "NotoSansThai-Regular.ttf",
    "Mymr": "NotoSansMyanmar-Regular.ttf",
    "Khmr": "NotoSerifKhmer-Regular.ttf",
    "Ethi": "NotoSansEthiopic-Regular.ttf",
    "Geor": "NotoSansGeorgian-Regular.ttf",
    "Armn": "NotoSerifArmenian-Regular.ttf",
    "Jpan": "NotoSansCJKjp-Regular.otf",
    "Hans": "NotoSansCJKsc-Regular.otf",
    "Hant": "NotoSansCJKtc-Regular.otf",
    "Hang": "NotoSansCJKkr-Regular.otf",
}


def _find_unicode_font(target_lang: str | None = None) -> str | None:
    if target_lang and "_" in target_lang and _NOTO_DIR.exists():
        script = target_lang.split("_", 1)[1]
        font_file = _SCRIPT_FONT_FILES.get(script)
        if font_file and (_NOTO_DIR / font_file).exists():
            return str(_NOTO_DIR / font_file)
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None


def _get_pymupdf_font_context(target_lang: str | None = None) -> tuple[Any | None, str, str]:
    """Return (Archive, CSS, font-family-stack) for Noto Unicode PDF rendering."""
    import pymupdf as fitz

    if not _NOTO_DIR.exists():
        return None, "", "sans-serif"

    css_rules: list[str] = []
    families: list[str] = []

    if target_lang and "_" in target_lang:
        script = target_lang.split("_", 1)[1]
        script_ttf = _SCRIPT_FONT_FILES.get(script)
        if script_ttf and (_NOTO_DIR / script_ttf).exists():
            css_rules.append(f"@font-face {{ font-family: AIDocTarget; src: url({script_ttf}); }}")
            families.append("AIDocTarget")

    if (_NOTO_DIR / "NotoSans-Regular.ttf").exists():
        css_rules.append("@font-face { font-family: AIDocBase; src: url(NotoSans-Regular.ttf); }")
        families.append("AIDocBase")

    families.append("sans-serif")
    archive = fitz.Archive(str(_NOTO_DIR)) if css_rules else None
    return archive, "\n".join(css_rules), ", ".join(families)


def generate_outputs(
    job_id: str,
    source_path: str,
    original_filename: str,
    pipeline_result: dict[str, Any],
    output_mode: str = "both",
    include_explanations: bool = False,
    progress_cb: Callable[[int, str, str], None] | None = None,
    cancel_cb: Callable[[], None] | None = None,
) -> dict[str, str]:
    """
    Generate downloadable translated PDF, DOCX, and TXT files in OUTPUT_DIR.

    Returns dict with filenames: {"pdf": ..., "docx": ..., "txt": ...}
    """
    out_dir = Path(settings.OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    segments: list[dict[str, Any]] = pipeline_result.get("segments", [])
    summary: str | None = pipeline_result.get("summary")
    context_profile: dict[str, Any] = pipeline_result.get("context_profile", {})
    src_ext = Path(source_path).suffix.lower()

    pdf_name = f"translated_{job_id}.pdf"
    docx_name = f"translated_{job_id}.docx"
    txt_name = f"translated_{job_id}.txt"

    pdf_path = out_dir / pdf_name
    docx_path = out_dir / docx_name
    txt_path = out_dir / txt_name

    # 1. Generate PDF
    try:
        import pymupdf as fitz  # noqa: F401
        fitz_available = True
    except (ImportError, OSError):
        fitz_available = False

    target_lang = pipeline_result.get("target_lang")

    if cancel_cb:
        cancel_cb()
    if fitz_available:
        if src_ext == ".pdf" and output_mode in {"preserve_layout", "both"}:
            _generate_layout_preserving_pdf(
                source_pdf=Path(source_path),
                dest_pdf=pdf_path,
                segments=segments,
                summary=summary,
                target_lang=target_lang,
                include_explanations=include_explanations,
                append_clean_explanations=(output_mode == "both"),
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
            )
        else:
            _generate_clean_pdf(
                dest_pdf=pdf_path,
                title=f"Translated: {original_filename}",
                pipeline_result=pipeline_result,
                include_explanations=include_explanations,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
            )
    else:
        _generate_reportlab_pdf(
            dest_pdf=pdf_path,
            title=f"Translated: {original_filename}",
            pipeline_result=pipeline_result,
            include_explanations=include_explanations,
        )

    # 2. Generate DOCX
    if cancel_cb:
        cancel_cb()
    if progress_cb:
        progress_cb(97, "generating_output", "Generating translated DOCX document")
    _generate_docx(
        source_path=Path(source_path),
        dest_docx=docx_path,
        title=f"Translated: {original_filename}",
        pipeline_result=pipeline_result,
        include_explanations=include_explanations,
    )

    # 3. Generate TXT
    if cancel_cb:
        cancel_cb()
    if progress_cb:
        progress_cb(99, "generating_output", "Generating TXT and AI chat search index")
    _generate_txt(
        dest_txt=txt_path,
        pipeline_result=pipeline_result,
        context_profile=context_profile,
        include_explanations=include_explanations,
    )

    return {
        "pdf": pdf_name,
        "docx": docx_name,
        "txt": txt_name,
    }


def _sample_box_colors(page_pix: Any, rect: Any) -> tuple[tuple[float, float, float], str, tuple[float, float, float]]:
    """
    Sample interior + edge pixels of rect at 72 DPI to match comic speech-bubble fill cleanly
    (preferring bright bubble fill over dark ink strokes or night-sky edges) and choose high-contrast text color.
    """
    try:
        w, h = int(page_pix.width), int(page_pix.height)
        x0 = max(0, min(w - 1, int(rect.x0)))
        y0 = max(0, min(h - 1, int(rect.y0)))
        x1 = max(0, min(w - 1, int(rect.x1)))
        y1 = max(0, min(h - 1, int(rect.y1)))
        bw = max(1, x1 - x0)
        bh = max(1, y1 - y0)
        ix0 = min(x1, x0 + max(1, bw // 5))
        ix1 = max(x0, x1 - max(1, bw // 5))
        iy0 = min(y1, y0 + max(1, bh // 5))
        iy1 = max(y0, y1 - max(1, bh // 5))
        mx = (x0 + x1) // 2
        my = (y0 + y1) // 2
        pts = [
            (ix0, iy0), (ix1, iy0), (ix0, iy1), (ix1, iy1),
            (mx, iy0), (mx, iy1), (ix0, my), (ix1, my),
            (mx, my), (x0, my), (x1, my),
        ]
        samples = [page_pix.pixel(px, py)[:3] for px, py in pts]
        bright = [
            c for c in samples
            if (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255.0 >= 0.68
        ]
        pool = bright if len(bright) >= 3 else [c for c in samples if not (c[0] < 45 and c[1] < 45 and c[2] < 45)] or samples
        rs = sorted(c[0] for c in pool)
        gs = sorted(c[1] for c in pool)
        bs = sorted(c[2] for c in pool)
        mid = len(pool) // 2
        bg_rgb = (rs[mid] / 255.0, gs[mid] / 255.0, bs[mid] / 255.0)
        luminance = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
        if luminance >= 0.45:
            return bg_rgb, "#111827", (0.07, 0.09, 0.15)
        return bg_rgb, "#f8fafc", (0.97, 0.98, 0.99)
    except Exception:
        return (1.0, 1.0, 1.0), "#111827", (0.07, 0.09, 0.15)


def _render_pdf_page_inplace(
    page: Any,
    page_segs: list[dict[str, Any]],
    font_archive: Any | None,
    font_css: str,
    font_stack: str,
    fitz: Any,
) -> bool:
    """
    Redact and render translated boxes onto a single PDF page cleanly.
    Returns True if non-ASCII/HTML font rendering was used on this page.
    """
    if not page_segs:
        return False

    needs_pixmap = any(
        seg.get("source") in {"ocr", "vision_ocr", "rapidocr", "winocr"}
        or seg.get("kind") in {"dialogue", "sfx"}
        for seg in page_segs
    )
    page_pix = page.get_pixmap(dpi=72, alpha=False) if needs_pixmap else None

    redacted_boxes: list[tuple[Any, dict[str, Any], tuple[float, float, float], str, tuple[float, float, float]]] = []
    for seg in page_segs:
        bbox = seg.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        rect = fitz.Rect(bbox)
        padded = fitz.Rect(
            max(0, rect.x0 - 1.5),
            max(0, rect.y0 - 1.5),
            min(page.rect.width, rect.x1 + 2.0),
            min(page.rect.height, rect.y1 + 2.0),
        )
        if padded.width < 8 or padded.height < 8:
            continue
        if page_pix is not None:
            bg_rgb, text_hex, text_rgb = _sample_box_colors(page_pix, padded)
        else:
            bg_rgb, text_hex, text_rgb = (1.0, 1.0, 1.0), "#111827", (0.07, 0.09, 0.15)
        page.add_redact_annot(padded, fill=bg_rgb)
        redacted_boxes.append((padded, seg, bg_rgb, text_hex, text_rgb))

    if redacted_boxes:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)

    used_custom_fonts = False
    for rect, seg, bg_rgb, text_hex, text_rgb in redacted_boxes:
        t_text = (seg.get("translated_text") or "").strip()
        if not t_text:
            continue
        is_comic_box = seg.get("source") in {"ocr", "vision_ocr", "rapidocr", "winocr"} or seg.get("kind") in {"dialogue", "sfx"}
        if seg.get("source") in {"ocr", "vision_ocr", "rapidocr", "winocr"}:
            try:
                page.draw_rect(rect, color=bg_rgb, fill=bg_rgb, radius=0.08)
            except TypeError:
                page.draw_rect(rect, color=bg_rgb, fill=bg_rgb)

        base_size = float(seg.get("font_size") or 10.5)
        base_size = max(7.5, min(16.0, base_size))
        is_sfx = seg.get("kind") == "sfx"
        weight = "800" if is_sfx else ("700" if seg.get("is_heading") else "500")
        display_text = t_text.upper() if is_sfx and t_text.isascii() else t_text

        if not is_comic_box and display_text.isascii():
            fitted = False
            for scale in (1.0, 0.85, 0.72, 0.6):
                rc = page.insert_textbox(
                    rect,
                    display_text,
                    fontsize=max(5.5, base_size * scale),
                    fontname="helv",
                    color=text_rgb,
                )
                if rc >= 0:
                    fitted = True
                    break
            if fitted:
                continue

        used_custom_fonts = True
        safe_html = html.escape(display_text).replace("\n", "<br/>")
        align_css = "text-align: center; padding: 2pt 3pt;" if is_comic_box else ""
        snippet = (
            f'<div style="font-family: {font_stack}; font-size: {base_size:.1f}pt; '
            f'font-weight: {weight}; line-height: 1.24; color: {text_hex}; {align_css}">'
            f"{safe_html}</div>"
        )
        try:
            kwargs: dict[str, Any] = {"scale_low": 0.35}
            if font_css:
                kwargs["css"] = font_css
            if font_archive is not None:
                kwargs["archive"] = font_archive
            rc, _ = page.insert_htmlbox(rect, snippet, **kwargs)
            if rc < 0:
                page.insert_textbox(
                    rect,
                    t_text,
                    fontsize=max(6.5, base_size * 0.85),
                    color=text_rgb,
                )
        except Exception:
            page.insert_textbox(
                rect,
                t_text,
                fontsize=max(6.5, base_size * 0.85),
                color=text_rgb,
            )
    page_pix = None
    return used_custom_fonts


def _generate_layout_preserving_pdf(
    source_pdf: Path,
    dest_pdf: Path,
    segments: list[dict[str, Any]],
    summary: str | None = None,
    target_lang: str | None = None,
    include_explanations: bool = False,
    append_clean_explanations: bool = False,
    progress_cb: Callable[[int, str, str], None] | None = None,
    cancel_cb: Callable[[], None] | None = None,
) -> None:
    """
    Replace original text boxes on each PDF page with translated text while preserving
    original artwork, images, comic panels, and page dimensions.
    Uses bounded parallel chunk reconstruction + streaming merge for 120+ page PDFs.
    """
    import pymupdf as fitz

    font_archive, font_css, font_stack = _get_pymupdf_font_context(target_lang)

    by_page: dict[int, list[dict[str, Any]]] = {}
    for seg in segments:
        by_page.setdefault(int(seg.get("page_number", 1)), []).append(seg)

    # Single in-memory pass with garbage=0 and skipped base14 font subsetting is faster in PyMuPDF C engine
    # than chunked insert_pdf() temp copies across GIL/global MuPDF locks.
    doc = fitz.open(str(source_pdf))
    try:
        total_pages = max(1, len(doc))
        progress_step = max(1, total_pages // 15)
        any_custom_font = False
        for page_idx, page in enumerate(doc):
            if cancel_cb and page_idx % 10 == 0:
                cancel_cb()
            page_num = page_idx + 1
            if progress_cb and (page_idx % progress_step == 0 or page_num == total_pages):
                pct = 92 + int((page_num / total_pages) * 4)
                progress_cb(
                    min(96, pct),
                    "generating_output",
                    f"Building translated PDF (page {page_num}/{total_pages})",
                )
            if _render_pdf_page_inplace(
                page, by_page.get(page_num, []), font_archive, font_css, font_stack, fitz
            ):
                any_custom_font = True

        if cancel_cb:
            cancel_cb()
        has_explanations = include_explanations and any(s.get("explanation") for s in segments)
        if summary or (has_explanations and (include_explanations or append_clean_explanations)):
            _append_notes_pages_to_pdf(
                doc, segments, summary, include_explanations=has_explanations, target_lang=target_lang
            )
            any_custom_font = True

        if cancel_cb:
            cancel_cb()
        if progress_cb:
            progress_cb(96, "generating_output", "Finalizing translated PDF file")
        if any_custom_font or total_pages <= 40:
            try:
                doc.subset_fonts()
            except Exception:
                pass
        doc.save(str(dest_pdf), garbage=(2 if total_pages <= 30 else 0), deflate=(total_pages <= 200))
    finally:
        doc.close()


def _append_notes_pages_to_pdf(
    doc: Any,
    segments: list[dict[str, Any]],
    summary: str | None,
    include_explanations: bool,
    target_lang: str | None = None,
) -> None:
    _, _, font_stack = _get_pymupdf_font_context(target_lang)
    parts: list[str] = [
        f'<h2 style="font-family: {font_stack}; color: #1e293b; margin-bottom: 8px;">'
        "AI Reading Companion &amp; Notes</h2>"
    ]
    if summary:
        parts.append(
            f'<div style="background-color: #eef2ff; border-left: 3px solid #4f46e5; '
            f'padding: 10px 12px; margin-bottom: 14px; font-family: {font_stack}; font-size: 10pt; color: #1e293b;">'
            f"<b>Summary:</b> {html.escape(summary)}</div>"
        )
    if include_explanations:
        for seg in segments:
            expl = (seg.get("explanation") or "").strip()
            if not expl:
                continue
            t_text = html.escape(seg.get("translated_text", ""))
            parts.append(
                f'<div style="background-color: #f8fafc; border: 1px solid #e2e8f0; '
                f'padding: 8px 10px; margin-bottom: 8px; font-family: {font_stack};">'
                f'<div style="font-size: 9.5pt; color: #0f172a; margin-bottom: 4px;">{t_text}</div>'
                f'<div style="font-size: 8.5pt; color: #475569;"><i>Note: {html.escape(expl)}</i></div>'
                "</div>"
            )
    if len(parts) > 1:
        _write_html_blocks_pages(doc, parts, target_lang=target_lang)


def _generate_clean_pdf(
    dest_pdf: Path,
    title: str,
    pipeline_result: dict[str, Any],
    include_explanations: bool = False,
    progress_cb: Callable[[int, str, str], None] | None = None,
    cancel_cb: Callable[[], None] | None = None,
) -> None:
    """Create a clean, readable translated PDF document."""
    import pymupdf as fitz

    target_lang = pipeline_result.get("target_lang")
    _, _, font_stack = _get_pymupdf_font_context(target_lang)

    doc = fitz.open()
    try:
        context_profile = pipeline_result.get("context_profile", {})
        summary = pipeline_result.get("summary")
        segments = pipeline_result.get("segments", [])
        src_name = pipeline_result.get("source_lang_name", "")
        tgt_name = pipeline_result.get("target_lang_name", "")

        blocks: list[str] = [
            f'<h1 style="font-family: {font_stack}; font-size: 17pt; color: #0f172a; margin-bottom: 4px;">{html.escape(title)}</h1>',
            f'<p style="font-family: {font_stack}; font-size: 9pt; color: #64748b; margin-top: 0; margin-bottom: 14px;">'
            f"{html.escape(src_name)} &rarr; {html.escape(tgt_name)} &bull; Genre: {html.escape(str(context_profile.get('genre', 'general')).title())}</p>",
        ]

        if summary:
            blocks.append(
                f'<div style="background-color: #eef2ff; border-left: 3px solid #4f46e5; '
                f'padding: 10px 12px; margin-bottom: 14px; font-family: {font_stack}; font-size: 10pt; color: #1e293b;">'
                f"<b>Executive Summary:</b> {html.escape(summary)}</div>"
            )

        for seg in segments:
            t_text = html.escape(seg.get("translated_text", "")).replace("\n", "<br/>")
            if not t_text:
                continue
            if seg.get("is_heading"):
                blocks.append(
                    f'<h3 style="font-family: {font_stack}; font-size: 12.5pt; color: #1e293b; margin: 12px 0 6px 0;">{t_text}</h3>'
                )
            else:
                blocks.append(
                    f'<p style="font-family: {font_stack}; font-size: 10.5pt; line-height: 1.45; color: #111827; margin: 0 0 8px 0;">{t_text}</p>'
                )
            if include_explanations and seg.get("explanation"):
                expl = html.escape(seg["explanation"])
                blocks.append(
                    f'<div style="background-color: #f1f5f9; border-left: 2px solid #94a3b8; '
                    f'padding: 5px 10px; margin: 0 0 10px 8px; font-family: {font_stack}; font-size: 8.8pt; color: #475569;">'
                    f"<i>Context note: {expl}</i></div>"
                )

        # Fast single-pass Story pagination (~50x faster than per-block insert_htmlbox on large DOCX/clean exports)
        try:
            font_archive, font_css, _ = _get_pymupdf_font_context(target_lang)
            full_html = f"<html><body>{''.join(blocks)}</body></html>"
            story_kwargs: dict[str, Any] = {"html": full_html}
            if font_css:
                story_kwargs["user_css"] = font_css
            if font_archive is not None:
                story_kwargs["archive"] = font_archive
            story = fitz.Story(**story_kwargs)
            writer = fitz.DocumentWriter(str(dest_pdf))
            mediabox = fitz.Rect(0, 0, 595.0, 842.0)
            body_rect = fitz.Rect(48.0, 48.0, 547.0, 794.0)
            try:
                more = 1
                page_counter = 0
                while more:
                    if cancel_cb and page_counter % 20 == 0:
                        cancel_cb()
                    dev = writer.begin_page(mediabox)
                    more, _ = story.place(body_rect)
                    story.draw(dev, fitz.Identity)
                    writer.end_page()
                    page_counter += 1
                    if page_counter > 5000:
                        break
                writer.close()
            finally:
                del writer
            if progress_cb:
                progress_cb(96, "generating_output", "Finalizing translated PDF file")
            return
        except Exception as story_exc:
            logger.debug("fitz.Story clean PDF fallback to block paginator: %s", story_exc)

        _write_html_blocks_pages(
            doc,
            blocks,
            target_lang=target_lang,
            progress_cb=progress_cb,
            cancel_cb=cancel_cb,
        )
        if cancel_cb:
            cancel_cb()
        if progress_cb:
            progress_cb(96, "generating_output", "Finalizing translated PDF file")
        try:
            doc.subset_fonts()
        except Exception:
            pass
        doc.save(str(dest_pdf), garbage=(2 if len(doc) <= 30 else 0), deflate=True)
    finally:
        doc.close()


def _write_html_blocks_pages(
    doc: Any,
    blocks: list[str],
    target_lang: str | None = None,
    progress_cb: Callable[[int, str, str], None] | None = None,
    cancel_cb: Callable[[], None] | None = None,
) -> None:
    """Paginate HTML blocks across A4 pages using PyMuPDF insert_htmlbox."""
    import pymupdf as fitz

    font_archive, font_css, _ = _get_pymupdf_font_context(target_lang)
    page_w, page_h = 595.0, 842.0
    margin_x, margin_y = 48.0, 48.0
    max_y = page_h - margin_y

    page = doc.new_page(width=page_w, height=page_h)
    y = margin_y

    extra: dict[str, Any] = {}
    if font_css:
        extra["css"] = font_css
    if font_archive is not None:
        extra["archive"] = font_archive

    total_blocks = max(1, len(blocks))
    step = max(1, total_blocks // 12)
    for idx, block_html in enumerate(blocks):
        if cancel_cb and idx % 10 == 0:
            cancel_cb()
        if progress_cb and (idx % step == 0 or idx + 1 == total_blocks):
            pct = 92 + int(((idx + 1) / total_blocks) * 4)
            progress_cb(
                min(96, pct),
                "generating_output",
                f"Formatting translated PDF ({idx + 1}/{total_blocks} blocks)",
            )
        avail_h = max_y - y
        if avail_h < 28.0:
            page = doc.new_page(width=page_w, height=page_h)
            y = margin_y
            avail_h = max_y - y

        rect = fitz.Rect(margin_x, y, page_w - margin_x, max_y)
        spare, _ = page.insert_htmlbox(rect, block_html, scale_low=1.0, **extra)
        if spare < 0:
            if y > margin_y + 1.0:
                page = doc.new_page(width=page_w, height=page_h)
                y = margin_y
                avail_h = max_y - y
                rect = fitz.Rect(margin_x, y, page_w - margin_x, max_y)
            spare, _ = page.insert_htmlbox(rect, block_html, scale_low=0.35, **extra)

        used_h = avail_h - max(0.0, spare)
        y += max(16.0, used_h + 6.0)


def _generate_reportlab_pdf(
    dest_pdf: Path,
    title: str,
    pipeline_result: dict[str, Any],
    include_explanations: bool = False,
) -> None:
    """Generate a clean, styled PDF via ReportLab when PyMuPDF is unavailable."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    font_name = "Helvetica"
    unicode_font = _find_unicode_font(pipeline_result.get("target_lang"))
    if unicode_font and unicode_font.lower().endswith(".ttf"):
        try:
            pdfmetrics.registerFont(TTFont("CustomUnicode", unicode_font))
            font_name = "CustomUnicode"
        except Exception:
            pass

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("AIDocTitle", parent=styles["Heading1"], fontName=font_name, fontSize=16, spaceAfter=8)
    meta_style = ParagraphStyle("AIDocMeta", parent=styles["Normal"], fontName=font_name, fontSize=9, textColor=colors.HexColor("#64748b"), spaceAfter=14)
    heading_style = ParagraphStyle("AIDocHeading", parent=styles["Heading2"], fontName=font_name, fontSize=12, spaceBefore=10, spaceAfter=4)
    body_style = ParagraphStyle("AIDocBody", parent=styles["Normal"], fontName=font_name, fontSize=10.5, leading=14, spaceAfter=6)
    note_style = ParagraphStyle(
        "AIDocNote",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569"),
        backColor=colors.HexColor("#f1f5f9"),
        borderPadding=6,
        leftIndent=10,
        spaceAfter=10,
    )

    story = [
        Paragraph(html.escape(title), title_style),
        Paragraph(
            html.escape(
                f"{pipeline_result.get('source_lang_name', '')} -> {pipeline_result.get('target_lang_name', '')}"
            ),
            meta_style,
        ),
    ]

    summary = pipeline_result.get("summary")
    if summary:
        story.append(Paragraph(f"<b>Summary:</b> {html.escape(summary)}", note_style))
        story.append(Spacer(1, 6))

    for seg in pipeline_result.get("segments", []):
        t_text = (seg.get("translated_text") or "").strip()
        if not t_text:
            continue
        style = heading_style if seg.get("is_heading") else body_style
        story.append(Paragraph(html.escape(t_text), style))
        if include_explanations and seg.get("explanation"):
            story.append(Paragraph(f"<i>Context note: {html.escape(seg['explanation'])}</i>", note_style))

    doc = SimpleDocTemplate(str(dest_pdf), pagesize=A4)
    doc.build(story)


def _generate_docx(
    source_path: Path,
    dest_docx: Path,
    title: str,
    pipeline_result: dict[str, Any],
    include_explanations: bool = False,
) -> None:
    """Generate translated DOCX (preserving original DOCX styles if source is DOCX)."""
    segments = pipeline_result.get("segments", [])
    summary = pipeline_result.get("summary")

    try:
        from docx import Document
        from docx.shared import Pt, RGBColor
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        def _shade_paragraph(para, hex_fill: str = "F1F5F9") -> None:
            pPr = para._p.get_or_add_pPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), hex_fill)
            pPr.append(shd)

        if source_path.suffix.lower() == ".docx" and source_path.exists():
            doc = Document(str(source_path))
            para_map = {
                s["segment_id"]: s for s in segments if str(s.get("segment_id", "")).startswith("docx_p")
            }
            p_idx = 0
            for para in list(doc.paragraphs):
                if not para.text.strip():
                    continue
                seg = para_map.get(f"docx_p{p_idx}")
                p_idx += 1
                if not seg:
                    continue
                para.text = seg.get("translated_text", para.text)
                if include_explanations and seg.get("explanation"):
                    new_p = doc.add_paragraph()
                    run = new_p.add_run(f"Note: {seg['explanation']}")
                    run.italic = True
                    run.font.size = Pt(9)
                    run.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
                    _shade_paragraph(new_p)
                    para._p.addnext(new_p._p)

            # Update table cells in O(1) per cell
            table_map = {
                s["segment_id"]: s for s in segments if str(s.get("segment_id", "")).startswith("docx_t")
            }
            for t_idx, table in enumerate(doc.tables):
                for r_idx, row in enumerate(table.rows):
                    for c_idx, cell in enumerate(row.cells):
                        seg = table_map.get(f"docx_t{t_idx}_r{r_idx}_c{c_idx}")
                        if seg:
                            cell.text = seg.get("translated_text", cell.text)

            doc.save(str(dest_docx))
            return

        doc = Document()
        doc.add_heading(title, level=1)
        if summary:
            sum_p = doc.add_paragraph()
            r = sum_p.add_run(f"Summary: {summary}")
            r.bold = True
            _shade_paragraph(sum_p, "EEF2FF")

        for seg in segments:
            t_text = (seg.get("translated_text") or "").strip()
            if not t_text:
                continue
            if seg.get("is_heading"):
                doc.add_heading(t_text, level=2)
            else:
                doc.add_paragraph(t_text)
            if include_explanations and seg.get("explanation"):
                note_p = doc.add_paragraph()
                run = note_p.add_run(f"Context note: {seg['explanation']}")
                run.italic = True
                run.font.size = Pt(9)
                run.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
                _shade_paragraph(note_p)

        doc.save(str(dest_docx))
    except ImportError:
        _write_minimal_docx_fallback(
            dest_docx=dest_docx,
            title=title,
            segments=segments,
            summary=summary,
            include_explanations=include_explanations,
        )


def _write_minimal_docx_fallback(
    dest_docx: Path,
    title: str,
    segments: list[dict[str, Any]],
    summary: str | None,
    include_explanations: bool,
) -> None:
    """Create a valid OpenXML .docx archive when python-docx is not installed."""
    paragraphs_xml = [
        f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>{xml_escape(title)}</w:t></w:r></w:p>'
    ]
    if summary:
        paragraphs_xml.append(
            f'<w:p><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="EEF2FF"/></w:pPr>'
            f'<w:r><w:rPr><w:b/></w:rPr><w:t>{xml_escape("Summary: " + summary)}</w:t></w:r></w:p>'
        )
    for seg in segments:
        t_text = (seg.get("translated_text") or "").strip()
        if not t_text:
            continue
        if seg.get("is_heading"):
            paragraphs_xml.append(
                f'<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>{xml_escape(t_text)}</w:t></w:r></w:p>'
            )
        else:
            paragraphs_xml.append(
                f'<w:p><w:r><w:t xml:space="preserve">{xml_escape(t_text)}</w:t></w:r></w:p>'
            )
        if include_explanations and seg.get("explanation"):
            paragraphs_xml.append(
                '<w:p><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F1F5F9"/></w:pPr>'
                f'<w:r><w:rPr><w:i/><w:color w:val="475569"/></w:rPr>'
                f'<w:t xml:space="preserve">{xml_escape("Context note: " + seg["explanation"])}</w:t></w:r></w:p>'
            )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{"".join(paragraphs_xml)}<w:sectPr/></w:body></w:document>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>'
    )

    with zipfile.ZipFile(str(dest_docx), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)


def _generate_txt(
    dest_txt: Path,
    pipeline_result: dict[str, Any],
    context_profile: dict[str, Any],
    include_explanations: bool,
) -> None:
    lines: list[str] = []
    if pipeline_result.get("summary"):
        lines.append("=== SUMMARY ===")
        lines.append(pipeline_result["summary"])
        lines.append("")

    genre = context_profile.get("genre")
    if genre:
        lines.append(f"[Genre: {genre} | Tone: {context_profile.get('tone_and_style', 'natural')}]")
        lines.append("")

    for seg in pipeline_result.get("segments", []):
        t_text = (seg.get("translated_text") or "").strip()
        if not t_text:
            continue
        lines.append(t_text)
        if include_explanations and seg.get("explanation"):
            lines.append(f"  [Note: {seg['explanation']}]")
        lines.append("")

    dest_txt.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
