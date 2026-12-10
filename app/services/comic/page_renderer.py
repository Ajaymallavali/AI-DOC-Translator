"""Memory-bounded PDF page renderer with per-page disk cache for Comic/Manga pipelines."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image

from app.core.config import settings


def get_doc_cache_dir(file_path: str | Path, job_id: str | None = None) -> Path:
    base = Path(settings.COMIC_CACHE_DIR)
    key = job_id or hashlib.sha1(str(Path(file_path).resolve()).encode("utf-8", errors="ignore")).hexdigest()[:16]
    cache_dir = base / key
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def render_pdf_page_image(
    file_path: str | Path,
    page_number: int,
    dpi: int = 180,
    cache_dir: Path | None = None,
    pdf_doc: Any | None = None,
) -> tuple[Path, int, int, float, float]:
    """
    Render a single 1-indexed PDF page to cached PNG without loading the whole PDF into memory.
    Returns (image_path, px_width, px_height, pdf_width_pts, pdf_height_pts).
    """
    import pymupdf as fitz

    target_dir = cache_dir or get_doc_cache_dir(file_path)
    out_path = target_dir / f"orig_p{page_number}_dpi{dpi}.png"

    opened_here = pdf_doc is None
    doc = pdf_doc or fitz.open(str(file_path))
    try:
        idx = max(0, min(len(doc) - 1, page_number - 1))
        page = doc[idx]
        pdf_w = float(page.rect.width)
        pdf_h = float(page.rect.height)

        if out_path.exists() and out_path.stat().st_size > 100:
            with Image.open(out_path) as im:
                px_w, px_h = im.size
            return out_path, px_w, px_h, pdf_w, pdf_h

        pix = page.get_pixmap(dpi=dpi, alpha=False)
        pix.save(str(out_path))
        px_w, px_h = int(pix.width), int(pix.height)
        pix = None
        return out_path, px_w, px_h, pdf_w, pdf_h
    finally:
        if opened_here:
            doc.close()


def crop_pdf_region_image(
    file_path: str | Path,
    page_number: int,
    bounding_box_pts: list[float],
    dpi: int = 280,
    padding_pts: float = 6.0,
    pdf_doc: Any | None = None,
) -> Image.Image:
    """
    Render a tight high-DPI crop of a selected bounding box [x1, y1, x2, y2] (PDF pts)
    for accurate OCR retry or small speech-bubble recognition.
    """
    import pymupdf as fitz

    opened_here = pdf_doc is None
    doc = pdf_doc or fitz.open(str(file_path))
    try:
        idx = max(0, min(len(doc) - 1, page_number - 1))
        page = doc[idx]
        x1, y1, x2, y2 = bounding_box_pts
        clip = fitz.Rect(
            max(0.0, x1 - padding_pts),
            max(0.0, y1 - padding_pts),
            min(float(page.rect.width), x2 + padding_pts),
            min(float(page.rect.height), y2 + padding_pts),
        )
        pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
        return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    finally:
        if opened_here:
            doc.close()
