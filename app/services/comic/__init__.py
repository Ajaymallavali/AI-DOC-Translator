"""Modular Comic & Manga OCR, Reading-Order, Translation & Image Reconstruction Engine."""
from app.services.comic.document_classifier import classify_document
from app.services.comic.ocr_engine import ComicOCREngine, get_ocr_capabilities

__all__ = [
    "classify_document",
    "ComicOCREngine",
    "get_ocr_capabilities",
]
