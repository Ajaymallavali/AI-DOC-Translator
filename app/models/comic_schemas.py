"""Pydantic schemas for Comic/Manga detection, OCR regions, quality control, and interactive editing."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


RegionType = Literal[
    "speech_bubble",
    "dialogue_box",
    "narration_box",
    "sfx",
    "background_text",
    "caption",
    "annotation",
]
OrientationType = Literal["vertical", "horizontal", "rotated"]
DocumentCategory = Literal[
    "standard_pdf",
    "scanned_pdf",
    "comic_manga",
    "graphic_novel",
    "illustrated_book",
    "educational",
    "research_paper",
    "business",
]
DocumentMode = Literal["auto", "standard", "comic", "illustrated", "scanned"]
ReadingDirection = Literal["auto", "rtl", "ltr"]
OCRMode = Literal["auto", "high_accuracy"]
TranslationStyle = Literal["natural", "literal", "localized"]
SFXMode = Literal["replace", "preserve_annotate", "meaning_only"]
ExportVariant = Literal["reconstructed", "annotated", "transcript"]


class OCRProviderCapability(BaseModel):
    provider: str
    installed: bool
    active: bool
    supports_vertical_jpn: bool = False
    supports_polygons: bool = False
    reports_confidence: bool = False
    notes: str = ""
    languages: list[str] = Field(default_factory=list)


class ComicCapabilitiesResponse(BaseModel):
    providers: list[OCRProviderCapability]
    supported_source_languages: list[dict[str, str]]
    supported_target_languages: list[dict[str, str]]
    opencv_available: bool = False
    numpy_available: bool = True
    scipy_available: bool = True


class DocumentClassification(BaseModel):
    document_type: DocumentCategory
    mode: Literal["standard", "comic", "illustrated", "scanned"]
    is_comic: bool = False
    recommended_reading_direction: Literal["rtl", "ltr"] = "ltr"
    page_count: int = 0
    sampled_pages: int = 0
    text_pages: int = 0
    image_pages: int = 0
    total_selectable_chars: int = 0
    image_to_text_ratio: float = 0.0
    panel_density: float = 0.0
    reasons: list[str] = Field(default_factory=list)


class ComicPanel(BaseModel):
    panel_id: str
    page_number: int
    bounding_box: list[float]  # [x1, y1, x2, y2] in PDF points
    reading_order: int
    region_ids: list[str] = Field(default_factory=list)


class ComicRegion(BaseModel):
    page_number: int
    panel_id: str
    region_id: str
    region_type: RegionType = "speech_bubble"
    original_text: str = ""
    translated_text: str = ""
    detected_language: str = "Unknown"
    orientation: OrientationType = "horizontal"
    bounding_box: list[float]  # [x1, y1, x2, y2] in PDF points
    polygon: list[list[float]] = Field(default_factory=list)
    reading_order: int = 1
    confidence: Optional[float] = None  # Never fabricated; None if provider omits confidence
    ocr_provider: str = "unknown"
    translation_confidence: Optional[float] = None
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    bbox_overflow: bool = False
    mask_applied: bool = True
    fallback_mode: Optional[str] = None
    manual_override: bool = False
    sfx_category: Optional[str] = None
    style_meta: dict[str, Any] = Field(default_factory=dict)


class ComicQualityItem(BaseModel):
    page_number: int
    panel_id: str
    region_id: str
    region_type: str
    original_text: str
    translated_text: str
    confidence: Optional[float] = None
    translation_confidence: Optional[float] = None
    processing_status: str
    manual_review_required: bool
    reasons: list[str] = Field(default_factory=list)


class ComicQualityReport(BaseModel):
    job_id: str
    total_pages: int
    total_panels: int
    total_regions: int
    flagged_regions: int
    low_confidence_count: int
    overflow_count: int
    untranslated_count: int
    mask_fallback_count: int
    duplicate_count: int
    items: list[ComicQualityItem] = Field(default_factory=list)


class ComicPagePreviewResponse(BaseModel):
    job_id: str
    page_number: int
    total_pages: int
    width: float
    height: float
    reading_direction: str
    panels: list[ComicPanel] = Field(default_factory=list)
    regions: list[ComicRegion] = Field(default_factory=list)
    quality_flagged_count: int = 0


class RegionEditRequest(BaseModel):
    original_text: Optional[str] = Field(default=None, max_length=4000)
    translated_text: Optional[str] = Field(default=None, max_length=4000)
    region_type: Optional[RegionType] = None
    reading_order: Optional[int] = Field(default=None, ge=1, le=500)
    orientation: Optional[OrientationType] = None
    approve_manual: bool = False


class RegionRetryRequest(BaseModel):
    high_accuracy: bool = True
    target_lang: Optional[str] = None
    translation_style: Optional[TranslationStyle] = None
