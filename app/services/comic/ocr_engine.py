"""Modular Multilingual Comic OCR Engine with Multi-Provider Adapters."""
from __future__ import annotations

import io
import logging
import re
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from app.core.config import settings
from app.models.comic_schemas import OCRProviderCapability
from app.services.languages import get_language_catalog

logger = logging.getLogger(__name__)


def _infer_orientation(text: str, bbox: list[float], explicit: str | None = None) -> str:
    if explicit in {"vertical", "horizontal", "rotated"}:
        return explicit
    w = max(1.0, bbox[2] - bbox[0])
    h = max(1.0, bbox[3] - bbox[1])
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    avg_line_len = sum(len(ln) for ln in lines) / max(1, len(lines))
    has_cjk = any(0x3040 <= ord(c) <= 0x30FF or 0x4E00 <= ord(c) <= 0x9FFF for c in (text or ""))
    if (h / w >= 1.45 and has_cjk) or (h / w >= 1.85 and avg_line_len <= 4.0 and len(text or "") >= 3):
        return "vertical"
    return "horizontal"


def _infer_language_label(text: str, hint_code: str | None = None) -> str:
    s = (text or "").strip()
    if any(0x3040 <= ord(c) <= 0x30FF for c in s):
        return "Japanese"
    if any(0x0C00 <= ord(c) <= 0x0C7F for c in s):
        return "Telugu"
    if any(0x0900 <= ord(c) <= 0x097F for c in s):
        return "Hindi"
    if any(0x0B80 <= ord(c) <= 0x0BFF for c in s):
        return "Tamil"
    if any(0xAC00 <= ord(c) <= 0xD7AF for c in s):
        return "Korean"
    if any(0x4E00 <= ord(c) <= 0x9FFF for c in s):
        return "Chinese"
    if any(0x0600 <= ord(c) <= 0x06FF for c in s):
        return "Arabic"
    if hint_code and hint_code != "auto":
        for lang in get_language_catalog():
            if lang["code"] == hint_code:
                return lang["name"].split("(")[0].strip()
    if s and all(ord(c) < 256 for c in s):
        return "English"
    return "Unknown"


def preprocess_crop_for_ocr(img: Image.Image) -> Image.Image:
    """Enhance small/low-res bubble crops (upscale + contrast boost) without inventing text."""
    w, h = img.size
    if w < 180 or h < 180:
        scale = min(3.0, max(1.5, 220.0 / max(1, min(w, h))))
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    gray = ImageOps.grayscale(img)
    boosted = ImageEnhance.Contrast(gray).enhance(1.45)
    return boosted.convert("RGB")


def _detect_visual_text_candidate_crops(
    page_img: Image.Image,
    pdf_w: float,
    pdf_h: float,
) -> list[tuple[Image.Image, list[float]]]:
    """
    Detect bright speech-bubble / text-rich regions via SciPy morphology when pairing
    recognition-only engines like manga-ocr without an external detector.
    """
    from scipy import ndimage

    gray = np.asarray(page_img.convert("L"), dtype=np.uint8)
    ih, iw = gray.shape
    sx = pdf_w / max(1.0, float(iw))
    sy = pdf_h / max(1.0, float(ih))

    # Candidate bright interiors typical of comic speech bubbles
    bright = (gray > 235).astype(np.uint8)
    bright = ndimage.binary_opening(bright, structure=np.ones((3, 3)))
    labeled, n_comp = ndimage.label(bright)
    slices = ndimage.find_objects(labeled)

    crops: list[tuple[Image.Image, list[float]]] = []
    for idx, sl in enumerate(slices):
        if sl is None:
            continue
        ys, xs = sl
        bw = xs.stop - xs.start
        bh = ys.stop - ys.start
        if bw < max(28, int(iw * 0.03)) or bh < max(28, int(ih * 0.02)):
            continue
        if bw > iw * 0.85 and bh > ih * 0.85:
            continue
        sub = gray[ys, xs]
        dark_ratio = float((sub < 120).mean())
        if dark_ratio < 0.015 or dark_ratio > 0.45:
            continue
        crop_pil = page_img.crop((xs.start, ys.start, xs.stop, ys.stop))
        bbox_pts = [
            round(xs.start * sx, 2),
            round(ys.start * sy, 2),
            round(xs.stop * sx, 2),
            round(ys.stop * sy, 2),
        ]
        crops.append((crop_pil, bbox_pts))
        if len(crops) >= 40:
            break
    return crops


class OCRProviderAdapter(ABC):
    name: str = "base"
    supports_vertical_jpn: bool = False
    supports_polygons: bool = False
    reports_confidence: bool = False

    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def detect_and_recognize(
        self,
        image_path: str | Path,
        page_number: int,
        pdf_width: float,
        pdf_height: float,
        source_lang: str | None = None,
        crop_bbox_pts: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        ...


class PaddleOCRAdapter(OCRProviderAdapter):
    name = "paddleocr"
    supports_vertical_jpn = True
    supports_polygons = True
    reports_confidence = True
    _readers: dict[str, Any] = {}

    def is_available(self) -> bool:
        try:
            import paddleocr  # noqa: F401
            return True
        except Exception:
            return False

    def detect_and_recognize(
        self,
        image_path: str | Path,
        page_number: int,
        pdf_width: float,
        pdf_height: float,
        source_lang: str | None = None,
        crop_bbox_pts: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        from paddleocr import PaddleOCR

        prefix = (source_lang or "japan").split("_")[0].lower()
        lang_map = {"jpn": "japan", "eng": "en", "kor": "korean", "zho": "ch", "hin": "hi", "ara": "ar"}
        p_lang = lang_map.get(prefix, "en")
        if p_lang not in self._readers:
            self._readers[p_lang] = PaddleOCR(use_angle_cls=True, lang=p_lang, show_log=False)
        reader = self._readers[p_lang]

        with Image.open(image_path) as im:
            iw, ih = im.size
            work_im = im
            x_off, y_off = 0.0, 0.0
            sx = pdf_width / max(1.0, float(iw))
            sy = pdf_height / max(1.0, float(ih))
            if crop_bbox_pts:
                cx1, cy1, cx2, cy2 = [
                    max(0, int(crop_bbox_pts[0] / sx)),
                    max(0, int(crop_bbox_pts[1] / sy)),
                    min(iw, int(crop_bbox_pts[2] / sx)),
                    min(ih, int(crop_bbox_pts[3] / sy)),
                ]
                work_im = preprocess_crop_for_ocr(im.crop((cx1, cy1, cx2, cy2)))
                x_off, y_off = float(crop_bbox_pts[0]), float(crop_bbox_pts[1])
                sx = (crop_bbox_pts[2] - crop_bbox_pts[0]) / max(1.0, float(work_im.width))
                sy = (crop_bbox_pts[3] - crop_bbox_pts[1]) / max(1.0, float(work_im.height))
            arr = np.asarray(work_im.convert("RGB"))

        res = reader.ocr(arr, cls=True) or []
        out: list[dict[str, Any]] = []
        for line in (res[0] if res and isinstance(res[0], list) else res):
            if not line or len(line) < 2:
                continue
            pts, rec = line[0], line[1]
            txt = str(rec[0] or "").strip() if isinstance(rec, (list, tuple)) else ""
            conf = float(rec[1]) if isinstance(rec, (list, tuple)) and len(rec) > 1 and rec[1] is not None else None
            if not txt:
                continue
            poly = [[round(x_off + float(p[0]) * sx, 2), round(y_off + float(p[1]) * sy, 2)] for p in pts]
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
            out.append(
                {
                    "text": txt,
                    "bbox": bbox,
                    "polygon": poly,
                    "confidence": round(conf, 4) if conf is not None else None,
                    "orientation": _infer_orientation(txt, bbox),
                    "detected_language": _infer_language_label(txt, source_lang),
                    "region_type": "speech_bubble",
                    "ocr_provider": self.name,
                }
            )
        return out


class MangaOCRAdapter(OCRProviderAdapter):
    name = "manga_ocr"
    supports_vertical_jpn = True
    supports_polygons = False
    reports_confidence = False
    _instance: Any = None

    def is_available(self) -> bool:
        try:
            import manga_ocr  # noqa: F401
            return True
        except Exception:
            return False

    def detect_and_recognize(
        self,
        image_path: str | Path,
        page_number: int,
        pdf_width: float,
        pdf_height: float,
        source_lang: str | None = None,
        crop_bbox_pts: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        from manga_ocr import MangaOcr

        if self._instance is None:
            self._instance = MangaOcr()

        with Image.open(image_path) as im:
            iw, ih = im.size
            sx = pdf_width / max(1.0, float(iw))
            sy = pdf_height / max(1.0, float(ih))
            if crop_bbox_pts:
                cx1, cy1, cx2, cy2 = [
                    max(0, int(crop_bbox_pts[0] / sx)),
                    max(0, int(crop_bbox_pts[1] / sy)),
                    min(iw, int(crop_bbox_pts[2] / sx)),
                    min(ih, int(crop_bbox_pts[3] / sy)),
                ]
                crop = preprocess_crop_for_ocr(im.crop((cx1, cy1, cx2, cy2)))
                txt = (self._instance(crop) or "").strip()
                if not txt:
                    return []
                return [
                    {
                        "text": txt,
                        "bbox": crop_bbox_pts,
                        "polygon": [],
                        "confidence": None,
                        "orientation": _infer_orientation(txt, crop_bbox_pts),
                        "detected_language": _infer_language_label(txt, source_lang or "jpn_Jpan"),
                        "region_type": "speech_bubble",
                        "ocr_provider": self.name,
                    }
                ]

            crops = _detect_visual_text_candidate_crops(im, pdf_width, pdf_height)
            out: list[dict[str, Any]] = []
            for crop_im, bbox_pts in crops:
                txt = (self._instance(preprocess_crop_for_ocr(crop_im)) or "").strip()
                if not txt:
                    continue
                out.append(
                    {
                        "text": txt,
                        "bbox": bbox_pts,
                        "polygon": [],
                        "confidence": None,
                        "orientation": _infer_orientation(txt, bbox_pts),
                        "detected_language": _infer_language_label(txt, source_lang or "jpn_Jpan"),
                        "region_type": "speech_bubble",
                        "ocr_provider": self.name,
                    }
                )
            return out


class EasyOCRAdapter(OCRProviderAdapter):
    name = "easyocr"
    supports_vertical_jpn = False
    supports_polygons = True
    reports_confidence = True
    _readers: dict[str, Any] = {}

    def is_available(self) -> bool:
        try:
            import easyocr  # noqa: F401
            return True
        except Exception:
            return False

    def detect_and_recognize(
        self,
        image_path: str | Path,
        page_number: int,
        pdf_width: float,
        pdf_height: float,
        source_lang: str | None = None,
        crop_bbox_pts: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        import easyocr

        prefix = (source_lang or "ja").split("_")[0].lower()
        code_map = {"jpn": "ja", "eng": "en", "hin": "hi", "tel": "te", "tam": "ta", "kor": "ko", "zho": "ch_sim"}
        lang_key = code_map.get(prefix, "en")
        langs = ["ja", "en"] if lang_key == "ja" else ([lang_key, "en"] if lang_key != "en" else ["en"])
        cache_key = ",".join(langs)
        if cache_key not in self._readers:
            self._readers[cache_key] = easyocr.Reader(langs, gpu=False, verbose=False)

        with Image.open(image_path) as im:
            iw, ih = im.size
            sx = pdf_width / max(1.0, float(iw))
            sy = pdf_height / max(1.0, float(ih))
            work_im = im
            x_off, y_off = 0.0, 0.0
            if crop_bbox_pts:
                cx1, cy1, cx2, cy2 = [
                    max(0, int(crop_bbox_pts[0] / sx)),
                    max(0, int(crop_bbox_pts[1] / sy)),
                    min(iw, int(crop_bbox_pts[2] / sx)),
                    min(ih, int(crop_bbox_pts[3] / sy)),
                ]
                work_im = preprocess_crop_for_ocr(im.crop((cx1, cy1, cx2, cy2)))
                x_off, y_off = float(crop_bbox_pts[0]), float(crop_bbox_pts[1])
                sx = (crop_bbox_pts[2] - crop_bbox_pts[0]) / max(1.0, float(work_im.width))
                sy = (crop_bbox_pts[3] - crop_bbox_pts[1]) / max(1.0, float(work_im.height))
            arr = np.asarray(work_im.convert("RGB"))

        results = self._readers[cache_key].readtext(arr)
        out: list[dict[str, Any]] = []
        for pts, txt, conf in results:
            t_clean = str(txt or "").strip()
            if not t_clean:
                continue
            poly = [[round(x_off + float(p[0]) * sx, 2), round(y_off + float(p[1]) * sy, 2)] for p in pts]
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
            out.append(
                {
                    "text": t_clean,
                    "bbox": bbox,
                    "polygon": poly,
                    "confidence": round(float(conf), 4) if conf is not None else None,
                    "orientation": _infer_orientation(t_clean, bbox),
                    "detected_language": _infer_language_label(t_clean, source_lang),
                    "region_type": "speech_bubble",
                    "ocr_provider": self.name,
                }
            )
        return out


class RapidOCRAdapter(OCRProviderAdapter):
    name = "rapidocr"
    supports_vertical_jpn = False
    supports_polygons = True
    reports_confidence = True
    _reader: Any = None

    def is_available(self) -> bool:
        try:
            import rapidocr_onnxruntime  # noqa: F401
            return True
        except Exception:
            return False

    def detect_and_recognize(
        self,
        image_path: str | Path,
        page_number: int,
        pdf_width: float,
        pdf_height: float,
        source_lang: str | None = None,
        crop_bbox_pts: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        from rapidocr_onnxruntime import RapidOCR

        if self._reader is None:
            self._reader = RapidOCR()

        with Image.open(image_path) as im:
            iw, ih = im.size
            sx = pdf_width / max(1.0, float(iw))
            sy = pdf_height / max(1.0, float(ih))
            work_im = im
            x_off, y_off = 0.0, 0.0
            if crop_bbox_pts:
                cx1, cy1, cx2, cy2 = [
                    max(0, int(crop_bbox_pts[0] / sx)),
                    max(0, int(crop_bbox_pts[1] / sy)),
                    min(iw, int(crop_bbox_pts[2] / sx)),
                    min(ih, int(crop_bbox_pts[3] / sy)),
                ]
                work_im = preprocess_crop_for_ocr(im.crop((cx1, cy1, cx2, cy2)))
                x_off, y_off = float(crop_bbox_pts[0]), float(crop_bbox_pts[1])
                sx = (crop_bbox_pts[2] - crop_bbox_pts[0]) / max(1.0, float(work_im.width))
                sy = (crop_bbox_pts[3] - crop_bbox_pts[1]) / max(1.0, float(work_im.height))
            buf = io.BytesIO()
            work_im.save(buf, format="PNG")
            png_bytes = buf.getvalue()

        result, _ = self._reader(png_bytes)
        out: list[dict[str, Any]] = []
        for item in result or []:
            if len(item) < 2:
                continue
            pts, txt = item[0], str(item[1] or "").strip()
            conf = float(item[2]) if len(item) > 2 and item[2] is not None else None
            if not txt or not pts:
                continue
            poly = [[round(x_off + float(p[0]) * sx, 2), round(y_off + float(p[1]) * sy, 2)] for p in pts]
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
            out.append(
                {
                    "text": txt,
                    "bbox": bbox,
                    "polygon": poly,
                    "confidence": round(conf, 4) if conf is not None else None,
                    "orientation": _infer_orientation(txt, bbox),
                    "detected_language": _infer_language_label(txt, source_lang),
                    "region_type": "speech_bubble",
                    "ocr_provider": self.name,
                }
            )
        return out


class TesseractAdapter(OCRProviderAdapter):
    name = "tesseract"
    supports_vertical_jpn = True
    supports_polygons = False
    reports_confidence = True

    def is_available(self) -> bool:
        try:
            import pytesseract

            if settings.TESSERACT_CMD:
                pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def detect_and_recognize(
        self,
        image_path: str | Path,
        page_number: int,
        pdf_width: float,
        pdf_height: float,
        source_lang: str | None = None,
        crop_bbox_pts: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        import pytesseract
        from app.services.extractor import _resolve_tesseract_lang

        if settings.TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

        with Image.open(image_path) as im:
            iw, ih = im.size
            sx = pdf_width / max(1.0, float(iw))
            sy = pdf_height / max(1.0, float(ih))
            work_im = im
            x_off, y_off = 0.0, 0.0
            if crop_bbox_pts:
                cx1, cy1, cx2, cy2 = [
                    max(0, int(crop_bbox_pts[0] / sx)),
                    max(0, int(crop_bbox_pts[1] / sy)),
                    min(iw, int(crop_bbox_pts[2] / sx)),
                    min(ih, int(crop_bbox_pts[3] / sy)),
                ]
                work_im = preprocess_crop_for_ocr(im.crop((cx1, cy1, cx2, cy2)))
                x_off, y_off = float(crop_bbox_pts[0]), float(crop_bbox_pts[1])
                sx = (crop_bbox_pts[2] - crop_bbox_pts[0]) / max(1.0, float(work_im.width))
                sy = (crop_bbox_pts[3] - crop_bbox_pts[1]) / max(1.0, float(work_im.height))

            tess_lang = _resolve_tesseract_lang(source_lang)
            data = pytesseract.image_to_data(work_im, lang=tess_lang, output_type=pytesseract.Output.DICT)

        grouped: dict[tuple[int, int], dict[str, Any]] = {}
        for i, raw_w in enumerate(data.get("text", [])):
            word = (raw_w or "").strip()
            if not word:
                continue
            conf_val = float(data["conf"][i]) if str(data["conf"][i]) != "-1" else None
            if conf_val is not None and conf_val < 15.0:
                continue
            key = (int(data["block_num"][i]), int(data["par_num"][i]))
            x = x_off + float(data["left"][i]) * sx
            y = y_off + float(data["top"][i]) * sy
            w = float(data["width"][i]) * sx
            h = float(data["height"][i]) * sy
            entry = grouped.setdefault(key, {"words": [], "x0": x, "y0": y, "x1": x + w, "y1": y + h, "confs": []})
            entry["words"].append(word)
            entry["x0"] = min(entry["x0"], x)
            entry["y0"] = min(entry["y0"], y)
            entry["x1"] = max(entry["x1"], x + w)
            entry["y1"] = max(entry["y1"], y + h)
            if conf_val is not None:
                entry["confs"].append(conf_val / 100.0)

        joiner = "" if str(source_lang or "").startswith("jpn") else " "
        out: list[dict[str, Any]] = []
        for g in grouped.values():
            txt = joiner.join(g["words"]).strip()
            if not txt:
                continue
            bbox = [round(g["x0"], 2), round(g["y0"], 2), round(g["x1"], 2), round(g["y1"], 2)]
            avg_conf = round(sum(g["confs"]) / len(g["confs"]), 4) if g["confs"] else None
            out.append(
                {
                    "text": txt,
                    "bbox": bbox,
                    "polygon": [],
                    "confidence": avg_conf,
                    "orientation": _infer_orientation(txt, bbox),
                    "detected_language": _infer_language_label(txt, source_lang),
                    "region_type": "speech_bubble",
                    "ocr_provider": self.name,
                }
            )
        return out


class VisionLLMOCRAdapter(OCRProviderAdapter):
    name = "vision_llm"
    supports_vertical_jpn = True
    supports_polygons = True
    reports_confidence = False

    def __init__(self, llm_client: Any | None = None) -> None:
        from app.services.llm_client import LLMClient

        self.client = llm_client or LLMClient()

    def is_available(self) -> bool:
        return bool(getattr(self.client, "supports_vision", False))

    def detect_and_recognize(
        self,
        image_path: str | Path,
        page_number: int,
        pdf_width: float,
        pdf_height: float,
        source_lang: str | None = None,
        crop_bbox_pts: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.is_available():
            return []

        with Image.open(image_path) as im:
            iw, ih = im.size
            work_im = im
            x_off, y_off = 0.0, 0.0
            box_w, box_h = pdf_width, pdf_height
            if crop_bbox_pts:
                sx_px = iw / max(1.0, pdf_width)
                sy_px = ih / max(1.0, pdf_height)
                cx1, cy1, cx2, cy2 = [
                    max(0, int(crop_bbox_pts[0] * sx_px)),
                    max(0, int(crop_bbox_pts[1] * sy_px)),
                    min(iw, int(crop_bbox_pts[2] * sx_px)),
                    min(ih, int(crop_bbox_pts[3] * sy_px)),
                ]
                work_im = preprocess_crop_for_ocr(im.crop((cx1, cy1, cx2, cy2)))
                x_off, y_off = float(crop_bbox_pts[0]), float(crop_bbox_pts[1])
                box_w = max(1.0, crop_bbox_pts[2] - crop_bbox_pts[0])
                box_h = max(1.0, crop_bbox_pts[3] - crop_bbox_pts[1])
            buf = io.BytesIO()
            work_im.convert("RGB").save(buf, format="JPEG", quality=90, optimize=True)
            img_bytes = buf.getvalue()

        lang_hint = f" (expected source language: {source_lang})" if source_lang and source_lang != "auto" else ""
        sys_prompt = (
            "You are a precision Comic & Manga Vision OCR specialist. "
            "Extract ALL readable text regions on the page: speech bubbles, dialogue boxes, narration boxes, "
            "artistic sound effects (SFX), captions, and background signs. Handle BOTH vertical (top-to-bottom, "
            "right-to-left column order for Japanese manga) AND horizontal text faithfully, including small bubbles. "
            "EVERY detected block MUST include its exact non-empty transcribed \"text\" string—never emit bounding-box-only entries. "
            "Return normalized [ymin, xmin, ymax, xmax] coordinates (0..1000) in strictly valid JSON."
        )
        if crop_bbox_pts:
            user_prompt = (
                f"Transcribe ALL readable text in this cropped comic bubble{lang_hint}.\n"
                'Return ONLY JSON: {"blocks": [{"text": "EXACT_TRANSCRIPTION", "box_2d": [0, 0, 1000, 1000], "kind": "dialogue", "orientation": "vertical"}]}'
            )
        else:
            user_prompt = (
                f"Extract every speech bubble, caption, sign, and comic sound effect on page {page_number}{lang_hint}.\n"
                "CRITICAL: Always include exact non-empty transcribed `text` for every block.\n"
                'Return ONLY JSON: {"blocks": [{"text": "EXACT_TRANSCRIPTION", "box_2d": [ymin, xmin, ymax, xmax], '
                '"kind": "dialogue|sfx|narration|caption|background", "orientation": "vertical|horizontal"}]}'
            )

        items: list[Any] = []
        for attempt in range(2):
            try:
                prompt_text = user_prompt if attempt == 0 else (
                    user_prompt + '\nIMPORTANT: Every object inside "blocks" MUST include non-empty "text" and 4-element "box_2d".'
                )
                parsed = self.client.complete_json_with_image(
                    system_prompt=sys_prompt,
                    user_prompt=prompt_text,
                    image_bytes=img_bytes,
                    mime_type="image/jpeg",
                    max_tokens=4096,
                    temperature=0.05 if attempt == 0 else 0.1,
                )
                cand = parsed.get("blocks") or parsed.get("regions") or parsed.get("data") or []
                if isinstance(cand, list) and cand:
                    items = cand
                    break
            except Exception as exc:
                if attempt == 1:
                    raise
                logger.info("VisionLLMOCRAdapter retry on page %s (%s)", page_number, exc)

        _non_text_labels = {
            "speech_bubble", "dialogue_box", "narration_box", "sfx", "background_text",
            "background", "caption", "annotation", "dialogue", "heading", "paragraph", "narration",
        }
        out: list[dict[str, Any]] = []
        missing_text_boxes: list[tuple[list[float], str]] = []
        for row in items:
            if not isinstance(row, dict):
                continue
            raw_txt = str(row.get("text") or row.get("transcription") or "").strip()
            lbl = str(row.get("label") or "").strip()
            if not raw_txt and lbl and lbl.lower() not in _non_text_labels:
                raw_txt = lbl
            box = row.get("box_2d") or row.get("bbox")
            while isinstance(box, list) and len(box) == 1 and isinstance(box[0], list):
                box = box[0]
            if not isinstance(box, list) or len(box) != 4:
                continue
            try:
                ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) for v in box]
            except (TypeError, ValueError):
                continue
            if xmax <= xmin or ymax <= ymin:
                continue
            bbox = [
                round(x_off + (xmin / 1000.0) * box_w, 2),
                round(y_off + (ymin / 1000.0) * box_h, 2),
                round(x_off + (xmax / 1000.0) * box_w, 2),
                round(y_off + (ymax / 1000.0) * box_h, 2),
            ]
            rtype = str(row.get("region_type") or row.get("kind") or (lbl if lbl.lower() in _non_text_labels else "speech_bubble")).strip().lower()
            if rtype == "dialogue":
                rtype = "speech_bubble"
            elif rtype == "narration":
                rtype = "narration_box"
            elif rtype == "background":
                rtype = "background_text"
            elif rtype == "heading":
                rtype = "caption"
            elif rtype == "paragraph":
                rtype = "narration_box"
            if rtype not in {"speech_bubble", "dialogue_box", "narration_box", "sfx", "background_text", "caption", "annotation"}:
                rtype = "speech_bubble"

            if not raw_txt:
                if not crop_bbox_pts and len(missing_text_boxes) < 6:
                    missing_text_boxes.append((bbox, rtype))
                continue

            txt = raw_txt
            poly = row.get("polygon") if isinstance(row.get("polygon"), list) else [
                [bbox[0], bbox[1]],
                [bbox[2], bbox[1]],
                [bbox[2], bbox[3]],
                [bbox[0], bbox[3]],
            ]
            orient = _infer_orientation(txt, bbox, explicit=str(row.get("orientation") or ""))
            out.append(
                {
                    "text": txt,
                    "bbox": bbox,
                    "polygon": poly,
                    "confidence": None,  # Vision LLMs do not expose calibrated token confidence
                    "orientation": orient,
                    "detected_language": _infer_language_label(txt, source_lang),
                    "region_type": rtype,
                    "ocr_provider": f"{self.name}:{getattr(self.client, 'provider', 'llm')}",
                }
            )

        # Recover transcriptions cleanly via tight crop OCR for any box returned without text
        for miss_box, miss_rtype in missing_text_boxes:
            try:
                sub_hits = self.detect_and_recognize(
                    image_path=image_path,
                    page_number=page_number,
                    pdf_width=pdf_width,
                    pdf_height=pdf_height,
                    source_lang=source_lang,
                    crop_bbox_pts=miss_box,
                )
                for sh in sub_hits:
                    sh["region_type"] = miss_rtype
                    sh["bbox"] = miss_box
                    sh["polygon"] = [
                        [miss_box[0], miss_box[1]],
                        [miss_box[2], miss_box[1]],
                        [miss_box[2], miss_box[3]],
                        [miss_box[0], miss_box[3]],
                    ]
                    out.append(sh)
            except Exception:
                continue
        return out


class WinOCRAdapter(OCRProviderAdapter):
    name = "winocr"
    supports_vertical_jpn = False
    supports_polygons = False
    reports_confidence = False

    def is_available(self) -> bool:
        return sys.platform == "win32"

    def detect_and_recognize(
        self,
        image_path: str | Path,
        page_number: int,
        pdf_width: float,
        pdf_height: float,
        source_lang: str | None = None,
        crop_bbox_pts: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        from app.services.extractor import _ocr_page_winocr

        if sys.platform != "win32":
            return []
        with Image.open(image_path) as im:
            scale = pdf_width / max(1.0, float(im.width))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        segs, _, _ = _ocr_page_winocr(png_bytes, page_number, scale, source_lang, {})
        return [
            {
                "text": s["text"],
                "bbox": s["bbox"],
                "polygon": [],
                "confidence": None,
                "orientation": _infer_orientation(s["text"], s["bbox"]),
                "detected_language": _infer_language_label(s["text"], source_lang),
                "region_type": "speech_bubble",
                "ocr_provider": self.name,
            }
            for s in segs
        ]


def get_ocr_capabilities(llm_client: Any | None = None) -> list[OCRProviderCapability]:
    """Inspect all OCR providers dynamically without fabricating availability."""
    vision = VisionLLMOCRAdapter(llm_client=llm_client)
    adapters: list[tuple[OCRProviderAdapter, str, list[str]]] = [
        (PaddleOCRAdapter(), "PP-OCR detection/recognition (polygons + confidence)", ["Japanese", "English", "Chinese", "Korean", "Hindi", "Arabic"]),
        (MangaOCRAdapter(), "Specialized vertical/horizontal Japanese manga bubble OCR", ["Japanese"]),
        (EasyOCRAdapter(), "Multilingual CRAFT + CRNN OCR (polygons + confidence)", ["Japanese", "English", "Hindi", "Telugu", "Tamil", "Korean", "Chinese"]),
        (RapidOCRAdapter(), "Lightweight ONNX PaddleOCR runtime", ["English", "Chinese", "Japanese"]),
        (TesseractAdapter(), "Classic local OCR (vertical jpn_vert + confidence scores)", ["English", "Japanese", "Hindi", "Telugu", "Tamil", "Korean"]),
        (vision, f"Multimodal Vision LLM ({getattr(vision.client, 'provider', 'none') or 'unconfigured'})", ["Japanese", "English", "Hindi", "Telugu", "Tamil", "Korean", "Chinese", "Spanish", "French"]),
        (WinOCRAdapter(), "Built-in Windows 10/11 OS OCR language packs", ["OS-Installed Packs"]),
    ]
    caps: list[OCRProviderCapability] = []
    for adp, notes, langs in adapters:
        avail = adp.is_available()
        caps.append(
            OCRProviderCapability(
                provider=adp.name,
                installed=avail,
                active=avail,
                supports_vertical_jpn=adp.supports_vertical_jpn,
                supports_polygons=adp.supports_polygons,
                reports_confidence=adp.reports_confidence,
                notes=notes,
                languages=langs,
            )
        )
    return caps


class ComicOCREngine:
    """Orchestrates modular OCR adapters with fallback & single-region crop retry."""

    def __init__(self, llm_client: Any | None = None) -> None:
        self.vision = VisionLLMOCRAdapter(llm_client=llm_client)
        self.adapters: list[OCRProviderAdapter] = [
            PaddleOCRAdapter(),
            MangaOCRAdapter(),
            self.vision,
            RapidOCRAdapter(),
            EasyOCRAdapter(),
            TesseractAdapter(),
            WinOCRAdapter(),
        ]

    def _ordered_adapters(self, source_lang: str | None, high_accuracy: bool) -> list[OCRProviderAdapter]:
        is_jpn = bool(source_lang and any(k in str(source_lang).lower() for k in ("jpn", "ja")))
        # Prioritize adapters capable of vertical Japanese & comic balloons cleanly
        preferred_names = (
            ["vision_llm", "manga_ocr", "paddleocr", "easyocr", "rapidocr", "tesseract", "winocr"]
            if (is_jpn or high_accuracy)
            else ["paddleocr", "rapidocr", "vision_llm", "easyocr", "tesseract", "manga_ocr", "winocr"]
        )
        by_name = {a.name: a for a in self.adapters}
        ordered = [by_name[n] for n in preferred_names if n in by_name and by_name[n].is_available()]
        return ordered

    def extract_page_regions(
        self,
        image_path: str | Path,
        page_number: int,
        pdf_width: float,
        pdf_height: float,
        source_lang: str | None = None,
        high_accuracy: bool = False,
    ) -> list[dict[str, Any]]:
        adapters = self._ordered_adapters(source_lang, high_accuracy)
        for adp in adapters:
            try:
                regions = adp.detect_and_recognize(
                    image_path=image_path,
                    page_number=page_number,
                    pdf_width=pdf_width,
                    pdf_height=pdf_height,
                    source_lang=source_lang,
                )
                if regions:
                    return regions
            except Exception as exc:
                logger.warning("Comic OCR adapter '%s' failed on page %s: %s", adp.name, page_number, exc)
        return []

    def recognize_region_crop(
        self,
        image_path: str | Path,
        page_number: int,
        pdf_width: float,
        pdf_height: float,
        crop_bbox_pts: list[float],
        source_lang: str | None = None,
        high_accuracy: bool = True,
    ) -> dict[str, Any] | None:
        adapters = self._ordered_adapters(source_lang, high_accuracy)
        for adp in adapters:
            try:
                regions = adp.detect_and_recognize(
                    image_path=image_path,
                    page_number=page_number,
                    pdf_width=pdf_width,
                    pdf_height=pdf_height,
                    source_lang=source_lang,
                    crop_bbox_pts=crop_bbox_pts,
                )
                if regions:
                    return regions[0]
            except Exception as exc:
                logger.warning("Comic OCR crop retry failed via '%s': %s", adp.name, exc)
        return None
