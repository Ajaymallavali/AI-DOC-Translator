"""Local NLLB-200, BART, and zero-key multilingual fallback translation service."""
from __future__ import annotations

import logging
import re
import time
from typing import List

from app.core.config import settings
from app.services.languages import detect_language as script_detect_language
from app.services.languages import nllb_to_iso, resolve_language_code

logger = logging.getLogger(__name__)

_NLLB_TO_MYMEMORY = {
    "eng_Latn": "en-GB",
    "hin_Deva": "hi-IN",
    "tel_Telu": "te-IN",
    "tam_Taml": "ta-IN",
    "kan_Knda": "kn-IN",
    "mal_Mlym": "ml-IN",
    "ben_Beng": "bn-IN",
    "mar_Deva": "mr-IN",
    "guj_Gujr": "gu-IN",
    "pan_Guru": "pa-IN",
    "ori_Orya": "or-IN",
    "asm_Beng": "as-IN",
    "urd_Arab": "ur-PK",
    "nep_Deva": "ne-NP",
    "sin_Sinh": "si-LK",
    "san_Deva": "sa-IN",
    "spa_Latn": "es-ES",
    "fra_Latn": "fr-FR",
    "deu_Latn": "de-DE",
    "ita_Latn": "it-IT",
    "por_Latn": "pt-PT",
    "nld_Latn": "nl-NL",
    "pol_Latn": "pl-PL",
    "ron_Latn": "ro-RO",
    "ces_Latn": "cs-CZ",
    "swe_Latn": "sv-SE",
    "dan_Latn": "da-DK",
    "fin_Latn": "fi-FI",
    "nor_Latn": "nb-NO",
    "hun_Latn": "hu-HU",
    "ell_Grek": "el-GR",
    "tur_Latn": "tr-TR",
    "rus_Cyrl": "ru-RU",
    "ukr_Cyrl": "uk-UA",
    "ara_Arab": "ar-SA",
    "pes_Arab": "fa-IR",
    "heb_Hebr": "he-IL",
    "zho_Hans": "zh-CN",
    "zho_Hant": "zh-TW",
    "jpn_Jpan": "ja-JP",
    "kor_Hang": "ko-KR",
    "vie_Latn": "vi-VN",
    "tha_Thai": "th-TH",
    "ind_Latn": "id-ID",
    "zsm_Latn": "ms-MY",
    "tgl_Latn": "tl-PH",
    "mya_Mymr": "my-MM",
    "khm_Khmr": "km-KH",
    "swh_Latn": "sw-KE",
    "amh_Ethi": "am-ET",
    "yor_Latn": "yo-NG",
    "hau_Latn": "ha-NE",
    "zul_Latn": "zu-ZA",
    "afr_Latn": "af-ZA",
    "kat_Geor": "ka-GE",
    "hye_Armn": "hy-AM",
    "kaz_Cyrl": "kk-KZ",
    "uzn_Latn": "uz-UZ",
    "mon_Cyrl": "mn-MN",
}


class FreeTranslatorFallback:
    """Lightweight zero-key multilingual translator (GoogleTranslator + MyMemory fallback)."""

    @property
    def is_available(self) -> bool:
        if not settings.ENABLE_FREE_TRANSLATOR:
            return False
        try:
            from deep_translator import GoogleTranslator, MyMemoryTranslator  # noqa: F401
            return True
        except ImportError:
            return False

    def translate_batch(
        self, texts: list[str], source_lang: str, target_lang: str
    ) -> list[str]:
        from deep_translator import GoogleTranslator, MyMemoryTranslator

        resolved_src = resolve_language_code(source_lang)
        resolved_tgt = resolve_language_code(target_lang)
        src_iso = nllb_to_iso(resolved_src)
        tgt_iso = nllb_to_iso(resolved_tgt)
        if src_iso == tgt_iso:
            return texts

        # 1. Try single-request delimited batch via GoogleTranslator (minimizes HTTP calls)
        delim = "\n[[[AIDOC_SEG]]]\n"
        non_empty_indices = [i for i, t in enumerate(texts) if (t or "").strip()]
        if non_empty_indices:
            joined = delim.join(texts[i].strip() for i in non_empty_indices)
            if len(joined) <= 3500:
                try:
                    translator = GoogleTranslator(source=src_iso, target=tgt_iso)
                    translated_joined = translator.translate(joined) or ""
                    parts = re.split(r"\s*\[\[\[\s*AIDOC_SEG\s*\]\]\]\s*", translated_joined)
                    if len(parts) == len(non_empty_indices):
                        out = list(texts)
                        for idx, part in zip(non_empty_indices, parts):
                            out[idx] = part.strip() or texts[idx]
                        return out
                except Exception as exc:
                    logger.info("GoogleTranslator batch unavailable (%s); falling back to MyMemory.", exc)

        # 2. Fallback to MyMemoryTranslator per segment (reliable, zero-key)
        src_mm = _NLLB_TO_MYMEMORY.get(resolved_src, src_iso)
        tgt_mm = _NLLB_TO_MYMEMORY.get(resolved_tgt, tgt_iso)
        try:
            mm = MyMemoryTranslator(source=src_mm, target=tgt_mm)
        except Exception as exc:
            logger.warning("MyMemoryTranslator unsupported for %s -> %s (%s); trying per-segment GoogleTranslator.", src_mm, tgt_mm, exc)
            try:
                gt = GoogleTranslator(source=src_iso, target=tgt_iso)
                return [
                    self._translate_chunk_with_retry(gt, (t or "").strip()) if (t or "").strip() else ""
                    for t in texts
                ]
            except Exception as gt_exc:
                logger.warning("Per-segment GoogleTranslator unavailable (%s).", gt_exc)
                return texts

        results: list[str] = []
        for text in texts:
            cleaned = (text or "").strip()
            if not cleaned:
                results.append("")
                continue
            chunks = self._split_for_mymemory(cleaned, max_chars=450)
            translated_chunks: list[str] = []
            for chunk in chunks:
                translated_chunks.append(self._translate_chunk_with_retry(mm, chunk))
                time.sleep(0.1)
            results.append(" ".join(translated_chunks))
        return results

    @staticmethod
    def _split_for_mymemory(text: str, max_chars: int = 450) -> list[str]:
        if len(text) <= max_chars:
            return [text]
        words = text.split()
        chunks: list[str] = []
        cur = ""
        for w in words:
            if len(cur) + len(w) + 1 <= max_chars:
                cur = f"{cur} {w}".strip()
            else:
                if cur:
                    chunks.append(cur)
                cur = w
        if cur:
            chunks.append(cur)
        return chunks

    @staticmethod
    def _translate_chunk_with_retry(translator, chunk: str) -> str:
        for attempt in range(3):
            try:
                res = translator.translate(chunk)
                if res:
                    return res
            except Exception as exc:
                logger.warning("MyMemory translation attempt %s failed: %s", attempt + 1, exc)
                time.sleep(0.6 * (attempt + 1))
        return chunk


class TranslationService:
    """Lazy-loaded local HuggingFace NLLB-200 and BART service."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name or settings.TRANSLATION_MODEL
        self.device = device or settings.DEVICE
        self._model = None
        self._tokenizer = None
        self._summarizer = None
        self._unavailable_reason: str | None = None

    @property
    def is_available(self) -> bool:
        if not settings.ENABLE_LOCAL_NLLB:
            return False
        try:
            import transformers  # noqa: F401
            import torch  # noqa: F401
            return True
        except ImportError:
            return False

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        if self._unavailable_reason:
            raise RuntimeError(self._unavailable_reason)
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            if self.device == "cuda" and torch.cuda.is_available():
                self._model = self._model.to("cuda")
        except Exception as exc:
            self._unavailable_reason = f"Local NLLB model unavailable: {exc}"
            raise RuntimeError(self._unavailable_reason) from exc

    @property
    def model(self):
        self._ensure_loaded()
        return self._model

    @property
    def tokenizer(self):
        self._ensure_loaded()
        return self._tokenizer

    def get_supported_model_codes(self) -> list[str]:
        if self._tokenizer is None:
            return []
        lang_map = getattr(self._tokenizer, "lang_code_to_id", None)
        if isinstance(lang_map, dict):
            return list(lang_map.keys())
        return []

    @property
    def summarizer(self):
        if self._summarizer is None:
            import torch
            from transformers import pipeline

            self._summarizer = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                device=0 if (self.device == "cuda" and torch.cuda.is_available()) else -1,
            )
        return self._summarizer

    def detect_language(self, text: str) -> str:
        return script_detect_language(text)

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return ""

        src = resolve_language_code(source_lang)
        tgt = resolve_language_code(target_lang)
        if src == "auto":
            src = self.detect_language(text)
        if src == tgt:
            return text

        chunks = self._chunk_text(text, max_chars=900)
        return "\n".join(self._translate_chunk(chunk, src, tgt) for chunk in chunks)

    def _translate_chunk(self, text: str, source_lang: str, target_lang: str) -> str:
        import torch

        self._ensure_loaded()
        self._tokenizer.src_lang = source_lang
        encoded = self._tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        )
        if self.device == "cuda" and torch.cuda.is_available():
            encoded = {k: v.to("cuda") for k, v in encoded.items()}

        lang_map = getattr(self._tokenizer, "lang_code_to_id", {})
        if target_lang not in lang_map:
            raise ValueError(f"Target language '{target_lang}' not supported by {self.model_name}")

        generated_tokens = self._model.generate(
            **encoded,
            forced_bos_token_id=lang_map[target_lang],
            max_length=512,
            num_beams=4,
            early_stopping=True,
        )
        return self._tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]

    def summarize(self, text: str, max_length: int = 300, min_length: int = 80) -> str:
        if not text or not text.strip():
            return ""
        chunks = self._chunk_text(text, max_chars=2000)
        summaries = []
        for chunk in chunks[:6]:
            try:
                result = self.summarizer(
                    chunk,
                    max_length=max_length,
                    min_length=min(min_length, max(20, len(chunk.split()) // 2)),
                    do_sample=False,
                )
                summaries.append(result[0]["summary_text"])
            except Exception:
                summaries.append(chunk[:max_length])
        return " ".join(summaries)

    def _chunk_text(self, text: str, max_chars: int = 900) -> List[str]:
        if len(text) <= max_chars:
            return [text]
        chunks: list[str] = []
        current = ""
        for paragraph in text.split("\n"):
            if len(current) + len(paragraph) + 1 <= max_chars:
                current += paragraph + "\n"
            else:
                if current.strip():
                    chunks.append(current.strip())
                current = paragraph + "\n"
        if current.strip():
            chunks.append(current.strip())
        return chunks
