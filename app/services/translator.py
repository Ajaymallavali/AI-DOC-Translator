"""Local NLLB-200, BART, and zero-key multilingual fallback translation service."""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import List

from app.core.config import settings
from app.services.languages import detect_language as script_detect_language
from app.services.languages import nllb_to_iso, resolve_language_code

logger = logging.getLogger(__name__)

_FREE_RATE_LOCK = threading.Lock()
_GOOGLE_LAST_CALL_TS = 0.0
_GOOGLE_COOLDOWN_UNTIL = 0.0
_MYMEMORY_COOLDOWN_UNTIL = 0.0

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
        global _GOOGLE_LAST_CALL_TS, _GOOGLE_COOLDOWN_UNTIL, _MYMEMORY_COOLDOWN_UNTIL
        from deep_translator import GoogleTranslator, MyMemoryTranslator

        resolved_src = resolve_language_code(source_lang)
        resolved_tgt = resolve_language_code(target_lang)
        src_iso = nllb_to_iso(resolved_src)
        tgt_iso = nllb_to_iso(resolved_tgt)
        if src_iso == tgt_iso:
            return texts

        # 1. Sub-batch through GoogleTranslator (handles batches > 3500 chars via <= 3600-char slices + polite pacing)
        out = list(texts)
        non_empty_indices = [i for i, t in enumerate(texts) if (t or "").strip()]
        if not non_empty_indices:
            return out

        delim = "\n§§§\n"
        now = time.monotonic()
        if now >= _GOOGLE_COOLDOWN_UNTIL:
            sub_groups: list[list[int]] = []
            cur_group: list[int] = []
            cur_chars = 0
            for idx in non_empty_indices:
                seg_len = len(texts[idx].strip())
                if cur_group and (cur_chars + seg_len + len(delim) > 3600 or len(cur_group) >= 25):
                    sub_groups.append(cur_group)
                    cur_group = [idx]
                    cur_chars = seg_len
                else:
                    cur_group.append(idx)
                    cur_chars += seg_len + (len(delim) if len(cur_group) > 1 else 0)
            if cur_group:
                sub_groups.append(cur_group)

            all_google_ok = True

            def _translate_google_group(group_indices: list[int], depth: int = 0) -> bool:
                global _GOOGLE_LAST_CALL_TS, _GOOGLE_COOLDOWN_UNTIL
                if not group_indices:
                    return True
                with _FREE_RATE_LOCK:
                    if time.monotonic() < _GOOGLE_COOLDOWN_UNTIL:
                        return False
                    wait_s = 0.08 - (time.monotonic() - _GOOGLE_LAST_CALL_TS)
                    if wait_s > 0:
                        time.sleep(wait_s)
                    _GOOGLE_LAST_CALL_TS = time.monotonic()

                joined = delim.join(texts[i].strip() for i in group_indices)
                try:
                    translator = GoogleTranslator(source=src_iso, target=tgt_iso)
                    if len(joined) <= 4500:
                        translated_joined = translator.translate(joined) or ""
                        parts = [p.strip() for p in re.split(r"\s*§§§\s*", translated_joined)]
                        if len(parts) == len(group_indices):
                            for idx, part in zip(group_indices, parts):
                                out[idx] = part or texts[idx]
                            return True
                    # Delimiter count differed: split recursively instead of slow 1-by-1 HTTP loops
                    if len(group_indices) > 1 and depth < 3:
                        mid = len(group_indices) // 2
                        return _translate_google_group(group_indices[:mid], depth + 1) and _translate_google_group(group_indices[mid:], depth + 1)
                    single_idx = group_indices[0]
                    res_single = translator.translate(texts[single_idx].strip()[:4500]) or ""
                    out[single_idx] = res_single.strip() or texts[single_idx]
                    return True
                except Exception as exc:
                    msg = str(exc).lower()
                    if "too many requests" in msg or "429" in msg:
                        with _FREE_RATE_LOCK:
                            _GOOGLE_COOLDOWN_UNTIL = time.monotonic() + 20.0
                        logger.warning("GoogleTranslator hit rate limit; cooling down 20s.")
                    else:
                        logger.info("GoogleTranslator sub-batch unavailable (%s).", exc)
                    return False

            if len(sub_groups) == 1:
                all_google_ok = _translate_google_group(sub_groups[0])
            else:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(4, len(sub_groups))) as pool:
                    all_google_ok = all(pool.map(_translate_google_group, sub_groups))

            if all_google_ok:
                return out

        # 2. Fallback to MyMemoryTranslator only for compact missing slices (never stall large docs)
        if time.monotonic() < _MYMEMORY_COOLDOWN_UNTIL or len(non_empty_indices) > 20:
            return out

        src_mm = _NLLB_TO_MYMEMORY.get(resolved_src, src_iso)
        tgt_mm = _NLLB_TO_MYMEMORY.get(resolved_tgt, tgt_iso)
        try:
            mm = MyMemoryTranslator(source=src_mm, target=tgt_mm)
        except Exception as exc:
            logger.warning("MyMemoryTranslator unsupported for %s -> %s (%s).", src_mm, tgt_mm, exc)
            return out

        for idx in non_empty_indices[:15]:
            if out[idx] != texts[idx]:
                continue
            if time.monotonic() < _MYMEMORY_COOLDOWN_UNTIL:
                break
            cleaned = (texts[idx] or "").strip()
            chunks = self._split_for_mymemory(cleaned, max_chars=450)
            translated_chunks: list[str] = []
            for chunk in chunks:
                res_chunk, rate_limited = self._translate_chunk_with_retry_guarded(mm, chunk)
                translated_chunks.append(res_chunk)
                if rate_limited:
                    with _FREE_RATE_LOCK:
                        _MYMEMORY_COOLDOWN_UNTIL = time.monotonic() + 45.0
                    break
            joined_mm = " ".join(translated_chunks).strip()
            if joined_mm:
                out[idx] = joined_mm
        return out

    @staticmethod
    def _translate_chunk_with_retry_guarded(translator, chunk: str) -> tuple[str, bool]:
        for attempt in range(2):
            try:
                res = translator.translate(chunk)
                if res:
                    return res, False
            except Exception as exc:
                msg = str(exc).lower()
                if "too many requests" in msg or "429" in msg:
                    logger.warning("MyMemory rate limit reached; cooling down to avoid stalls.")
                    return chunk, True
                logger.warning("MyMemory translation attempt %s failed: %s", attempt + 1, exc)
                if attempt == 0:
                    time.sleep(0.4)
        return chunk, False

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
