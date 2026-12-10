"""Context-Aware Comic Dialogue, Narration & Sound Effect (SFX) Translation Engine."""
from __future__ import annotations

import json
import logging
from typing import Any

from app.models.comic_schemas import ComicRegion
from app.services.languages import get_language_name, resolve_language_code
from app.services.llm_client import LLMClient
from app.services.translator import FreeTranslatorFallback, TranslationService

logger = logging.getLogger(__name__)

_STYLE_GUIDANCE = {
    "natural": "Idiomatic, expressive conversational comic dialogue matching natural speech flow.",
    "literal": "Faithful, closer-to-source wording preserving nuances and literal meaning.",
    "localized": "Adapted humor, expressions, and cultural phrasing to resonate naturally with target readers.",
}


def _classify_sfx_category(text: str) -> str:
    s = (text or "").strip()
    if any(k in s for k in ("ドン", "ドカ", "バキ", "ガツ", "BANG", "BAM", "CRASH", "BOOM", "THUD")):
        return "impact"
    if any(k in s for k in ("シュ", "サッ", "ギュ", "ピュー", "WHOOSH", "SWISH", "ZOOM", "DASH")):
        return "movement"
    if any(k in s for k in ("ギョ", "ハッ", "ガーン", "えっ", "GASP", "SHOCK", "WHOA")):
        return "surprise"
    if any(k in s for k in ("ドキ", "シク", "ニコ", "イラ", "THUMP", "SOB", "GRIN")):
        return "emotional"
    return "environmental"


class ComicContextualTranslator:
    """Translates comic pages with surrounding panel/dialogue/SFX context and style preservation."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm = llm_client or LLMClient()
        self.nllb = TranslationService()
        self.free_translator = FreeTranslatorFallback()

    def translate_page_regions(
        self,
        regions: list[ComicRegion],
        source_lang: str,
        target_lang: str,
        context_profile: dict[str, Any],
        previous_dialogues: list[str] | None = None,
        translation_style: str = "natural",
        preserve_names: bool = True,
        sfx_mode: str = "replace",
        custom_instructions: str | None = None,
    ) -> list[ComicRegion]:
        """Translate all ordered regions on a comic page using panel & story context."""
        if not regions:
            return []

        resolved_src = resolve_language_code(source_lang) if source_lang != "auto" else "auto"
        resolved_tgt = resolve_language_code(target_lang)
        src_name = "Auto-detected language" if resolved_src == "auto" else get_language_name(resolved_src)
        tgt_name = get_language_name(resolved_tgt)

        non_empty = [r for r in regions if (r.original_text or "").strip()]
        if not non_empty:
            return regions

        if self.llm.is_configured:
            translated_map = self._translate_via_llm(
                regions=non_empty,
                src_name=src_name,
                tgt_name=tgt_name,
                resolved_tgt=resolved_tgt,
                context_profile=context_profile,
                previous_dialogues=previous_dialogues or [],
                translation_style=translation_style,
                preserve_names=preserve_names,
                sfx_mode=sfx_mode,
                custom_instructions=custom_instructions,
            )
        else:
            translated_map = self._translate_via_fallback(non_empty, resolved_src, resolved_tgt)

        updated: list[ComicRegion] = []
        for reg in regions:
            orig = (reg.original_text or "").strip()
            if not orig:
                updated.append(reg)
                continue
            item = translated_map.get(reg.region_id) or {}
            t_text = (item.get("translated_text") or "").strip()
            sfx_cat = item.get("sfx_category") or (_classify_sfx_category(orig) if reg.region_type == "sfx" else None)

            if reg.region_type == "sfx":
                if sfx_mode == "preserve_annotate" and t_text:
                    display = f"{orig} ({t_text})"
                elif sfx_mode == "meaning_only" and t_text:
                    display = f"[{t_text}]"
                else:
                    display = t_text or orig
            else:
                display = t_text or orig

            reasons = list(reg.review_reasons)
            if not t_text or (t_text == orig and resolved_src != resolved_tgt and len(orig) >= 3):
                if "Untranslated or echoed output" not in reasons:
                    reasons.append("Untranslated or echoed output")

            updated.append(
                reg.model_copy(
                    update={
                        "translated_text": display,
                        "sfx_category": sfx_cat,
                        "needs_review": bool(reasons),
                        "review_reasons": reasons,
                    }
                )
            )
        return updated

    def translate_single_region(
        self,
        target_region: ComicRegion,
        page_regions: list[ComicRegion],
        source_lang: str,
        target_lang: str,
        context_profile: dict[str, Any],
        translation_style: str = "natural",
        preserve_names: bool = True,
        sfx_mode: str = "replace",
    ) -> ComicRegion:
        """Re-translate one selected region using surrounding bubbles on the page as context."""
        idx = next((i for i, r in enumerate(page_regions) if r.region_id == target_region.region_id), -1)
        prev_lines = [
            f"{r.original_text} => {r.translated_text}"
            for r in page_regions[max(0, idx - 3) : max(0, idx)]
            if r.original_text and r.translated_text
        ]
        res_list = self.translate_page_regions(
            regions=[target_region],
            source_lang=source_lang,
            target_lang=target_lang,
            context_profile=context_profile,
            previous_dialogues=prev_lines,
            translation_style=translation_style,
            preserve_names=preserve_names,
            sfx_mode=sfx_mode,
        )
        return res_list[0] if res_list else target_region

    def _translate_via_llm(
        self,
        regions: list[ComicRegion],
        src_name: str,
        tgt_name: str,
        resolved_tgt: str,
        context_profile: dict[str, Any],
        previous_dialogues: list[str],
        translation_style: str,
        preserve_names: bool,
        sfx_mode: str,
        custom_instructions: str | None,
    ) -> dict[str, dict[str, Any]]:
        style_rule = _STYLE_GUIDANCE.get(translation_style, _STYLE_GUIDANCE["natural"])
        names_rule = (
            "Keep established character and proper names faithful to their original/standard canonical spellings."
            if preserve_names
            else "Adapt names naturally if appropriate in target language."
        )
        entities = ", ".join(context_profile.get("characters_and_entities") or []) or "(none identified yet)"
        glossary = json.dumps(context_profile.get("glossary") or {}, ensure_ascii=False)
        prev_ctx = "\n".join(previous_dialogues[-6:]) or "(start of sequence)"
        payload_regions = [
            {
                "region_id": r.region_id,
                "panel_id": r.panel_id,
                "order": r.reading_order,
                "region_type": r.region_type,
                "orientation": r.orientation,
                "text": r.original_text,
            }
            for r in regions
        ]

        sys_prompt = (
            f"You are an expert Comic/Manga dialogue translator & localizer from {src_name} into {tgt_name}. "
            f"Style: {style_rule} {names_rule} "
            "Translate each region using panel & neighboring bubble context for speaker intent, humor, emotion, and story flow. "
            "For `sfx` regions, convey expressive contextual sound meaning (distinguishing impact, movement, surprise, emotional, environmental) "
            "never inventing dialogue if OCR text is fragmentary. Return strictly valid JSON."
        )
        custom_block = f"\nCustom User Instructions: {custom_instructions}" if custom_instructions else ""
        user_prompt = (
            f"Characters/Entities: {entities}\nGlossary: {glossary}\n"
            f"Preceding Dialogue:\n{prev_ctx}\nSFX Mode: {sfx_mode}{custom_block}\n\n"
            'Return ONLY JSON: {"translations": [{"region_id": "...", "translated_text": "...", "sfx_category": "impact|movement|surprise|emotional|environmental|null"}]}\n'
            f"regions:\n{json.dumps(payload_regions, ensure_ascii=False)}"
        )

        out: dict[str, dict[str, Any]] = {}
        try:
            parsed = self.llm.complete_json(sys_prompt, user_prompt, max_tokens=4096, temperature=0.2)
            for row in parsed.get("translations", []):
                if not isinstance(row, dict):
                    continue
                rid = str(row.get("region_id") or "")
                t_val = str(row.get("translated_text") or "").strip()
                if not rid or not t_val:
                    continue
                out[rid] = {
                    "translated_text": t_val,
                    "sfx_category": row.get("sfx_category"),
                }
        except Exception as exc:
            logger.warning("Comic LLM translation batch failed (%s); falling back.", exc)

        missing = [r for r in regions if r.region_id not in out]
        if missing:
            fb = self._translate_via_fallback(missing, "auto", resolved_tgt)
            out.update(fb)
        return out

    def _translate_via_fallback(
        self,
        regions: list[ComicRegion],
        source_lang: str,
        target_lang: str,
    ) -> dict[str, dict[str, Any]]:
        texts = [r.original_text for r in regions]
        translated: list[str] = list(texts)
        if self.nllb.is_available:
            translated = [self.nllb.translate(t, source_lang, target_lang) for t in texts]
        elif self.free_translator.is_available:
            translated = self.free_translator.translate_batch(texts, source_lang, target_lang)
        return {
            reg.region_id: {
                "translated_text": (t or "").strip() or reg.original_text,
                "sfx_category": _classify_sfx_category(reg.original_text) if reg.region_type == "sfx" else None,
            }
            for reg, t in zip(regions, translated)
        }
