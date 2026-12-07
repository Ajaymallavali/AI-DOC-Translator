"""Whole-document context analysis, glossary consistency, and grammar-refined translation pipeline."""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from typing import Any, Callable

from app.core.config import settings
from app.services.languages import (
    detect_language,
    detect_language_from_hints,
    expected_script_matches,
    get_language_name,
    resolve_language_code,
)
from app.services.llm_client import LLMClient
from app.services.translator import FreeTranslatorFallback, TranslationService

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, str, str], None]

GENRE_GUIDELINES = {
    "comic": (
        "This is a comic / graphic novel. Keep dialogue punchy, expressive, and natural for speech bubbles. "
        "Preserve character voices, humor, sound effects/onomatopoeia nuance, and emotional rhythm."
    ),
    "novel": (
        "This is a novel or story. Preserve narrative voice, character names, literary flow, emotional tone, "
        "and natural storytelling syntax in the target language."
    ),
    "documentary": (
        "This is a documentary or script. Preserve narration cadence, speaker continuity, factual accuracy, "
        "and clear spoken readability."
    ),
    "educational": (
        "This is educational or academic material. Preserve technical definitions, conceptual accuracy, "
        "and clear, grammatically precise instructional prose."
    ),
    "marketing": (
        "This is marketing or promotional material. Preserve persuasive intent, brand voice, call-to-action clarity, "
        "and natural idiomatic appeal for the target audience."
    ),
    "business": (
        "This is a business or formal report. Maintain professional register, accurate terminology, numbers, "
        "and crisp executive grammar."
    ),
    "general": (
        "Translate meaning accurately with natural, fluent grammar and consistent terminology in the target language."
    ),
}


class ContextualTranslationPipeline:
    """
    Translates an entire document with global context awareness, glossary consistency,
    grammar refinement, and optional reading-assistance explanations.
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        nllb_service: TranslationService | None = None,
        free_translator: FreeTranslatorFallback | None = None,
    ) -> None:
        self.llm = llm_client or LLMClient()
        self.nllb = nllb_service or TranslationService()
        self.free_translator = free_translator or FreeTranslatorFallback()

    def _active_engine_name(self) -> str:
        if self.llm.is_configured:
            return f"{self.llm.provider} ({self.llm.model})"
        if self.nllb.is_available:
            return "nllb-200"
        if self.free_translator.is_available:
            return "free-multilingual"
        return "none"

    def detect_source_language(
        self,
        extracted: dict[str, Any],
        filename: str | None = None,
    ) -> dict[str, Any]:
        """
        Detect document source language using text scripts, PDF metadata/bookmarks/fonts,
        and the configured AI Engine when text is sparse, scanned, or ambiguous.
        """
        full_text = (extracted.get("text") or "").strip()
        hints = dict(extracted.get("metadata_hints") or {})
        effective_name = filename or str(hints.get("filename") or "")
        hint_code, hint_reason = detect_language_from_hints(
            filename=effective_name,
            toc_titles=hints.get("toc") or [],
            metadata=hints.get("metadata") or {},
            font_names=hints.get("fonts") or [],
        )

        if len(full_text) >= 25:
            code = detect_language(full_text)
            return {
                "code": code,
                "name": get_language_name(code),
                "method": "script_and_text",
                "confidence": "high",
                "reason": "Detected directly from extracted document text.",
                "genre": None,
                "llm_used": False,
            }

        # Sparse or scanned image PDF without OCR text: consult AI Engine using structural hints
        if self.llm.is_configured:
            try:
                system_prompt = (
                    "You identify the primary language and document genre of uploaded PDFs and DOCX files. "
                    "When a PDF is scanned/image-only without OCR text, use the filename, embedded font names, "
                    "PDF metadata, and bookmarks/TOC to determine its true source language. Respond strictly with valid JSON."
                )
                user_prompt = (
                    f"Filename: {effective_name or '(unknown)'}\n"
                    f"Extracted text snippet: {full_text[:600] or '(none — scanned image PDF)'}\n"
                    f"PDF Metadata: {json.dumps(hints.get('metadata') or {}, ensure_ascii=False)}\n"
                    f"Bookmarks / TOC: {json.dumps((hints.get('toc') or [])[:12], ensure_ascii=False)}\n"
                    f"Embedded Fonts: {json.dumps((hints.get('fonts') or [])[:15], ensure_ascii=False)}\n"
                    f"Heuristic guess: {hint_code or 'unknown'} ({hint_reason or 'none'})\n\n"
                    "Return JSON:\n"
                    '{"language_code": "NLLB code e.g. jpn_Jpan, eng_Latn, hin_Deva", '
                    '"confidence": "high|medium|low", '
                    '"reason": "1 concise sentence explaining why", '
                    '"genre": "comic|novel|documentary|educational|marketing|business|general"}'
                )
                parsed = self.llm.complete_json(system_prompt, user_prompt, max_tokens=260, temperature=0.1)
                raw_code = str(parsed.get("language_code") or "").strip()
                resolved = resolve_language_code(raw_code) if raw_code else ""
                if resolved and resolved != "auto":
                    genre_val = str(parsed.get("genre") or "").lower()
                    return {
                        "code": resolved,
                        "name": get_language_name(resolved),
                        "method": "ai_engine+pdf_hints",
                        "confidence": str(parsed.get("confidence") or "medium").lower(),
                        "reason": str(parsed.get("reason") or hint_reason or "Identified by AI Engine from document signals."),
                        "genre": genre_val if genre_val in GENRE_GUIDELINES else None,
                        "llm_used": True,
                    }
            except Exception as exc:
                logger.warning("AI source-language hint detection fallback: %s", exc)

        if full_text:
            code = detect_language(full_text)
            return {
                "code": code,
                "name": get_language_name(code),
                "method": "script_and_text",
                "confidence": "medium",
                "reason": "Detected from short extracted text snippet.",
                "genre": None,
                "llm_used": False,
            }

        if hint_code:
            inferred_genre = "comic" if "manga" in effective_name.lower() or "comic" in effective_name.lower() else "general"
            return {
                "code": hint_code,
                "name": get_language_name(hint_code),
                "method": "pdf_hints",
                "confidence": "medium",
                "reason": hint_reason,
                "genre": inferred_genre,
                "llm_used": False,
            }

        return {
            "code": "eng_Latn",
            "name": "English",
            "method": "default_fallback",
            "confidence": "low",
            "reason": "No selectable text or language fonts detected (scanned PDF without OCR).",
            "genre": "comic" if "comic" in effective_name.lower() or "manga" in effective_name.lower() else "general",
            "llm_used": False,
        }

    def analyze_document_preview(
        self,
        extracted: dict[str, Any],
        target_lang: str = "eng_Latn",
        custom_instructions: str | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Analyze uploaded document before translation to preview language, genre, tone, and entities."""
        full_text = (extracted.get("text") or "").strip()
        segments: list[dict[str, Any]] = list(extracted.get("segments") or [])
        warnings: list[str] = list(extracted.get("warnings") or [])

        lang_info = self.detect_source_language(extracted, filename=filename)
        detected_code = lang_info["code"]
        detected_name = lang_info["name"]
        detection_method = lang_info["method"]
        detection_confidence = lang_info["confidence"]
        detection_reason = lang_info["reason"]

        resolved_tgt = resolve_language_code(target_lang)
        tgt_name = get_language_name(resolved_tgt)

        if not full_text or not segments:
            genre = lang_info.get("genre") or "general"
            ocr_note = warnings[0] if warnings else "Scanned/image-only pages detected without selectable text."
            return {
                "page_count": int(extracted.get("pages", 1)),
                "segment_count": 0,
                "detected_language": detected_code,
                "detected_language_name": detected_name,
                "detection_method": detection_method,
                "detection_confidence": detection_confidence,
                "detection_reason": detection_reason,
                "extraction_method": extracted.get("method", "scanned-image-pdf"),
                "ocr_pages": list(extracted.get("ocr_pages") or []),
                "recommended_genre": genre,
                "recommended_tone": "conversational" if genre == "comic" else "natural",
                "subject_summary": f"{detection_reason} {ocr_note}",
                "characters_and_entities": [],
                "glossary_preview": {},
                "sample_segments": [],
                "warnings": warnings,
                "llm_used": bool(lang_info.get("llm_used")),
            }

        profile = self._analyze_document_context(
            full_text=full_text,
            segments=segments,
            src_name=detected_name,
            tgt_name=tgt_name,
            requested_genre="auto",
            requested_tone="auto",
            requested_audience="general",
            custom_instructions=custom_instructions,
        )

        # Let AI Engine refine source language when text exists (e.g. Marathi vs Hindi, Japanese vs Chinese, dialects)
        ai_lang_raw = (profile.get("detected_source_language") or "").strip()
        if ai_lang_raw:
            ai_resolved = resolve_language_code(ai_lang_raw)
            if ai_resolved and ai_resolved != "auto":
                detected_code = ai_resolved
                detected_name = get_language_name(ai_resolved)
                detection_method = "ai_engine"
                detection_confidence = str(profile.get("language_confidence") or "high").lower()
                if profile.get("language_reason"):
                    detection_reason = str(profile["language_reason"])

        return {
            "page_count": int(extracted.get("pages", 1)),
            "segment_count": len(segments),
            "detected_language": detected_code,
            "detected_language_name": detected_name,
            "detection_method": detection_method,
            "detection_confidence": detection_confidence,
            "detection_reason": detection_reason,
            "extraction_method": extracted.get("method", "unknown"),
            "ocr_pages": list(extracted.get("ocr_pages") or []),
            "recommended_genre": profile.get("genre", "general"),
            "recommended_tone": profile.get("tone_and_style", "natural"),
            "subject_summary": profile.get("subject_summary", ""),
            "characters_and_entities": list(profile.get("characters_and_entities") or []),
            "glossary_preview": dict(profile.get("glossary") or {}),
            "sample_segments": [s["text"][:220] for s in segments[:4] if s.get("text")],
            "warnings": warnings,
            "llm_used": bool(profile.get("llm_used")),
        }

    def process_document(
        self,
        extracted: dict[str, Any],
        source_lang: str,
        target_lang: str,
        document_type: str = "auto",
        tone: str = "auto",
        audience: str = "general",
        include_explanations: bool = False,
        summarize: bool = False,
        custom_instructions: str | None = None,
        progress_cb: ProgressCallback | None = None,
        checkpoint_data: dict[str, Any] | None = None,
        checkpoint_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        def _notify(pct: int, status: str, step: str) -> None:
            if progress_cb:
                progress_cb(pct, status, step)

        full_text = (extracted.get("text") or "").strip()
        segments: list[dict[str, Any]] = list(extracted.get("segments") or [])
        page_count = int(extracted.get("pages") or 1)
        if not full_text or not segments:
            warn_hint = "; ".join(extracted.get("warnings") or [])
            raise ValueError(
                "No readable text could be extracted from this document. "
                + (warn_hint if warn_hint else "If this is a scanned/image PDF (like a manga/comic), ensure Tesseract OCR is installed or run via Docker.")
            )

        if page_count > settings.MAX_DOCUMENT_PAGES:
            raise ValueError(
                f"Document has {page_count:,} pages, exceeding maximum supported limit ({settings.MAX_DOCUMENT_PAGES:,} pages)."
            )

        if len(full_text) > settings.MAX_DOCUMENT_CHARS:
            raise ValueError(
                f"Document exceeds maximum supported length ({settings.MAX_DOCUMENT_CHARS:,} characters)."
            )

        _notify(10, "analyzing", "Detecting source language and document structure")
        resolved_src = resolve_language_code(source_lang)
        if resolved_src == "auto":
            resolved_src = self.detect_source_language(extracted)["code"]
        resolved_tgt = resolve_language_code(target_lang)

        src_name = get_language_name(resolved_src)
        tgt_name = get_language_name(resolved_tgt)

        # Stage 1: Whole-document context analysis (reuse checkpoint if resuming)
        existing_cp = checkpoint_data or {}
        if existing_cp.get("context_profile"):
            context_profile = existing_cp["context_profile"]
        else:
            _notify(20, "analyzing", "Analyzing document context, genre, speakers, and terminology")
            context_profile = self._analyze_document_context(
                full_text=full_text,
                segments=segments,
                src_name=src_name,
                tgt_name=tgt_name,
                requested_genre=document_type,
                requested_tone=tone,
                requested_audience=audience,
                custom_instructions=custom_instructions,
            )

        # Stage 2: Translate & refine segments with incremental checkpointing
        translated_segments = self._translate_and_refine_segments(
            segments=segments,
            source_lang=resolved_src,
            target_lang=resolved_tgt,
            src_name=src_name,
            tgt_name=tgt_name,
            context_profile=context_profile,
            include_explanations=include_explanations,
            progress_cb=_notify,
            initial_results=existing_cp.get("translated_by_id"),
            checkpoint_cb=(
                (
                    lambda by_id: checkpoint_cb(
                        {
                            "context_profile": context_profile,
                            "translated_by_id": {
                                sid: {
                                    "text": val.get("text", ""),
                                    "translated_text": val.get("translated_text", ""),
                                    "explanation": val.get("explanation"),
                                }
                                for sid, val in by_id.items()
                            },
                        }
                    )
                )
                if checkpoint_cb
                else None
            ),
        )

        # Stage 3: Optional target-language summary (powered by fail-safe DocumentAIAgent)
        summary = None
        agent_summary = None
        if summarize:
            _notify(88, "refining", "Generating AI summary & key takeaways in target language")
            try:
                from app.services.agent_engine import DocumentAIAgent

                agent = DocumentAIAgent(
                    llm_client=self.llm,
                    nllb_translator=self.nllb,
                    free_translator=self.free_translator,
                )
                agent_summary = agent.summarize_document(
                    extracted=extracted,
                    source_lang=resolved_src,
                    target_lang=resolved_tgt,
                    summary_style="executive",
                    custom_instructions=custom_instructions,
                    pre_translated_segments=translated_segments,
                )
                summary = agent_summary.get("formatted_text") or agent_summary.get("executive_summary")
            except Exception as sum_exc:
                logger.warning("Agent structured summary fallback: %s", sum_exc)
                summary = self._generate_summary(
                    translated_segments=translated_segments,
                    tgt_name=tgt_name,
                    source_lang=resolved_src,
                    target_lang=resolved_tgt,
                    context_profile=context_profile,
                )

        translated_full_text = "\n\n".join(
            s["translated_text"] for s in translated_segments if s.get("translated_text")
        )

        return {
            "source_lang": resolved_src,
            "source_lang_name": src_name,
            "target_lang": resolved_tgt,
            "target_lang_name": tgt_name,
            "context_profile": context_profile,
            "glossary": context_profile.get("glossary", {}),
            "segments": translated_segments,
            "translated_text": translated_full_text,
            "summary": summary,
            "agent_summary": agent_summary,
            "usage_stats": {
                **self.llm.usage.to_dict(),
                "translation_engine": self._active_engine_name(),
                "llm_refinement_applied": bool(context_profile.get("llm_used")),
                "segments_count": len(translated_segments),
                "ocr_pages": extracted.get("ocr_pages", []),
                "extraction_method": extracted.get("method", "unknown"),
                "warnings": extracted.get("warnings", []),
            },
        }

    def _analyze_document_context(
        self,
        full_text: str,
        segments: list[dict[str, Any]],
        src_name: str,
        tgt_name: str,
        requested_genre: str,
        requested_tone: str,
        requested_audience: str,
        custom_instructions: str | None = None,
    ) -> dict[str, Any]:
        sample_text = self._build_representative_sample(segments, max_chars=7000)

        if not self.llm.is_configured:
            profile = self._heuristic_context_profile(
                segments=segments,
                full_text=full_text,
                src_name=src_name,
                tgt_name=tgt_name,
                requested_genre=requested_genre,
                requested_tone=requested_tone,
                requested_audience=requested_audience,
            )
            if custom_instructions:
                profile["custom_instructions"] = custom_instructions.strip()
            return profile

        fallback_genre = requested_genre if requested_genre != "auto" else "general"
        fallback_tone = requested_tone if requested_tone != "auto" else "natural"
        custom_clause = (
            f"\nUser's custom translation requirements: {custom_instructions.strip()}"
            if custom_instructions and custom_instructions.strip()
            else ""
        )

        system_prompt = (
            "You are a senior literary and technical localization architect. "
            "Analyze the provided document sample BEFORE translation so the entire book, comic, or document "
            "is translated with unified meaning, natural grammar, and consistent names/terminology. "
            "Respond strictly with valid JSON."
        )
        user_prompt = f"""Analyze this document ({src_name} -> {tgt_name}).
User hints -> genre: {requested_genre}, tone: {requested_tone}, audience: {requested_audience}.{custom_clause}

Return a JSON object with these exact keys:
- "detected_source_language": NLLB code or exact language name of the document text (e.g. "jpn_Jpan", "eng_Latn", "hin_Deva", "tel_Telu", "mar_Deva")
- "language_confidence": one of ["high", "medium", "low"]
- "language_reason": 1 short sentence explaining how the source language was identified
- "genre": one of ["comic", "novel", "documentary", "educational", "marketing", "business", "general"]
- "subject_summary": 2-3 sentence summary of what the document communicates
- "target_audience": concise description of intended readers
- "tone_and_style": concise description of voice/register (e.g., "punchy comic banter", "warm literary", "formal technical")
- "characters_and_entities": list of up to 15 important character names, places, or brands to keep consistent
- "glossary": JSON object mapping up to 20 key source-language terms/phrases to their best {tgt_name} translations
- "translation_guidelines": 2-3 concrete rules for translating this document naturally into {tgt_name}

Document sample:
\"\"\"
{sample_text}
\"\"\""""
        try:
            profile = self.llm.complete_json(system_prompt, user_prompt, max_tokens=1600, temperature=0.1)
            genre = str(profile.get("genre") or fallback_genre).lower()
            if genre not in GENRE_GUIDELINES:
                genre = fallback_genre
            return {
                "llm_used": True,
                "detected_source_language": str(profile.get("detected_source_language") or "").strip() or None,
                "language_confidence": str(profile.get("language_confidence") or "high").lower(),
                "language_reason": str(profile.get("language_reason") or "").strip() or None,
                "genre": genre,
                "subject_summary": str(profile.get("subject_summary") or ""),
                "target_audience": str(profile.get("target_audience") or requested_audience),
                "tone_and_style": str(profile.get("tone_and_style") or fallback_tone),
                "characters_and_entities": list(profile.get("characters_and_entities") or []),
                "glossary": dict(profile.get("glossary") or {}),
                "translation_guidelines": str(
                    profile.get("translation_guidelines") or GENRE_GUIDELINES.get(genre, GENRE_GUIDELINES["general"])
                ),
                "custom_instructions": (custom_instructions or "").strip() or None,
            }
        except Exception as exc:
            logger.warning("LLM context analysis failed, using heuristic profile: %s", exc)
            profile = self._heuristic_context_profile(
                segments=segments,
                full_text=full_text,
                src_name=src_name,
                tgt_name=tgt_name,
                requested_genre=requested_genre,
                requested_tone=requested_tone,
                requested_audience=requested_audience,
            )
            if custom_instructions:
                profile["custom_instructions"] = custom_instructions.strip()
            return profile

    def _heuristic_context_profile(
        self,
        segments: list[dict[str, Any]],
        full_text: str,
        src_name: str,
        tgt_name: str,
        requested_genre: str,
        requested_tone: str,
        requested_audience: str,
    ) -> dict[str, Any]:
        """Infer document genre, tone, and speaker/entity names without an external LLM key."""
        genre = requested_genre if requested_genre != "auto" else "general"
        dialogue_lines = sum(
            1 for s in segments if re.match(r"^[A-Za-z\u0900-\u0D7F][A-Za-z0-9\s]{1,25}:\s+", s.get("text", ""))
        )
        short_lines = sum(1 for s in segments if len(s.get("text", "")) < 90)
        exclamations = full_text.count("!") + full_text.count("?!")

        if requested_genre == "auto":
            if dialogue_lines >= max(2, len(segments) // 4) or (
                short_lines >= max(3, int(len(segments) * 0.7)) and exclamations >= 2
            ):
                genre = "comic"
            elif any(k in full_text.lower() for k in ("chapter ", "lesson ", "definition", "exercise")):
                genre = "educational"
            elif any(k in full_text.lower() for k in ("quarterly", "revenue", "summary", "executive")):
                genre = "business"
            elif len(full_text) > 1200:
                genre = "novel"

        tone = requested_tone if requested_tone != "auto" else (
            "expressive & conversational" if genre == "comic" else "natural"
        )

        # Extract recurring speaker labels or capitalized entities
        speakers = re.findall(r"(?m)^([A-Za-z][A-Za-z\s]{1,20}):\s+", full_text)
        entities = [name for name, _ in Counter(s.strip() for s in speakers).most_common(10)]

        engine = self._active_engine_name()
        return {
            "llm_used": False,
            "genre": genre,
            "subject_summary": (
                f"Detected {genre} document ({len(segments)} segments, {src_name} -> {tgt_name}) "
                f"processed using built-in {engine} engine + grammar normalization."
            ),
            "target_audience": requested_audience,
            "tone_and_style": tone,
            "characters_and_entities": entities,
            "glossary": {},
            "translation_guidelines": GENRE_GUIDELINES.get(genre, GENRE_GUIDELINES["general"]),
        }

    def _translate_and_refine_segments(
        self,
        segments: list[dict[str, Any]],
        source_lang: str,
        target_lang: str,
        src_name: str,
        tgt_name: str,
        context_profile: dict[str, Any],
        include_explanations: bool,
        progress_cb: Callable[[int, str, str], None],
        initial_results: dict[str, dict[str, Any]] | None = None,
        checkpoint_cb: Callable[[dict[str, dict[str, Any]]], None] | None = None,
    ) -> list[dict[str, Any]]:
        if source_lang == target_lang and not self.llm.is_configured:
            return [
                {
                    **seg,
                    "translated_text": self._refine_grammar_heuristic(
                        seg["text"], target_lang, context_profile.get("genre", "general")
                    ),
                    "explanation": None,
                    "refinement_applied": False,
                }
                for seg in segments
            ]

        translation_memory: dict[str, str] = {}
        explanation_memory: dict[str, str | None] = {}
        results_by_id: dict[str, dict[str, Any]] = {}

        if initial_results:
            seg_map = {s["segment_id"]: s for s in segments}
            for sid, seg_data in initial_results.items():
                base_seg = seg_map.get(sid, {})
                merged = {
                    **base_seg,
                    **seg_data,
                    "segment_id": sid,
                    "refinement_applied": bool(self.llm.is_configured),
                }
                results_by_id[sid] = merged
                orig = (merged.get("text") or "").strip()
                t_val = (merged.get("translated_text") or "").strip()
                if orig and t_val:
                    translation_memory[orig] = t_val
                    explanation_memory[orig] = merged.get("explanation")

        # Use smaller batches for local Ollama models to maximize JSON & grammar reliability
        is_local_ollama = self.llm.provider == "ollama"
        batch_chars = min(1600, settings.LLM_BATCH_CHARS) if is_local_ollama else settings.LLM_BATCH_CHARS
        batch_items = 8 if is_local_ollama else 18
        batches = self._batch_segments(segments, max_chars=batch_chars, max_items=batch_items)
        total_batches = max(1, len(batches))
        # Throttle checkpoint commits on 1,000-1,500 page documents (~25 checkpoints total max)
        checkpoint_interval = max(1, total_batches // 25)
        last_notified_pct = -1
        previous_tail: list[str] = []

        for b_idx, batch in enumerate(batches):
            pct = 25 + int((b_idx / total_batches) * 60)
            if pct != last_notified_pct:
                last_notified_pct = pct
                progress_cb(
                    pct,
                    "translating",
                    f"Translating & refining grammar (batch {b_idx + 1}/{total_batches})",
                )

            uncached = []
            for seg in batch:
                if seg["segment_id"] in results_by_id:
                    continue
                key = seg["text"].strip()
                if key in translation_memory:
                    results_by_id[seg["segment_id"]] = {
                        **seg,
                        "translated_text": translation_memory[key],
                        "explanation": explanation_memory.get(key) if include_explanations else None,
                        "refinement_applied": bool(self.llm.is_configured),
                    }
                else:
                    uncached.append(seg)

            if not uncached:
                continue

            if self.llm.is_configured:
                translated_batch = self._llm_translate_batch(
                    batch=uncached,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    src_name=src_name,
                    tgt_name=tgt_name,
                    context_profile=context_profile,
                    previous_tail=previous_tail,
                    include_explanations=include_explanations,
                )
            else:
                translated_batch = self._non_llm_translate_batch(
                    batch=uncached,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    genre=context_profile.get("genre", "general"),
                    include_explanations=include_explanations,
                )

            new_tail: list[str] = []
            for seg in uncached:
                item = translated_batch.get(seg["segment_id"]) or {}
                t_text = (item.get("translated_text") or "").strip() or seg["text"]
                expl = item.get("explanation") if include_explanations else None
                seg_key = seg["text"].strip()
                if len(seg_key) <= 500 and len(translation_memory) < 10_000:
                    translation_memory[seg_key] = t_text
                    explanation_memory[seg_key] = expl
                results_by_id[seg["segment_id"]] = {
                    **seg,
                    "translated_text": t_text,
                    "explanation": expl,
                    "refinement_applied": bool(self.llm.is_configured),
                }
                new_tail.append(f"{seg['text']} => {t_text}")
            previous_tail = new_tail[-3:]
            if checkpoint_cb and ((b_idx + 1) % checkpoint_interval == 0 or (b_idx + 1) == total_batches):
                checkpoint_cb(results_by_id)

        return [results_by_id[s["segment_id"]] for s in segments]

    def _llm_translate_batch(
        self,
        batch: list[dict[str, Any]],
        source_lang: str,
        target_lang: str,
        src_name: str,
        tgt_name: str,
        context_profile: dict[str, Any],
        previous_tail: list[str],
        include_explanations: bool,
    ) -> dict[str, dict[str, Any]]:
        genre = context_profile.get("genre", "general")
        genre_rule = GENRE_GUIDELINES.get(genre, GENRE_GUIDELINES["general"])
        glossary_lines = "\n".join(
            f"- {k} -> {v}" for k, v in list((context_profile.get("glossary") or {}).items())[:20]
        ) or "(none)"
        entities = ", ".join(context_profile.get("characters_and_entities") or []) or "(none)"
        prev_context = "\n".join(previous_tail) if previous_tail else "(start of document)"

        explanation_instruction = (
            f'Also include "explanation": a concise 1-sentence easy-to-understand reading note in {tgt_name} '
            "clarifying implied context or idioms."
            if include_explanations
            else 'Set "explanation" to null.'
        )

        items_payload = [
            {
                "segment_id": s["segment_id"],
                "page": s.get("page_number", 1),
                "order": idx + 1,
                "kind": s.get("kind", "paragraph"),
                "text": s["text"],
            }
            for idx, s in enumerate(batch)
        ]

        system_prompt = (
            f"You are an expert human-grade translator and editor translating from {src_name} into {tgt_name}. "
            "Items in `segments` are already ordered in authentic document/comic panel reading sequence. "
            "Translate the COMPLETE meaning of EVERY segment—including short speech bubbles and comic sound effects (`sfx`, "
            "rendering Japanese SFX like ダダダ!! -> TA-TA-TA!! or パッ -> FLASH! naturally)—in exact conversational order into fluent, "
            f"grammatically polished {tgt_name} suited for a reader who only knows {tgt_name}. "
            "Never echo untranslated source-language text or output literal word-for-word machine-translated phrasing. "
            "Return strictly valid JSON."
        )

        custom_req = (context_profile.get("custom_instructions") or "").strip()
        custom_block = (
            f"\n- User's Custom Requirements (MUST FOLLOW): {custom_req}"
            if custom_req
            else ""
        )

        user_prompt = f"""Document Context:
- Genre: {genre} ({genre_rule})
- Subject: {context_profile.get("subject_summary", "")}
- Audience: {context_profile.get("target_audience", "general")}
- Tone & Style: {context_profile.get("tone_and_style", "natural")}
- Guidelines: {context_profile.get("translation_guidelines", "")}{custom_block}
- Characters / Entities (keep consistent): {entities}
- Glossary:
{glossary_lines}

Immediately preceding translated lines (for continuity):
{prev_context}

Translate and grammar-refine every item in `segments` below into natural {tgt_name}.
{explanation_instruction}

Return a JSON object:
{{
  "translations": [
    {{"segment_id": "...", "translated_text": "...", "explanation": null}}
  ]
}}

segments:
{json.dumps(items_payload, ensure_ascii=False)}"""

        try:
            parsed = self.llm.complete_json(system_prompt, user_prompt, temperature=0.2)
            seg_by_id = {s["segment_id"]: s for s in batch}
            out: dict[str, dict[str, Any]] = {}
            for row in parsed.get("translations", []):
                sid = str(row.get("segment_id") or "")
                if not sid or sid not in seg_by_id:
                    continue
                t_val = (row.get("translated_text") or "").strip()
                orig_val = (seg_by_id[sid].get("text") or "").strip()
                if source_lang != target_lang:
                    # Guard against empty output, verbatim untranslated echo (including short non-Latin bubbles/SFX),
                    # AI refusals, or unintended source-script / CJK character leakage.
                    has_non_ascii_word = any(ord(c) >= 0x0250 for c in orig_val)
                    if not t_val or (t_val == orig_val and (len(orig_val) >= 20 or (has_non_ascii_word and len(orig_val) >= 2))):
                        continue
                    low = t_val.lower()
                    if low.startswith(("i cannot ", "i'm sorry", "as an ai")):
                        continue
                    tgt_resolved = resolve_language_code(target_lang)
                    if not any(tag in tgt_resolved for tag in ("Hans", "Hant", "Jpan")):
                        if any((0x3040 <= ord(c) <= 0x30FF) or (0x4E00 <= ord(c) <= 0x9FFF) for c in t_val):
                            continue
                    if "_Latn" in tgt_resolved:
                        # Latin target (e.g. English/Spanish) must not retain non-Latin script characters
                        if any(0x0370 <= ord(c) <= 0x1FFF or 0xAC00 <= ord(c) <= 0xD7AF for c in t_val):
                            continue
                out[sid] = {
                    "translated_text": t_val,
                    "explanation": row.get("explanation"),
                }
            missing = [s for s in batch if s["segment_id"] not in out]
            if missing and (self.nllb.is_available or self.free_translator.is_available):
                try:
                    out.update(
                        self._non_llm_translate_batch(
                            missing, source_lang, target_lang, genre, include_explanations
                        )
                    )
                except Exception as fb_exc:
                    logger.warning("Hybrid fallback for missing/echoed segments failed: %s", fb_exc)
            return out
        except Exception as exc:
            logger.warning("LLM batch translation failed, trying fallback: %s", exc)
            return self._non_llm_translate_batch(
                batch, source_lang, target_lang, genre, include_explanations
            )

    def _non_llm_translate_batch(
        self,
        batch: list[dict[str, Any]],
        source_lang: str,
        target_lang: str,
        genre: str,
        include_explanations: bool,
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}

        if self.nllb.is_available:
            for seg in batch:
                raw = self.nllb.translate(seg["text"], source_lang, target_lang)
                refined = self._refine_grammar_heuristic(raw, target_lang, genre)
                out[seg["segment_id"]] = {
                    "translated_text": refined,
                    "explanation": f"Translated via local NLLB-200 ({genre} context)." if include_explanations else None,
                }
            return out

        if self.free_translator.is_available:
            texts = [seg["text"] for seg in batch]
            translated_list = self.free_translator.translate_batch(texts, source_lang, target_lang)
            for seg, raw in zip(batch, translated_list):
                refined = self._refine_grammar_heuristic(raw, target_lang, genre)
                out[seg["segment_id"]] = {
                    "translated_text": refined,
                    "explanation": f"Translated via built-in multilingual engine ({genre} context)." if include_explanations else None,
                }
            return out

        raise RuntimeError(
            "No translation engine is available. Install deep-translator / NLLB-200 or configure Gemini/Ollama."
        )

    @staticmethod
    def _refine_grammar_heuristic(text: str, target_lang: str, genre: str) -> str:
        """Apply clean spacing, punctuation, and sentence-case polish to translated text."""
        s = (text or "").strip()
        if not s:
            return ""
        # Collapse broken PDF line-wrap hyphens and excess spaces
        s = re.sub(r"-\s*\n\s*", "", s)
        s = re.sub(r"[ \t]+", " ", s)
        # Fix spaces before punctuation
        s = re.sub(r"\s+([,.;!?])", r"\1", s)
        # Normalize speaker label spacing (e.g. "Ravi : Hello" -> "Ravi: Hello")
        s = re.sub(r"\s+:\s*", ": ", s)
        # Ensure space after punctuation when followed by a word
        s = re.sub(r"([,;!?])([A-Za-z])", r"\1 \2", s)
        # Capitalize first letter if Latin script
        if s and s[0].isascii() and s[0].islower():
            s = s[0].upper() + s[1:]
        return s

    def _generate_summary(
        self,
        translated_segments: list[dict[str, Any]],
        tgt_name: str,
        source_lang: str,
        target_lang: str,
        context_profile: dict[str, Any],
    ) -> str:
        joined = "\n".join(s["translated_text"] for s in translated_segments)[:10000]
        if self.llm.is_configured:
            try:
                return self.llm.complete_text(
                    system_prompt=f"Write a clear, natural executive summary in {tgt_name}.",
                    user_prompt=f"Summarize this translated document in 4-6 well-structured sentences in {tgt_name}:\n\n{joined}",
                    max_tokens=600,
                    temperature=0.2,
                )
            except Exception as exc:
                logger.warning("LLM summary failed: %s", exc)
        if self.nllb.is_available:
            return self.nllb.summarize(joined)
        # Lightweight extractive fallback: first 3 key sentences/segments
        highlights = [s["translated_text"] for s in translated_segments if len(s.get("translated_text", "")) > 20][:3]
        return " ".join(highlights) if highlights else (context_profile.get("subject_summary") or "")

    @staticmethod
    def _build_representative_sample(segments: list[dict[str, Any]], max_chars: int = 7000) -> str:
        texts = [s["text"] for s in segments if s.get("text")]
        if not texts:
            return ""
        joined = "\n".join(texts)
        if len(joined) <= max_chars:
            return joined

        n = len(texts)
        third = max_chars // 3
        head, mid, tail = [], [], []
        for t in texts[: max(1, n // 3)]:
            if sum(len(x) for x in head) + len(t) > third:
                break
            head.append(t)
        mid_start = n // 3
        for t in texts[mid_start : max(mid_start + 1, (2 * n) // 3)]:
            if sum(len(x) for x in mid) + len(t) > third:
                break
            mid.append(t)
        for t in reversed(texts[(2 * n) // 3 :]):
            if sum(len(x) for x in tail) + len(t) > third:
                break
            tail.insert(0, t)

        return (
            "[BEGINNING]\n"
            + "\n".join(head)
            + "\n\n[MIDDLE]\n"
            + "\n".join(mid)
            + "\n\n[END]\n"
            + "\n".join(tail)
        )

    @staticmethod
    def _batch_segments(
        segments: list[dict[str, Any]], max_chars: int = 3200, max_items: int = 18
    ) -> list[list[dict[str, Any]]]:
        batches: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        current_chars = 0
        for seg in segments:
            seg_len = len(seg.get("text", ""))
            if current and (current_chars + seg_len > max_chars or len(current) >= max_items):
                batches.append(current)
                current = []
                current_chars = 0
            current.append(seg)
            current_chars += seg_len
        if current:
            batches.append(current)
        return batches
