"""Whole-document context analysis, glossary consistency, and grammar-refined translation pipeline."""
from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from app.core.config import settings
from app.services.cache_manager import compute_text_sha256, get_cache_manager
from app.services.languages import (
    detect_language,
    detect_language_from_hints,
    expected_script_matches,
    get_language_name,
    resolve_language_code,
)
from app.services.llm_client import LLMClient
from app.services.quality_evaluator import evaluate_translation_quality, find_flagged_segments
from app.services.translation_memory import PROMPT_VERSIONS, get_tm_store
from app.services.translator import FreeTranslatorFallback, TranslationService

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, str, str], None]

STYLE_GUIDELINES: dict[str, str] = {
    "natural": "Use natural, idiomatic, fluent phrasing suited for native readers without sounding stiff or literal.",
    "literal": "Stay structurally close to the source wording and clause order while preserving grammatical correctness.",
    "professional": "Maintain polished corporate and technical clarity with formal register and crisp terminology.",
    "academic": "Use scholarly precision, objective academic register, and preserve citations and domain definitions.",
    "conversational": "Use warm, everyday spoken dialogue cadence and relatable idiomatic phrasing.",
    "comic_localization": "Keep dialogue punchy, expressive, and compact for speech bubbles; adapt SFX vividly.",
    "business": "Use concise executive prose keeping KPIs, dates, monetary values, and action items exact.",
}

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
            if (
                self.llm.provider != "ollama"
                and getattr(self.llm, "has_local_qwen", False) is True
            ):
                return f"{self.llm.provider} ({self.llm.model}) + qwen ({settings.OLLAMA_MODEL})"
            return f"{self.llm.provider} ({self.llm.model})"
        if self.nllb.is_available:
            return "nllb-200"
        if self.free_translator.is_available:
            return "free-multilingual"
        return "none"

    @staticmethod
    def _is_qwen_strong_target(target_lang: str) -> bool:
        """
        Return True for scripts where local Qwen (e.g. qwen2.5:3b) produces reliable grammar
        (Latin/European, CJK, Cyrillic, Arabic); keep Indic scripts on Gemini/GoogleTranslator.
        """
        resolved = resolve_language_code(target_lang or "")
        if "_Latn" in resolved:
            return True
        return resolved in {
            "zho_Hans",
            "zho_Hant",
            "jpn_Jpan",
            "kor_Hang",
            "rus_Cyrl",
            "ukr_Cyrl",
            "bul_Cyrl",
            "srp_Cyrl",
            "ara_Arab",
            "pes_Arab",
        }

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
        cancel_cb: Callable[[], None] | None = None,
        user_id: str | None = None,
        doc_sha256: str | None = None,
        translation_style: str = "natural",
        telemetry_cb: Callable[[dict[str, Any]], None] | None = None,
        use_persistent_cache: bool = True,
    ) -> dict[str, Any]:
        def _notify(pct: int, status: str, step: str) -> None:
            if cancel_cb:
                cancel_cb()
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

        style_key = (translation_style or tone or "natural").strip().lower()
        if style_key not in STYLE_GUIDELINES:
            style_key = "natural"

        cache_mgr = get_cache_manager() if use_persistent_cache else None
        tm_store = get_tm_store() if use_persistent_cache else None
        doc_hash = doc_sha256 or compute_text_sha256(full_text[:20000])

        # Stage 1: Whole-document context analysis (check checkpoint -> Level 5 TerminologyCache -> LLM)
        existing_cp = checkpoint_data or {}
        context_profile: dict[str, Any] | None = existing_cp.get("context_profile")
        if not context_profile and cache_mgr is not None:
            term_key = cache_mgr.build_terminology_key(doc_hash, resolved_tgt, style_key)
            context_profile = cache_mgr.get(user_id, "terminology", term_key)

        if not context_profile:
            _notify(20, "analyzing", "Analyzing document context, genre, speakers, and terminology")
            context_profile = self._analyze_document_context(
                full_text=full_text,
                segments=segments,
                src_name=src_name,
                tgt_name=tgt_name,
                requested_genre=document_type,
                requested_tone=style_key if tone == "auto" else tone,
                requested_audience=audience,
                custom_instructions=custom_instructions,
            )
            if cache_mgr is not None:
                cache_mgr.set(
                    user_id,
                    "terminology",
                    cache_mgr.build_terminology_key(doc_hash, resolved_tgt, style_key),
                    context_profile,
                )

        # Merge user-approved domain glossary terms from Translation Memory
        context_profile["translation_style"] = style_key
        if tm_store is not None:
            user_glossary = tm_store.get_user_glossary(user_id, resolved_src, resolved_tgt)
            if user_glossary:
                merged_glossary = dict(context_profile.get("glossary") or {})
                merged_glossary.update(user_glossary)
                context_profile["glossary"] = merged_glossary

        # Stage 2: Translate segments with incremental checkpointing, cache + TM hits, and adaptive concurrency
        batch_meta: dict[str, Any] = {
            "total_batches": 0,
            "completed_batches": 0,
            "failed_batches": [],
            "cache_hits": 0,
            "tm_hits": 0,
            "prompt_version": PROMPT_VERSIONS["contextual_batch"]["version"],
        }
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
                            "failed_batches": batch_meta["failed_batches"],
                            "translated_by_id": {
                                sid: {
                                    "text": val.get("text", ""),
                                    "translated_text": val.get("translated_text", ""),
                                    "explanation": val.get("explanation"),
                                    "translation_status": val.get("translation_status", "completed"),
                                }
                                for sid, val in by_id.items()
                            },
                        }
                    )
                )
                if checkpoint_cb
                else None
            ),
            cancel_cb=cancel_cb,
            user_id=user_id,
            style_key=style_key,
            total_pages=page_count,
            cache_mgr=cache_mgr,
            tm_store=tm_store,
            telemetry_cb=telemetry_cb,
            batch_meta=batch_meta,
        )

        # Stage 2B: Selective grammar & terminology refinement ONLY on flagged problem segments
        refined_flagged = self._run_selective_refinement(
            translated_segments=translated_segments,
            source_lang=resolved_src,
            target_lang=resolved_tgt,
            src_name=src_name,
            tgt_name=tgt_name,
            context_profile=context_profile,
            cancel_cb=cancel_cb,
            progress_cb=_notify,
        )

        # Stage 2C: Objective Quality Audit
        quality_report = evaluate_translation_quality(
            segments=translated_segments,
            source_lang=resolved_src,
            target_lang=resolved_tgt,
            glossary=context_profile.get("glossary"),
        )
        quality_report["selective_refined_count"] = refined_flagged

        # Persist auto-discovered glossary terms back cleanly for user reuse
        if tm_store is not None and context_profile.get("glossary"):
            tm_store.upsert_glossary_terms(
                user_id=user_id,
                terms=context_profile.get("glossary") or {},
                source_lang=resolved_src,
                target_lang=resolved_tgt,
                domain=str(context_profile.get("genre") or "general"),
            )

        # Stage 3: Optional target-language summary (ONLY when summarize=True)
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

        conc_snap = (
            self.llm.concurrency.snapshot()
            if hasattr(self.llm, "concurrency")
            else {}
        )
        fb_events = list(getattr(self.llm, "fallback_events", []) or [])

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
            "quality_report": quality_report,
            "failed_batches": batch_meta["failed_batches"],
            "usage_stats": {
                **self.llm.usage.to_dict(),
                "translation_engine": self._active_engine_name(),
                "llm_refinement_applied": bool(context_profile.get("llm_used")),
                "segments_count": len(translated_segments),
                "ocr_pages": extracted.get("ocr_pages", []),
                "extraction_method": extracted.get("method", "unknown"),
                "pipeline_route": extracted.get("pipeline_route", "TEXT_PDF"),
                "warnings": list(extracted.get("warnings", [])) + list(quality_report.get("warnings", [])),
                "cache_hits": batch_meta["cache_hits"],
                "tm_hits": batch_meta["tm_hits"],
                "failed_batches_count": len(batch_meta["failed_batches"]),
                "selective_refined_count": refined_flagged,
                "prompt_version": batch_meta["prompt_version"],
                "adaptive_concurrency": conc_snap,
                "fallback_events": fb_events[:25],
                "quality_report": quality_report,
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
        cancel_cb: Callable[[], None] | None = None,
        user_id: str | None = None,
        style_key: str = "natural",
        total_pages: int = 1,
        cache_mgr: Any | None = None,
        tm_store: Any | None = None,
        telemetry_cb: Callable[[dict[str, Any]], None] | None = None,
        batch_meta: dict[str, Any] | None = None,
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
                    "translation_status": "completed",
                }
                for seg in segments
            ]

        translation_memory: dict[str, str] = {}
        explanation_memory: dict[str, str | None] = {}
        results_by_id: dict[str, dict[str, Any]] = {}
        meta = batch_meta if batch_meta is not None else {
            "total_batches": 0,
            "completed_batches": 0,
            "failed_batches": [],
            "cache_hits": 0,
            "tm_hits": 0,
        }

        if initial_results:
            seg_map = {s["segment_id"]: s for s in segments}
            for sid, seg_data in initial_results.items():
                # Only restore healthy completed segments; failed ones MUST be retried cleanly
                if seg_data.get("translation_status") == "failed":
                    continue
                base_seg = seg_map.get(sid, {})
                merged = {
                    **base_seg,
                    **seg_data,
                    "segment_id": sid,
                    "refinement_applied": bool(self.llm.is_configured),
                    "translation_status": "completed",
                }
                results_by_id[sid] = merged
                orig = (merged.get("text") or "").strip()
                t_val = (merged.get("translated_text") or "").strip()
                if orig and t_val:
                    translation_memory[orig] = t_val
                    explanation_memory[orig] = merged.get("explanation")

        # Multi-level persistent TranslationCache + User TM lookup for remaining uncached texts
        active_model = f"{getattr(self.llm, 'provider', 'none')}:{getattr(self.llm, 'model', 'none')}"
        unrestored_texts = list(
            {
                (s.get("text") or "").strip()
                for s in segments
                if s["segment_id"] not in results_by_id and (s.get("text") or "").strip()
            }
        )
        if cache_mgr is not None and unrestored_texts:
            cached_map = cache_mgr.get_many_translations(
                user_id=user_id,
                source_texts=unrestored_texts,
                source_lang=source_lang,
                target_lang=target_lang,
                style=style_key,
                model=active_model,
            )
            for orig, val in cached_map.items():
                t_txt = (val.get("translated_text") or "").strip()
                if t_txt:
                    translation_memory[orig] = t_txt
                    explanation_memory[orig] = val.get("explanation")
                    meta["cache_hits"] = int(meta.get("cache_hits", 0)) + 1

        if tm_store is not None and unrestored_texts:
            missing_for_tm = [t for t in unrestored_texts if t not in translation_memory]
            if missing_for_tm:
                tm_map = tm_store.lookup_batch(
                    user_id=user_id,
                    texts=missing_for_tm,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    style=style_key,
                )
                for orig, val in tm_map.items():
                    t_txt = (val.get("translated_text") or "").strip()
                    if t_txt:
                        translation_memory[orig] = t_txt
                        meta["tm_hits"] = int(meta.get("tm_hits", 0)) + 1

        # Scale batch size and worker concurrency dynamically by document size:
        # 500p target <= 3 min, 1000p target ~5 min within provider rate limits.
        is_local_ollama = self.llm.provider == "ollama"
        total_segs = len(segments)
        if is_local_ollama:
            batch_chars = min(1600, settings.LLM_BATCH_CHARS)
            batch_items = 8
            worker_count = 1
        elif not self.llm.is_configured:
            batch_chars = max(8500, settings.LLM_BATCH_CHARS)
            batch_items = 45
            worker_count = 2
        elif total_segs <= 400:
            batch_chars = max(8500, settings.LLM_BATCH_CHARS)
            batch_items = 40
            worker_count = max(4, min(6, int(getattr(settings, "LLM_CONCURRENCY", 6) or 6)))
        elif total_segs <= 3000:
            batch_chars = max(16000, settings.LLM_BATCH_CHARS)
            batch_items = 100
            worker_count = max(6, int(getattr(settings, "LLM_CONCURRENCY", 6) or 6))
        elif total_segs <= 10000:
            batch_chars = max(21000, settings.LLM_BATCH_CHARS)
            batch_items = 135
            worker_count = max(8, int(getattr(settings, "LLM_CONCURRENCY", 6) or 6))
        else:
            batch_chars = max(22000, settings.LLM_BATCH_CHARS)
            batch_items = 140
            worker_count = max(10, int(getattr(settings, "LLM_CONCURRENCY", 6) or 6))

        batches = self._batch_segments(segments, max_chars=batch_chars, max_items=batch_items)
        total_batches = max(1, len(batches))
        meta["total_batches"] = total_batches
        wave_size = worker_count
        use_dual_qwen = (
            not is_local_ollama
            and self.llm.is_configured
            and getattr(self.llm, "has_local_qwen", False) is True
            and self._is_qwen_strong_target(target_lang)
        )

        checkpoint_interval = max(1, total_batches // 25)
        last_notified_pct = -1
        previous_tail: list[str] = []

        prepared_tasks: list[tuple[int, list[dict[str, Any]], list[str]]] = []
        for b_idx, batch in enumerate(batches):
            if cancel_cb:
                cancel_cb()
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
                        "translation_status": "completed",
                    }
                else:
                    uncached.append(seg)
            if uncached:
                prev_tail_hint = (
                    [s["text"].strip() for s in batches[b_idx - 1][-2:] if s.get("text")]
                    if b_idx > 0
                    else list(previous_tail)
                )
                prepared_tasks.append((b_idx, uncached, prev_tail_hint))

        t_translate_start = time.perf_counter()

        def _emit_telemetry(done_batches: int, total_pending_batches: int) -> None:
            if not telemetry_cb:
                return
            elapsed = max(0.05, time.perf_counter() - t_translate_start)
            done_segs = len(results_by_id)
            frac = done_segs / max(1, total_segs)
            est_done_pages = min(total_pages, int(round(frac * total_pages)))
            pages_per_s = round(est_done_pages / elapsed, 2) if est_done_pages > 0 else 0.0
            remaining_p = max(0, total_pages - est_done_pages)
            eta_s = round(remaining_p / pages_per_s, 1) if pages_per_s > 0.01 else None
            conc_ctrl = getattr(self.llm, "concurrency", None)
            telemetry_cb(
                {
                    "stage": "translating",
                    "total_pages": total_pages,
                    "processed_pages": est_done_pages,
                    "remaining_pages": remaining_p,
                    "total_batches": total_pending_batches,
                    "completed_batches": done_batches,
                    "failed_batches": len(meta["failed_batches"]),
                    "active_workers": conc_ctrl.current_limit if conc_ctrl is not None else wave_size,
                    "pages_per_sec": pages_per_s,
                    "eta_seconds": eta_s,
                    "cache_hits": meta["cache_hits"],
                    "tm_hits": meta["tm_hits"],
                }
            )

        if not prepared_tasks:
            progress_cb(85, "translating", "All segments restored from cache & translation memory")
            _emit_telemetry(total_batches, total_batches)
            return [results_by_id[s["segment_id"]] for s in segments]

        newly_translated_pairs: list[tuple[str, str]] = []
        newly_translated_cache: list[tuple[str, dict[str, Any]]] = []

        def _exec_single_task(task: tuple[int, list[dict[str, Any]], list[str]], pref: str):
            if cancel_cb:
                cancel_cb()
            idx_val, segs_val, tail_val = task
            conc = getattr(self.llm, "concurrency", None)
            if conc is not None:
                conc.acquire(cancel_cb=cancel_cb)
            t_req0 = time.perf_counter()
            status_code = 200
            try:
                if self.llm.is_configured:
                    res_map = self._llm_translate_batch(
                        batch=segs_val,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        src_name=src_name,
                        tgt_name=tgt_name,
                        context_profile=context_profile,
                        previous_tail=tail_val,
                        include_explanations=include_explanations,
                        preferred_engine=pref,
                        qwen_eligible=use_dual_qwen,
                    )
                else:
                    res_map = self._non_llm_translate_batch(
                        batch=segs_val,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        genre=context_profile.get("genre", "general"),
                        include_explanations=include_explanations,
                    )
                return idx_val, segs_val, res_map, None
            except BaseException as exc:
                if exc.__class__.__name__ == "JobCancelledError":
                    raise
                msg = str(exc)
                if "429" in msg:
                    status_code = 429
                elif "503" in msg or "502" in msg or "500" in msg:
                    status_code = 503
                else:
                    status_code = 500
                return idx_val, segs_val, {}, msg
            finally:
                if conc is not None:
                    conc.release(latency_s=time.perf_counter() - t_req0, status_code=status_code)

        def _commit_task_result(
            b_idx: int,
            uncached: list[dict[str, Any]],
            translated_batch: dict[str, dict[str, Any]],
            batch_error: str | None = None,
        ) -> None:
            batch_tail: list[str] = []
            failed_seg_ids: list[str] = []
            for seg in uncached:
                sid = seg["segment_id"]
                item = translated_batch.get(sid)
                t_text = (item.get("translated_text") or "").strip() if isinstance(item, dict) else ""
                if not t_text:
                    # Honest partial failure isolation: mark failed instead of disguising source echo as translated
                    failed_seg_ids.append(sid)
                    results_by_id[sid] = {
                        **seg,
                        "translated_text": seg["text"],
                        "explanation": None,
                        "refinement_applied": False,
                        "translation_status": "failed",
                        "translation_error": batch_error or "Segment missing in provider response",
                    }
                    continue
                expl = item.get("explanation") if (include_explanations and isinstance(item, dict)) else None
                seg_key = seg["text"].strip()
                if len(seg_key) <= 500 and len(translation_memory) < 20_000:
                    translation_memory[seg_key] = t_text
                    explanation_memory[seg_key] = expl
                if seg_key:
                    newly_translated_pairs.append((seg_key, t_text))
                    newly_translated_cache.append((seg_key, {"translated_text": t_text, "explanation": expl}))
                results_by_id[sid] = {
                    **seg,
                    "translated_text": t_text,
                    "explanation": expl,
                    "refinement_applied": bool(self.llm.is_configured),
                    "translation_status": "completed",
                }
                batch_tail.append(f"{seg['text']} => {t_text}")
            if failed_seg_ids:
                meta["failed_batches"].append(
                    {
                        "batch_id": b_idx,
                        "segment_ids": failed_seg_ids,
                        "error": (batch_error or "Partial batch miss")[:240],
                    }
                )
            else:
                meta["completed_batches"] = int(meta.get("completed_batches", 0)) + 1
            if batch_tail:
                previous_tail[:] = batch_tail[-3:]

        total_pending = len(prepared_tasks)
        done_count = 0

        if wave_size == 1 or total_pending == 1:
            for task in prepared_tasks:
                b_i, u_segs, res_m, b_err = _exec_single_task(task, "primary")
                _commit_task_result(b_i, u_segs, res_m, b_err)
                done_count += 1
                pct = 25 + int((done_count / total_pending) * 60)
                if pct != last_notified_pct or done_count == total_pending:
                    last_notified_pct = pct
                    progress_cb(
                        min(85, pct),
                        "translating",
                        f"Translating & refining grammar (batch {done_count}/{total_pending})",
                    )
                    _emit_telemetry(done_count, total_pending)
                if checkpoint_cb and (done_count % checkpoint_interval == 0 or done_count == total_pending):
                    checkpoint_cb(results_by_id)
        else:
            import queue as py_queue
            import threading as py_threading

            first_task = prepared_tasks[0]
            b0, u0, res0, b0_err = _exec_single_task(first_task, "primary")
            _commit_task_result(b0, u0, res0, b0_err)
            done_count = 1
            progress_cb(
                25 + int((done_count / total_pending) * 60),
                "translating",
                f"Translating & refining grammar (batch 1/{total_pending})",
            )
            _emit_telemetry(done_count, total_pending)

            remaining = prepared_tasks[1:]
            if remaining:
                qwen_queue: py_queue.Queue = py_queue.Queue()
                cloud_queue: py_queue.Queue = py_queue.Queue()
                qwen_candidates = [
                    t for t in remaining
                    if len(t[1]) <= 12 and sum(len(s.get("text", "")) for s in t[1]) <= 2400
                ]
                qwen_picked_ids: set[int] = set()
                if use_dual_qwen and len(remaining) >= 3 and qwen_candidates:
                    pick = min(qwen_candidates, key=lambda t: sum(len(s.get("text", "")) for s in t[1]))
                    qwen_picked_ids.add(pick[0])
                    qwen_queue.put(pick)

                for t in remaining:
                    if t[0] not in qwen_picked_ids:
                        cloud_queue.put(t)

                state_lock = py_threading.Lock()
                ckpt_lock = py_threading.Lock()
                worker_error: list[BaseException] = []

                def _record_and_report(
                    b_i: int,
                    u_segs: list[dict[str, Any]],
                    res_m: dict[str, dict[str, Any]],
                    b_err: str | None = None,
                ) -> None:
                    nonlocal done_count, last_notified_pct
                    snapshot: dict[str, dict[str, Any]] | None = None
                    with state_lock:
                        _commit_task_result(b_i, u_segs, res_m, b_err)
                        done_count += 1
                        pct_now = 25 + int((done_count / total_pending) * 60)
                        should_notify = pct_now != last_notified_pct or done_count == total_pending
                        if should_notify:
                            last_notified_pct = pct_now
                        if (
                            checkpoint_cb is not None
                            and done_count < total_pending
                            and done_count % checkpoint_interval == 0
                        ):
                            snapshot = dict(results_by_id)
                    if should_notify:
                        progress_cb(
                            min(85, pct_now),
                            "translating",
                            f"Translating & refining grammar (batch {done_count}/{total_pending})",
                        )
                        _emit_telemetry(done_count, total_pending)
                    if snapshot is not None and checkpoint_cb:
                        with ckpt_lock:
                            checkpoint_cb(snapshot)

                def _cloud_worker() -> None:
                    while True:
                        if cancel_cb:
                            try:
                                cancel_cb()
                            except BaseException as exc:
                                with state_lock:
                                    worker_error.append(exc)
                                return
                        try:
                            task_item = cloud_queue.get_nowait()
                        except py_queue.Empty:
                            return
                        try:
                            b_i, u_segs, res_m, b_err = _exec_single_task(task_item, "primary")
                            _record_and_report(b_i, u_segs, res_m, b_err)
                        except BaseException as exc:
                            with state_lock:
                                worker_error.append(exc)
                            return

                def _qwen_worker() -> None:
                    while True:
                        try:
                            task_item = qwen_queue.get_nowait()
                        except py_queue.Empty:
                            return
                        try:
                            b_i, u_segs, res_m, b_err = _exec_single_task(task_item, "qwen")
                            if b_err and not res_m:
                                raise RuntimeError(b_err)
                            _record_and_report(b_i, u_segs, res_m, b_err)
                        except BaseException as q_exc:
                            if q_exc.__class__.__name__ == "JobCancelledError":
                                with state_lock:
                                    worker_error.append(q_exc)
                                return
                            logger.info("Async Qwen worker falling back to cloud (%s)", q_exc)
                            if hasattr(self.llm, "record_fallback"):
                                self.llm.record_fallback(
                                    f"ollama/{settings.OLLAMA_MODEL}",
                                    f"{self.llm.provider}/{self.llm.model}",
                                    str(q_exc),
                                    affected_batch=task_item[0],
                                )
                            try:
                                b_i, u_segs, res_m, b_err = _exec_single_task(task_item, "primary")
                                _record_and_report(b_i, u_segs, res_m, b_err)
                            except BaseException as exc:
                                with state_lock:
                                    worker_error.append(exc)
                                return

                threads: list[py_threading.Thread] = []
                n_cloud = min(wave_size, max(1, cloud_queue.qsize()))
                for _ in range(n_cloud):
                    th = py_threading.Thread(target=_cloud_worker, daemon=True)
                    th.start()
                    threads.append(th)
                if not qwen_queue.empty():
                    qth = py_threading.Thread(target=_qwen_worker, daemon=True)
                    qth.start()
                    threads.append(qth)

                for th in threads:
                    th.join()

                if worker_error:
                    raise worker_error[0]

                if checkpoint_cb:
                    checkpoint_cb(dict(results_by_id))

        # Flush newly translated segments into persistent user-isolated TranslationCache & TM
        if newly_translated_cache and cache_mgr is not None:
            cache_mgr.set_many_translations(
                user_id=user_id,
                entries=newly_translated_cache,
                source_lang=source_lang,
                target_lang=target_lang,
                style=style_key,
                model=active_model,
            )
        if newly_translated_pairs and tm_store is not None:
            tm_store.store_batch(
                user_id=user_id,
                pairs=newly_translated_pairs,
                source_lang=source_lang,
                target_lang=target_lang,
                style=style_key,
                model=active_model,
                approved=False,
            )

        return [results_by_id[s["segment_id"]] for s in segments]

    def _run_selective_refinement(
        self,
        translated_segments: list[dict[str, Any]],
        source_lang: str,
        target_lang: str,
        src_name: str,
        tgt_name: str,
        context_profile: dict[str, Any],
        cancel_cb: Callable[[], None] | None = None,
        progress_cb: Callable[[int, str, str], None] | None = None,
        max_flagged_to_refine: int = 45,
    ) -> int:
        """
        Stage B Selective Refinement: run targeted LLM grammar, script, and terminology
        repair ONLY on segments flagged by QA heuristics (zero cost on clean batches).
        """
        if not self.llm.is_configured or source_lang == target_lang:
            return 0
        flagged = find_flagged_segments(
            segments=translated_segments,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=context_profile.get("glossary"),
        )
        if not flagged:
            return 0

        targets = [
            s for s in flagged
            if any(
                not r.startswith("glossary:")
                for r in (s.get("_flag_reasons") or [])
            )
        ][:max_flagged_to_refine]
        if not targets:
            # Glossary drift alone without structural/script/echo errors does not warrant extra LLM round-trips
            return 0
        if progress_cb:
            progress_cb(
                86,
                "refining",
                f"Selective quality pass on {len(targets)} flagged segment(s)",
            )
        if cancel_cb:
            cancel_cb()

        by_id = {s["segment_id"]: s for s in translated_segments}
        glossary_lines = "\n".join(
            f"- {k} -> {v}" for k, v in list((context_profile.get("glossary") or {}).items())[:20]
        ) or "- None"

        sub_batches = self._batch_segments(targets, max_chars=9000, max_items=30)
        refined_count = 0

        def _refine_one(sub: list[dict[str, Any]]) -> int:
            if cancel_cb:
                cancel_cb()
            payload = [
                {
                    "segment_id": s["segment_id"],
                    "source": s.get("text", ""),
                    "draft": s.get("translated_text", ""),
                    "issues": s.get("_flag_reasons", []),
                }
                for s in sub
            ]
            sys_p = (
                f"You are a senior bilingual editor repairing translation defects from {src_name} into {tgt_name}. "
                "Fix ONLY the listed issues (untranslated text, wrong script, missing URL/placeholder tokens, or glossary drift) "
                "while keeping meaning complete and accurate. Return ONLY valid JSON."
            )
            usr_p = (
                f"Glossary:\n{glossary_lines}\n\n"
                'Return: {"translations": [{"segment_id": "...", "translated_text": "..."}]}\n\n'
                f"items:\n{json.dumps(payload, ensure_ascii=False)}"
            )
            try:
                parsed = self.llm.complete_json(sys_p, usr_p, max_tokens=2048, temperature=0.1)
                hits = 0
                for row in parsed.get("translations", []):
                    sid = str(row.get("segment_id") or "")
                    txt = (row.get("translated_text") or "").strip()
                    if sid in by_id and txt:
                        by_id[sid]["translated_text"] = txt
                        by_id[sid]["translation_status"] = "completed"
                        by_id[sid]["selective_refined"] = True
                        hits += 1
                return hits
            except Exception as exc:
                logger.debug("Selective Stage B refinement skipped for batch: %s", exc)
                return 0

        if len(sub_batches) <= 1:
            refined_count = sum(_refine_one(sub) for sub in sub_batches)
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(sub_batches))) as pool:
                refined_count = sum(pool.map(_refine_one, sub_batches))
        return refined_count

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
        preferred_engine: str = "primary",
        qwen_eligible: bool = False,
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
                **({"kind": s.get("kind")} if s.get("kind") == "sfx" else {}),
                "text": s["text"],
            }
            for s in batch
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

        expl_schema = ', "explanation": "..."' if include_explanations else ""
        style_key = str(context_profile.get("translation_style") or context_profile.get("tone_and_style") or "natural").strip().lower()
        style_rule = STYLE_GUIDELINES.get(style_key, STYLE_GUIDELINES["natural"])
        user_prompt = f"""Document Context:
- Genre: {genre} ({genre_rule})
- Subject: {context_profile.get("subject_summary", "")}
- Audience: {context_profile.get("target_audience", "general")}
- Tone & Style: {style_key} ({style_rule})
- Guidelines: {context_profile.get("translation_guidelines", "")}{custom_block}
- Characters / Entities (keep consistent): {entities}
- Glossary:
{glossary_lines}

Immediately preceding translated lines (for continuity):
{prev_context}

Translate and grammar-refine every item in `segments` below into natural {tgt_name}.
{explanation_instruction}

Return a compact JSON object (omit null explanation fields unless requested):
{{
  "translations": [
    {{"segment_id": "...", "translated_text": "..."{expl_schema}}}
  ]
}}

segments:
{json.dumps(items_payload, ensure_ascii=False)}"""

        try:
            parsed: dict[str, Any]
            if preferred_engine == "qwen" and callable(getattr(self.llm, "complete_json_via_qwen", None)):
                try:
                    parsed = self.llm.complete_json_via_qwen(
                        system_prompt, user_prompt, max_tokens=2048, temperature=0.2
                    )
                except Exception as q_exc:
                    logger.info("Qwen split worker fallback to primary LLM: %s", q_exc)
                    parsed = self.llm.complete_json(
                        system_prompt,
                        user_prompt,
                        max_tokens=8192 if self.llm.provider == "gemini" else 2048,
                        temperature=0.2,
                    )
            elif (
                self.llm.provider == "gemini"
                and getattr(self.llm, "gemini_ready", True) is False
                and qwen_eligible
                and callable(getattr(self.llm, "complete_json_via_qwen", None))
                and len(batch) <= 12
            ):
                parsed = self.llm.complete_json_via_qwen(
                    system_prompt, user_prompt, max_tokens=2048, temperature=0.2
                )
            else:
                if self.llm.provider == "gemini":
                    parsed = self.llm.complete_json(
                        system_prompt, user_prompt, max_tokens=8192, temperature=0.2
                    )
                else:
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
                    # AI refusals, or unintended source-script / CJK / wrong-script leakage.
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
            if (
                qwen_eligible
                and preferred_engine == "primary"
                and callable(getattr(self.llm, "complete_json_via_qwen", None))
            ):
                try:
                    out_q: dict[str, dict[str, Any]] = {}
                    for sub in self._batch_segments(batch, max_chars=1800, max_items=8):
                        sub_payload = [
                            {
                                "segment_id": s["segment_id"],
                                "page": s.get("page_number", 1),
                                "order": i + 1,
                                "kind": s.get("kind", "paragraph"),
                                "text": s["text"],
                            }
                            for i, s in enumerate(sub)
                        ]
                        sub_prompt = user_prompt[: user_prompt.find("segments:\n") + len("segments:\n")] + json.dumps(sub_payload, ensure_ascii=False)
                        q_parsed = self.llm.complete_json_via_qwen(
                            system_prompt, sub_prompt, max_tokens=2048, temperature=0.2
                        )
                        for row in q_parsed.get("translations", []):
                            sid = str(row.get("segment_id") or "")
                            t_val = (row.get("translated_text") or "").strip()
                            if sid and t_val:
                                out_q[sid] = {"translated_text": t_val, "explanation": row.get("explanation")}
                    rem = [s for s in batch if s["segment_id"] not in out_q]
                    if rem:
                        out_q.update(
                            self._non_llm_translate_batch(
                                rem, source_lang, target_lang, genre, include_explanations
                            )
                        )
                    if out_q:
                        return out_q
                except Exception as q_fb_exc:
                    logger.info("Qwen failover unavailable (%s); using zero-key fallback.", q_fb_exc)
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
        """Group segments cleanly into bounded batches while preferring section/heading boundaries."""
        batches: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        current_chars = 0
        boundary_floor = int(max_chars * 0.65)
        for seg in segments:
            seg_len = len(seg.get("text", ""))
            hit_heading_boundary = bool(seg.get("is_heading")) and current_chars >= boundary_floor
            if current and (
                current_chars + seg_len > max_chars
                or len(current) >= max_items
                or hit_heading_boundary
            ):
                batches.append(current)
                current = []
                current_chars = 0
            current.append(seg)
            current_chars += seg_len
        if current:
            batches.append(current)
        return batches
