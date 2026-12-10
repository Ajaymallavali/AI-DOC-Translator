"""Autonomous, crash-proof AI Agent Engine for convenient document translation & summarization."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from app.services.languages import (
    detect_language,
    expected_script_matches,
    get_language_name,
    resolve_language_code,
)
from app.services.llm_client import LLMClient
from app.services.translator import FreeTranslatorFallback, TranslationService

logger = logging.getLogger(__name__)

VALID_SUMMARY_STYLES = {
    "executive": "a crisp executive brief highlighting purpose, main findings, and conclusions",
    "bullets": "concise scannable bullet-point key takeaways",
    "study_notes": "structured study notes with key concepts, definitions, and takeaways",
    "action_items": "decisions, next steps, deadlines, and actionable responsibilities",
    "eli5": "clear, plain-language explanation easy for anyone to understand without jargon",
}


@dataclass
class AgentStep:
    step: str
    status: str
    engine: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "step": self.step,
            "status": self.status,
            "engine": self.engine,
            "detail": self.detail,
        }


@dataclass
class AgentExecutionPlan:
    action: str  # "translate_and_summarize" | "summarize_only" | "translate_only"
    source_lang: str
    target_lang: str
    summary_style: str
    document_type: str
    tone: str
    include_explanations: bool
    custom_instructions: str | None = None
    trace: list[AgentStep] = field(default_factory=list)


class DocumentAIAgent:
    """
    Crash-proof AI Agent Engine that plans user intent, chunks long documents safely,
    translates/summarizes with automatic multi-tier fallback, and validates output quality.
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        nllb_translator: TranslationService | None = None,
        free_translator: FreeTranslatorFallback | None = None,
    ) -> None:
        self.llm = llm_client or LLMClient()
        self.nllb = nllb_translator or TranslationService()
        self.free_translator = free_translator or FreeTranslatorFallback()

    def build_plan(
        self,
        extracted: dict[str, Any],
        requested_action: str = "auto",
        source_lang: str = "auto",
        target_lang: str = "eng_Latn",
        summary_style: str = "executive",
        document_type: str = "auto",
        tone: str = "auto",
        include_explanations: bool = False,
        goal: str | None = None,
        custom_instructions: str | None = None,
    ) -> AgentExecutionPlan:
        """
        Inspect document metadata + natural-language goal to choose the safest,
        most convenient execution plan without failing on ambiguous inputs.
        """
        full_text = (extracted.get("text") or "").strip()
        segments = list(extracted.get("segments") or [])
        pages = int(extracted.get("pages") or 1)

        resolved_src = resolve_language_code(source_lang)
        if resolved_src == "auto":
            resolved_src = detect_language(full_text)

        resolved_tgt = resolve_language_code(target_lang or "eng_Latn")
        clean_goal = (goal or "").strip()
        clean_custom = (custom_instructions or "").strip()

        # Infer style/action from natural-language goal when requested_action is "auto"
        inferred_action = (requested_action or "auto").strip().lower()
        inferred_style = (summary_style or "executive").strip().lower()
        if inferred_style not in VALID_SUMMARY_STYLES:
            inferred_style = "executive"

        goal_low = clean_goal.lower()
        if clean_goal:
            if "bullet" in goal_low or "takeaway" in goal_low or "key point" in goal_low:
                inferred_style = "bullets"
            elif "study" in goal_low or "notes" in goal_low or "revision" in goal_low:
                inferred_style = "study_notes"
            elif "action" in goal_low or "todo" in goal_low or "task" in goal_low or "deadline" in goal_low:
                inferred_style = "action_items"
            elif "simple" in goal_low or "easy" in goal_low or "eli5" in goal_low or "explain" in goal_low:
                inferred_style = "eli5"

            # Infer target language if user explicitly wrote "in <language>" / "to <language>" and kept default
            lang_match = re.search(
                r"\b(?:into|to|in)\s+([A-Za-z][A-Za-z\-]{2,24})\b",
                clean_goal,
                re.IGNORECASE,
            )
            if lang_match and not target_lang:
                candidate = resolve_language_code(lang_match.group(1))
                if candidate != lang_match.group(1) or len(lang_match.group(1)) > 3:
                    resolved_tgt = candidate

        if inferred_action == "auto":
            wants_translate = any(k in goal_low for k in ("translate", "convert", "full doc", "book", "comic", "pdf"))
            wants_summarize = any(k in goal_low for k in ("summar", "brief", "bullet", "takeaway", "key point", "explain", "notes", "action"))
            if wants_summarize and not wants_translate:
                inferred_action = "summarize_only"
            elif wants_translate and not wants_summarize:
                inferred_action = "translate_only"
            else:
                inferred_action = "translate_and_summarize"

        if inferred_action not in {"translate_and_summarize", "summarize_only", "translate_only"}:
            inferred_action = "translate_and_summarize"

        combined_instructions = "\n".join(x for x in (clean_custom, clean_goal) if x).strip() or None
        strategy = "hierarchical map-reduce" if len(full_text) > 5500 else "single-pass deep context"

        plan = AgentExecutionPlan(
            action=inferred_action,
            source_lang=resolved_src,
            target_lang=resolved_tgt,
            summary_style=inferred_style,
            document_type=document_type or "auto",
            tone=tone or "auto",
            include_explanations=include_explanations,
            custom_instructions=combined_instructions,
        )
        plan.trace.append(
            AgentStep(
                step="plan",
                status="completed",
                engine="agent_planner",
                detail=(
                    f"Action='{inferred_action}', {get_language_name(resolved_src)} -> "
                    f"{get_language_name(resolved_tgt)}, style='{inferred_style}', "
                    f"{pages} page(s), {len(segments)} segment(s), strategy='{strategy}'."
                ),
            )
        )
        return plan

    def summarize_document(
        self,
        extracted: dict[str, Any],
        source_lang: str = "auto",
        target_lang: str = "eng_Latn",
        summary_style: str = "executive",
        goal: str | None = None,
        custom_instructions: str | None = None,
        pre_translated_segments: list[dict[str, Any]] | None = None,
        progress_cb: Callable[[int, str], None] | None = None,
        max_chunks: int | None = None,
    ) -> dict[str, Any]:
        """
        Produce a structured, target-language summary safely using Map-Reduce +
        automatic LLM -> NLLB/FreeTranslator -> Extractive heuristic fallbacks.
        Never raises on LLM/network failures as long as readable text exists.
        """
        trace: list[AgentStep] = []
        segments = pre_translated_segments if pre_translated_segments is not None else list(extracted.get("segments") or [])
        full_text = (
            "\n".join((s.get("translated_text") or s.get("text") or "") for s in segments).strip()
            or (extracted.get("text") or "").strip()
        )
        if not full_text:
            raise ValueError("Document contains no readable text to summarize.")

        text_field = "translated_text" if pre_translated_segments is not None else "text"
        resolved_src = resolve_language_code(source_lang)
        if resolved_src == "auto":
            resolved_src = detect_language(full_text)
        resolved_tgt = resolve_language_code(target_lang or resolved_src)
        tgt_name = get_language_name(resolved_tgt)

        style_key = summary_style if summary_style in VALID_SUMMARY_STYLES else "executive"
        style_desc = VALID_SUMMARY_STYLES[style_key]
        extra_goal = "\n".join(x for x in ((custom_instructions or "").strip(), (goal or "").strip()) if x)

        # Build bounded chunks so large books/reports (up to 1,500 pages) never overflow token limits
        target_chunks = max_chunks if max_chunks is not None else (10 if len(segments) > 100 or len(full_text) > 50_000 else 8)
        chunks = self._chunk_segments_for_summary(segments, text_field=text_field, max_chars=4200, max_chunks=target_chunks)
        if not chunks:
            chunks = [full_text[:4200]]

        used_llm = False
        summary_obj: dict[str, Any] | None = None

        if self.llm.is_configured:
            try:
                if progress_cb:
                    progress_cb(35, f"AI Agent synthesizing {len(chunks)} section(s) in {tgt_name}")
                chunk_notes: list[str] = []
                if len(chunks) == 1:
                    chunk_notes = [chunks[0]]
                else:
                    for idx, chunk in enumerate(chunks, start=1):
                        if progress_cb:
                            progress_cb(35 + int((idx / len(chunks)) * 35), f"Reading section {idx}/{len(chunks)}")
                        note = self._map_chunk_with_llm(chunk, idx, len(chunks), tgt_name, extra_goal)
                        if note:
                            chunk_notes.append(note)

                combined_notes = "\n\n".join(chunk_notes) if chunk_notes else chunks[0]
                if progress_cb:
                    progress_cb(80, f"Composing final {style_key} summary in {tgt_name}")
                summary_obj = self._reduce_summary_with_llm(
                    combined_notes=combined_notes,
                    tgt_name=tgt_name,
                    style_key=style_key,
                    style_desc=style_desc,
                    extra_goal=extra_goal,
                )
                used_llm = True
                trace.append(
                    AgentStep(
                        step="summarize",
                        status="completed",
                        engine=f"llm:{self.llm.provider}",
                        detail=f"Synthesized {len(chunks)} chunk(s) into structured '{style_key}' output.",
                    )
                )
            except Exception as exc:
                logger.warning("Agent LLM summarization failed, degrading gracefully: %s", exc)
                trace.append(
                    AgentStep(
                        step="summarize",
                        status="degraded",
                        engine=f"llm:{self.llm.provider}",
                        detail=f"LLM unavailable/failed ({exc}); switched to fail-safe extractive summarizer.",
                    )
                )

        if summary_obj is None:
            if progress_cb:
                progress_cb(65, "Running fail-safe extractive summarization & translation")
            summary_obj = self._extractive_structured_summary(
                full_text=full_text,
                segments=segments,
                text_field=text_field,
                source_lang=resolved_src if pre_translated_segments is None else resolved_tgt,
                target_lang=resolved_tgt,
                tgt_name=tgt_name,
                style_key=style_key,
                goal=extra_goal,
                trace=trace,
            )

        # Self-verification / repair pass
        summary_obj = self._verify_and_polish_summary(
            summary_obj=summary_obj,
            target_lang=resolved_tgt,
            tgt_name=tgt_name,
            trace=trace,
        )
        summary_obj["llm_used"] = used_llm
        summary_obj["style"] = style_key
        summary_obj["source_language"] = resolved_src
        summary_obj["target_language"] = resolved_tgt
        summary_obj["target_language_name"] = tgt_name
        summary_obj["formatted_text"] = self.format_summary_markdown(summary_obj)
        summary_obj["trace"] = [s.to_dict() for s in trace]
        return summary_obj

    def _map_chunk_with_llm(
        self, chunk: str, idx: int, total: int, tgt_name: str, extra_goal: str
    ) -> str:
        goal_line = f"\nFocus requirement: {extra_goal}" if extra_goal else ""
        prompt = (
            f"Extract the core facts, events, arguments, decisions, and named entities from section {idx}/{total}. "
            f"Write 3-5 concise bullet points in {tgt_name}.{goal_line}\n\n"
            f"Section text:\n\"\"\"\n{chunk}\n\"\"\""
        )
        return self.llm.complete_text(
            system_prompt=f"You are an accurate document analysis agent. Respond concisely in {tgt_name}.",
            user_prompt=prompt,
            max_tokens=450,
            temperature=0.15,
        ).strip()

    def _reduce_summary_with_llm(
        self,
        combined_notes: str,
        tgt_name: str,
        style_key: str,
        style_desc: str,
        extra_goal: str,
    ) -> dict[str, Any]:
        goal_block = f"\nUser's specific request / question: {extra_goal}" if extra_goal else ""
        system_prompt = (
            f"You are an expert executive document analyst writing exclusively in fluent {tgt_name}. "
            "Synthesize the document cleanly and return strictly valid JSON."
        )
        user_prompt = f"""Produce {style_desc} in {tgt_name}.{goal_block}

Return a JSON object with these exact keys:
- "headline": 1 clear title/headline summarizing the whole document in {tgt_name}
- "executive_summary": 3-5 well-structured sentences summarizing the document in {tgt_name}
- "key_points": list of 3-7 concise takeaway strings in {tgt_name}
- "action_items": list of 0-5 concrete next steps, recommendations, or decisions in {tgt_name}
- "entities": list of up to 10 key people, organizations, products, or topics mentioned
- "answer": direct answer in {tgt_name} if the user asked a specific question or custom goal, otherwise null

Document content / notes:
\"\"\"
{combined_notes[:8000]}
\"\"\""""
        parsed = self.llm.complete_json(system_prompt, user_prompt, max_tokens=1100, temperature=0.2)
        if not parsed or not (parsed.get("executive_summary") or parsed.get("key_points")):
            raise ValueError("LLM summary JSON was empty.")
        return {
            "headline": str(parsed.get("headline") or "").strip(),
            "executive_summary": str(parsed.get("executive_summary") or "").strip(),
            "key_points": [str(x).strip() for x in (parsed.get("key_points") or []) if str(x).strip()][:8],
            "action_items": [str(x).strip() for x in (parsed.get("action_items") or []) if str(x).strip()][:6],
            "entities": [str(x).strip() for x in (parsed.get("entities") or []) if str(x).strip()][:10],
            "answer": str(parsed.get("answer")).strip() if parsed.get("answer") else None,
        }

    def _extractive_structured_summary(
        self,
        full_text: str,
        segments: list[dict[str, Any]],
        text_field: str,
        source_lang: str,
        target_lang: str,
        tgt_name: str,
        style_key: str,
        goal: str,
        trace: list[AgentStep],
    ) -> dict[str, Any]:
        """Deterministic zero-key extractive summarizer + safe translator fallback."""
        candidates = [
            re.sub(r"\s+", " ", str(s.get(text_field) or "")).strip()
            for s in segments
            if len(str(s.get(text_field) or "").strip()) >= 18
        ]
        if not candidates:
            candidates = [
                line.strip()
                for line in re.split(r"(?<=[.!?।])\s+|\n+", full_text)
                if len(line.strip()) >= 15
            ] or [full_text[:300]]

        # Deduplicate while picking representative beginning, middle, and ending lines
        seen: set[str] = set()
        unique_lines: list[str] = []
        for c in candidates:
            norm = c.lower()
            if norm not in seen:
                seen.add(norm)
                unique_lines.append(c)

        if len(unique_lines) <= 5:
            picked = unique_lines
        else:
            indices = sorted({0, 1, len(unique_lines) // 3, (2 * len(unique_lines)) // 3, len(unique_lines) - 1})
            picked = [unique_lines[i] for i in indices]

        # Extract candidate proper-noun entities (deterministic)
        entity_hits = re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?\b", full_text[:6000])
        entities: list[str] = []
        for ent in entity_hits:
            if ent not in entities and len(entities) < 8:
                entities.append(ent)

        # Translate picked lines into target_lang if needed & offline engine available
        translated_picked = self._safe_translate_lines(picked, source_lang, target_lang, trace)

        headline = translated_picked[0][:140] if translated_picked else f"Summary ({tgt_name})"
        exec_summary = " ".join(translated_picked[:3])
        key_points = translated_picked[:6]

        action_candidates = [
            line for line in unique_lines
            if any(w in line.lower() for w in ("must", "should", "need to", "deadline", "submit", "action", "complete", "review"))
        ][:4]
        translated_actions = (
            self._safe_translate_lines(action_candidates, source_lang, target_lang, trace)
            if action_candidates
            else []
        )

        answer = None
        if goal:
            answer = f"Processed in fail-safe mode ({style_key}): {exec_summary[:320]}"

        trace.append(
            AgentStep(
                step="extractive_summary",
                status="completed",
                engine="heuristic_extractive",
                detail=f"Selected {len(key_points)} key points from {len(unique_lines)} unique segments.",
            )
        )
        return {
            "headline": headline,
            "executive_summary": exec_summary,
            "key_points": key_points,
            "action_items": translated_actions,
            "entities": entities,
            "answer": answer,
        }

    def _safe_translate_lines(
        self,
        lines: list[str],
        source_lang: str,
        target_lang: str,
        trace: list[AgentStep],
    ) -> list[str]:
        if not lines or source_lang == target_lang:
            return lines
        try:
            if self.nllb.is_available:
                out = [self.nllb.translate(line, source_lang, target_lang) for line in lines]
                trace.append(AgentStep("translate_summary", "completed", "nllb", f"Translated {len(out)} summary lines."))
                return out
            if self.free_translator.is_available:
                out = self.free_translator.translate_batch(lines, source_lang, target_lang)
                trace.append(
                    AgentStep("translate_summary", "completed", "free_translator", f"Translated {len(out)} summary lines.")
                )
                return out
        except Exception as exc:
            logger.warning("Agent summary line translation fallback failed cleanly: %s", exc)
            trace.append(
                AgentStep("translate_summary", "degraded", "fallback", f"Kept source summary text ({exc}).")
            )
        return lines

    def _verify_and_polish_summary(
        self,
        summary_obj: dict[str, Any],
        target_lang: str,
        tgt_name: str,
        trace: list[AgentStep],
    ) -> dict[str, Any]:
        """Self-verification critic: ensures non-empty summary & checks script coherence."""
        exec_text = (summary_obj.get("executive_summary") or "").strip()
        key_points = [k for k in (summary_obj.get("key_points") or []) if k]
        if not exec_text and key_points:
            exec_text = " ".join(key_points[:3])
        if not key_points and exec_text:
            key_points = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", exec_text) if len(s.strip()) > 10][:5]
        headline = (summary_obj.get("headline") or "").strip() or (key_points[0][:100] if key_points else f"Summary ({tgt_name})")

        # Detect cross-script CJK leakage in non-CJK targets
        tgt_resolved = resolve_language_code(target_lang)
        if not any(tag in tgt_resolved for tag in ("Hans", "Hant", "Jpan")):
            if any(0x4E00 <= ord(c) <= 0x9FFF for c in exec_text):
                trace.append(
                    AgentStep(
                        step="verify",
                        status="warning",
                        engine="quality_critic",
                        detail="Detected unexpected CJK characters in non-CJK summary output.",
                    )
                )

        script_ok = expected_script_matches(exec_text or headline, target_lang)
        trace.append(
            AgentStep(
                step="verify",
                status="completed" if script_ok else "warning",
                engine="quality_critic",
                detail=(
                    f"Verified summary structure ({len(key_points)} key points, "
                    f"script_match={'ok' if script_ok else 'mixed/fallback'})."
                ),
            )
        )

        return {
            **summary_obj,
            "headline": headline,
            "executive_summary": exec_text,
            "key_points": key_points,
        }

    @staticmethod
    def _chunk_segments_for_summary(
        segments: list[dict[str, Any]],
        text_field: str = "text",
        max_chars: int = 4200,
        max_chunks: int = 8,
    ) -> list[str]:
        texts = [str(s.get(text_field) or s.get("text") or "").strip() for s in segments]
        texts = [t for t in texts if t]
        if not texts:
            return []

        chunks: list[str] = []
        buf: list[str] = []
        buf_len = 0
        for t in texts:
            if buf and buf_len + len(t) > max_chars:
                chunks.append("\n".join(buf))
                buf = []
                buf_len = 0
            buf.append(t)
            buf_len += len(t) + 1
        if buf:
            chunks.append("\n".join(buf))

        if len(chunks) <= max_chunks:
            return chunks

        # Evenly sample across entire document so beginning, middle, and conclusion are all covered
        step = len(chunks) / max_chunks
        return [chunks[min(len(chunks) - 1, int(i * step))] for i in range(max_chunks)]

    @staticmethod
    def format_summary_markdown(summary_obj: dict[str, Any]) -> str:
        """Render a clean human-readable summary string suitable for UI display and TXT download."""
        lines: list[str] = []
        headline = summary_obj.get("headline")
        if headline:
            lines.append(headline)
            lines.append("=" * min(60, max(12, len(headline))))
            lines.append("")
        if summary_obj.get("executive_summary"):
            lines.append(summary_obj["executive_summary"])
            lines.append("")
        if summary_obj.get("key_points"):
            lines.append("Key Takeaways:")
            for pt in summary_obj["key_points"]:
                lines.append(f"- {pt}")
            lines.append("")
        if summary_obj.get("action_items"):
            lines.append("Action Items:")
            for act in summary_obj["action_items"]:
                lines.append(f"- {act}")
            lines.append("")
        if summary_obj.get("answer"):
            lines.append("Agent Answer:")
            lines.append(str(summary_obj["answer"]))
            lines.append("")
        if summary_obj.get("entities"):
            lines.append("Key Entities / Terms: " + ", ".join(summary_obj["entities"]))
        return "\n".join(lines).strip()

    @staticmethod
    def _resolve_chat_target_lang(question: str, target_lang: str) -> str:
        resolved = resolve_language_code(target_lang or "auto")
        if resolved != "auto":
            return resolved

        clean_q = (question or "").strip()
        lang_match = re.search(
            r"\b(?:in|into|to)\s+([A-Za-z][A-Za-z\-]{2,24})\b",
            clean_q,
            re.IGNORECASE,
        )
        if lang_match:
            candidate_raw = lang_match.group(1)
            candidate_code = resolve_language_code(candidate_raw)
            if candidate_code != candidate_raw:
                return candidate_code

        has_non_ascii = any(ord(ch) >= 0x0250 for ch in clean_q)
        if has_non_ascii or len(clean_q) >= 35:
            return detect_language(clean_q)
        return "eng_Latn"

    _CHAT_GENERIC_WORDS = {
        "a", "an", "the", "this", "that", "these", "those", "my", "our", "your", "of", "in",
        "on", "at", "to", "for", "from", "with", "about", "into", "by", "and", "or", "is",
        "are", "was", "were", "what", "which", "who", "how", "why", "when", "where",
        "please", "can", "you", "could", "would", "tell", "me", "give", "show", "make",
        "need", "requirement", "requirements", "question", "questions", "answer", "output",
        "summarize", "summarise", "summary", "sumarize", "sumarise", "overview", "brief",
        "tldr", "gist", "main", "idea", "key", "point", "points", "takeaway", "takeaways",
        "highlight", "highlights", "simple", "easy", "terms", "plain", "clearly", "understandable",
        "doc", "document", "pdf", "docx", "file", "book", "comic", "manga", "story", "previous",
        "earlier", "last", "translated", "translation", "whole", "entire", "full", "all",
        "explain", "notes", "bullets", "bullet", "list",
    }

    @classmethod
    def _extract_topic_tokens(cls, question: str) -> list[str]:
        tokens = [
            w.lower()
            for w in re.findall(r"[\w\u0900-\u0D7F]+", question or "")
            if len(w) >= 3
        ]
        # Exclude language name after "in <lang>" / "to <lang>" when checking topic focus
        q_stripped = re.sub(r"\b(?:in|into|to)\s+[A-Za-z][A-Za-z\-]{2,24}\b", " ", question or "", flags=re.IGNORECASE)
        stripped_tokens = {
            w.lower()
            for w in re.findall(r"[\w\u0900-\u0D7F]+", q_stripped)
            if len(w) >= 3
        }
        return [t for t in tokens if t in stripped_tokens and t not in cls._CHAT_GENERIC_WORDS]

    @classmethod
    def _is_whole_doc_summary_request(cls, question: str) -> bool:
        q_low = (question or "").lower().strip()
        if not q_low:
            return False
        if re.search(r"\b(?:page|pg\.?|p\.?)\s*\d+\b", q_low):
            return False
        summary_patterns = (
            r"\bsumm?ar(?:y|ize|ise|izing|ising)\b",
            r"\bsum[ae]ri[sz]e\b",
            r"\boverview\b",
            r"\btl;?dr\b",
            r"\bgist\b",
            r"\bmain\s+(?:idea|point|points|story|plot|theme)\b",
            r"\bkey\s+(?:points?|takeaways?|highlights?|facts?)\b",
            r"\bwhat\s+is\s+(?:this|the)\s+(?:doc|document|pdf|file|book|manga|comic|story|chapter|paper|resume)\s+(?:about|covering)\b",
            r"\bwhat\s+does\s+(?:this|the)\s+(?:doc|document|pdf|file|book|manga|comic|story|paper|resume)\s+(?:say|contain|cover|talk\s+about)\b",
            r"\bexplain\s+(?:this|the)\s+(?:whole\s+|entire\s+|previous\s+)?(?:doc|document|pdf|file|book|manga|comic|story)\b",
            r"\b(?:storyline|plot|synopsis|recap|brief)\b",
            r"सारांश|संक्षेप|సారాంశం|சுருக்கம்|resumen|résumé|zusammenfassung",
        )
        if not any(re.search(pat, q_low) for pat in summary_patterns):
            return False
        # Only treat as generic whole-doc summary when the user is NOT asking about a specific topic/requirement
        return len(cls._extract_topic_tokens(question)) == 0

    @staticmethod
    def _infer_chat_summary_style(question: str) -> str:
        q_low = (question or "").lower()
        if any(k in q_low for k in ("bullet", "takeaway", "key point", "list")):
            return "bullets"
        if any(k in q_low for k in ("simple", "easy", "eli5", "beginner", "plain")):
            return "eli5"
        if any(k in q_low for k in ("action", "todo", "task", "next step", "deadline")):
            return "action_items"
        if any(k in q_low for k in ("study", "notes", "revision", "exam")):
            return "study_notes"
        return "executive"

    @staticmethod
    def _build_doc_overview_block(
        filename: str | None,
        pages: int,
        context_profile: dict[str, Any] | None,
        analysis_summary: dict[str, Any] | None,
        warnings: list[str] | None,
        translation_meta: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        meta_parts: list[str] = []
        if filename:
            meta_parts.append(f"Document: {filename} ({pages} page(s))")
        tm = translation_meta or {}
        if tm.get("status") == "completed":
            src_lbl = tm.get("source_lang_name") or tm.get("source_lang") or ""
            tgt_lbl = tm.get("target_lang_name") or tm.get("target_lang") or ""
            if src_lbl or tgt_lbl:
                meta_parts.append(f"Translation Status: Completed ({src_lbl} -> {tgt_lbl})")
        cp = context_profile or {}
        an = analysis_summary or {}
        genre = cp.get("genre") or an.get("recommended_genre")
        if genre:
            meta_parts.append(f"Genre: {genre}")
        subj = cp.get("subject_summary") or an.get("subject_summary")
        if subj:
            meta_parts.append(f"Document Overview: {subj}")
        entities = cp.get("characters_and_entities") or an.get("characters_and_entities") or []
        if entities:
            meta_parts.append("Key Names / Entities: " + ", ".join(str(e) for e in entities[:12]))
        glossary = cp.get("glossary") or an.get("glossary_preview") or {}
        if isinstance(glossary, dict) and glossary:
            terms = [f"{k} = {v}" for k, v in list(glossary.items())[:10]]
            meta_parts.append("Key Terms: " + "; ".join(terms))

        coverage_note = ""
        for w in (warnings or []):
            if "Sampled OCR" in str(w):
                coverage_note = (
                    f"Note: {w} Run full translation if you need Q&A across every remaining scanned page."
                )
                break
        return "\n".join(meta_parts), coverage_note

    @staticmethod
    def _format_chat_summary_reply(
        filename: str | None,
        pages: int,
        summary_obj: dict[str, Any],
        coverage_note: str = "",
    ) -> str:
        title_label = f"`{filename}` ({pages} page{'s' if pages != 1 else ''})" if filename else f"Document ({pages} pages)"
        lines: list[str] = [f"**Summary of {title_label}**"]
        headline = (summary_obj.get("headline") or "").strip()
        if headline:
            lines.append(f"**{headline}**")
        exec_sum = (summary_obj.get("executive_summary") or "").strip()
        if exec_sum:
            lines.append(exec_sum)
        key_pts = [str(p).strip() for p in (summary_obj.get("key_points") or []) if str(p).strip()]
        if key_pts:
            lines.append("**Key Takeaways:**\n" + "\n".join(f"- {pt}" for pt in key_pts))
        actions = [str(a).strip() for a in (summary_obj.get("action_items") or []) if str(a).strip()]
        if actions:
            lines.append("**Action Items:**\n" + "\n".join(f"- {act}" for act in actions))
        entities = [str(e).strip() for e in (summary_obj.get("entities") or []) if str(e).strip()]
        if entities:
            lines.append("**Key Names & Topics:** " + ", ".join(entities[:10]))
        answer = (summary_obj.get("answer") or "").strip()
        if answer:
            lines.append(answer)
        if coverage_note:
            lines.append(f"_{coverage_note}_")
        return "\n\n".join(lines).strip()

    def answer_question(
        self,
        question: str,
        extracted: dict[str, Any] | None = None,
        translated_segments: list[dict[str, Any]] | None = None,
        target_lang: str = "auto",
        history: list[dict[str, str]] | None = None,
        filename: str | None = None,
        context_profile: dict[str, Any] | None = None,
        cached_summary: dict[str, Any] | None = None,
        analysis_summary: dict[str, Any] | None = None,
        translation_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Crash-proof, grounded Document Q&A & summarization chat assistant.
        Answers user doubts using relevant PDF/DOCX excerpts (plus optional translated text),
        routes whole-document summary requests through Map-Reduce / cached summaries,
        and degrades cleanly to grounded excerpt retrieval + translation if LLM is offline.
        """
        clean_q = (question or "").strip()
        if not clean_q:
            raise ValueError("Please enter a question.")

        raw_segments = list((extracted or {}).get("segments") or [])
        pages_count = int((extracted or {}).get("pages") or (analysis_summary or {}).get("page_count") or 1)
        warnings = list((extracted or {}).get("warnings") or [])
        trans_by_id = {
            str(s.get("segment_id") or ""): s
            for s in (translated_segments or [])
            if s.get("segment_id")
        }

        doc_text = (extracted or {}).get("text") or ""
        src_lang = detect_language(doc_text) if doc_text.strip() else "eng_Latn"
        resolved_tgt = self._resolve_chat_target_lang(clean_q, target_lang)
        tgt_name = get_language_name(resolved_tgt)

        if not raw_segments and not doc_text.strip() and not cached_summary:
            guide_answer = (
                "No document is loaded yet. Upload a PDF or DOCX (or select one under Saved Documents) "
                "and ask me anything about its content, difficult clauses, names, numbers, or summaries."
            )
            if self.llm.is_configured:
                try:
                    guide_answer = self.llm.complete_text(
                        system_prompt=(
                            f"You are the helpful AI-DOC Translator Assistant. Answer clearly in {tgt_name}. "
                            "Keep replies concise and practical."
                        ),
                        user_prompt=clean_q,
                        max_tokens=450,
                        temperature=0.3,
                    )
                    return {
                        "answer": guide_answer,
                        "target_lang": resolved_tgt,
                        "target_lang_name": tgt_name,
                        "engine": f"llm:{self.llm.provider}",
                        "degraded": False,
                        "filename": filename,
                        "citations": [],
                    }
                except Exception as exc:
                    logger.warning("General chat LLM fallback: %s", exc)
            return {
                "answer": guide_answer,
                "target_lang": resolved_tgt,
                "target_lang_name": tgt_name,
                "engine": "assistant_guide",
                "degraded": False,
                "filename": filename,
                "citations": [],
            }

        overview_block, coverage_note = self._build_doc_overview_block(
            filename=filename,
            pages=pages_count,
            context_profile=context_profile,
            analysis_summary=analysis_summary,
            warnings=warnings,
            translation_meta=translation_meta,
        )

        # Whole-document summarization / overview requests get full structured synthesis
        if self._is_whole_doc_summary_request(clean_q):
            desired_style = self._infer_chat_summary_style(clean_q)
            summary_citations = [
                {
                    "page_number": int(seg.get("page_number") or 1),
                    "snippet": str(seg.get("translated_text") or seg.get("text") or "")[:200],
                }
                for seg in (translated_segments or raw_segments)[:4]
                if (seg.get("translated_text") or seg.get("text") or "").strip()
            ]
            if (
                isinstance(cached_summary, dict)
                and cached_summary.get("executive_summary")
                and (cached_summary.get("target_language") == resolved_tgt)
                and (desired_style == cached_summary.get("style", "executive"))
            ):
                return {
                    "answer": self._format_chat_summary_reply(
                        filename=filename,
                        pages=pages_count,
                        summary_obj=cached_summary,
                        coverage_note=coverage_note,
                    ),
                    "target_lang": resolved_tgt,
                    "target_lang_name": tgt_name,
                    "engine": "cached_summary" if not cached_summary.get("llm_used") else f"llm:{self.llm.provider or 'cached'}",
                    "degraded": False,
                    "filename": filename,
                    "citations": summary_citations,
                }

            try:
                doc_for_summary = extracted or {
                    "text": doc_text or overview_block,
                    "pages": pages_count,
                    "segments": raw_segments or [{"segment_id": "ov_1", "page_number": 1, "text": overview_block}],
                }
                summary_obj = self.summarize_document(
                    extracted=doc_for_summary,
                    source_lang=src_lang,
                    target_lang=resolved_tgt,
                    summary_style=desired_style,
                    goal=clean_q,
                    custom_instructions=overview_block if overview_block else None,
                    pre_translated_segments=translated_segments if translated_segments else None,
                    max_chunks=4,
                )
                used_llm_flag = bool(summary_obj.get("llm_used"))
                trace_items = summary_obj.get("trace") or []
                sum_engine = (
                    f"llm:{self.llm.provider}"
                    if used_llm_flag
                    else (trace_items[-1].get("engine") if trace_items else "extractive_summary")
                )
                return {
                    "answer": self._format_chat_summary_reply(
                        filename=filename,
                        pages=pages_count,
                        summary_obj=summary_obj,
                        coverage_note=coverage_note,
                    ),
                    "target_lang": resolved_tgt,
                    "target_lang_name": tgt_name,
                    "engine": sum_engine,
                    "degraded": not used_llm_flag,
                    "filename": filename,
                    "citations": summary_citations,
                }
            except Exception as exc:
                logger.warning("Chat summary generation degraded to Q&A excerpts: %s", exc)

        excerpts = self._retrieve_relevant_excerpts(
            question=clean_q,
            segments=raw_segments,
            trans_by_id=trans_by_id,
            max_items=18,
            max_chars=11000,
        )
        citations = [
            {
                "page_number": int(ex.get("page_number") or 1),
                "snippet": str(ex.get("translated_text") or ex.get("text") or "")[:200],
            }
            for ex in excerpts[:4]
        ]

        context_blocks: list[str] = []
        if overview_block:
            context_blocks.append(f"[Document Metadata]\n{overview_block}")
        for idx, ex in enumerate(excerpts, start=1):
            pnum = ex.get("page_number", 1)
            orig = ex.get("text", "")
            tr = ex.get("translated_text", "")
            if tr and tr != orig:
                context_blocks.append(f"[{idx}] (Page {pnum}) Translated: {tr}\nOriginal: {orig}")
            else:
                context_blocks.append(f"[{idx}] (Page {pnum}) {tr or orig}")
        grounded_context = "\n\n".join(context_blocks) or doc_text[:6000]

        history_lines: list[str] = []
        for turn in (history or [])[-6:]:
            role = "User" if str(turn.get("role")).lower() == "user" else "Assistant"
            content = str(turn.get("content") or "").strip()[:500]
            if content:
                history_lines.append(f"{role}: {content}")
        history_block = "\n".join(history_lines)

        if self.llm.is_configured:
            try:
                system_prompt = (
                    f"You are an expert, clear, and helpful AI Document Assistant for '{filename or 'the uploaded document'}'. "
                    f"Answer the user's specific requirement accurately and clearly in fluent {tgt_name}, grounded in the provided document overview and translated/original excerpts. "
                    "Structure your reply cleanly for easy understanding:\n"
                    "1) Start with a direct summary/answer addressing what the user asked for.\n"
                    "2) Follow with clear, concise bullet points for key details, facts, or steps.\n"
                    "3) Cite page numbers like (Page 1) whenever referencing sections.\n"
                    "4) If a requested detail is missing from the provided document pages, state that clearly instead of guessing."
                )
                user_prompt = (
                    f"Document context & relevant excerpts:\n\"\"\"\n{grounded_context}\n\"\"\"\n\n"
                    + (f"Recent conversation:\n{history_block}\n\n" if history_block else "")
                    + f"User's requirement / question: {clean_q}"
                )
                reply = self.llm.complete_text(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=950,
                    temperature=0.2,
                ).strip()
                if reply:
                    if coverage_note and "sampled ocr" not in reply.lower():
                        reply = f"{reply}\n\n_{coverage_note}_"
                    return {
                        "answer": reply,
                        "target_lang": resolved_tgt,
                        "target_lang_name": tgt_name,
                        "engine": f"llm:{self.llm.provider}",
                        "degraded": False,
                        "filename": filename,
                        "citations": citations,
                    }
            except Exception as exc:
                logger.warning("Document chat LLM failed, degrading cleanly to grounded extractive QA: %s", exc)

        # Fail-safe grounded Q&A fallback
        fallback_answer, fb_engine = self._extractive_qa_fallback(
            excerpts=excerpts,
            source_lang=src_lang,
            target_lang=resolved_tgt,
            tgt_name=tgt_name,
            filename=filename,
        )
        if coverage_note:
            fallback_answer = f"{fallback_answer}\n\n_{coverage_note}_"
        return {
            "answer": fallback_answer,
            "target_lang": resolved_tgt,
            "target_lang_name": tgt_name,
            "engine": fb_engine,
            "degraded": True,
            "filename": filename,
            "citations": citations,
        }

    def _extractive_qa_fallback(
        self,
        excerpts: list[dict[str, Any]],
        source_lang: str,
        target_lang: str,
        tgt_name: str,
        filename: str | None = None,
    ) -> tuple[str, str]:
        if not excerpts:
            return f"Could not locate matching sections in the document ({tgt_name}).", "extractive_qa"

        picked_lines: list[str] = []
        trace: list[AgentStep] = []
        for ex in excerpts[:5]:
            preferred = (ex.get("translated_text") or "").strip() or (ex.get("text") or "").strip()
            if preferred:
                picked_lines.append(f"(Page {ex.get('page_number', 1)}) {preferred[:260]}")

        translated_lines = self._safe_translate_lines(
            picked_lines,
            source_lang=source_lang,
            target_lang=target_lang,
            trace=trace,
        )
        used_translator = any(s.step == "translate_summary" and s.status == "completed" for s in trace)
        engine = "extractive_qa+translator" if used_translator else "extractive_qa"
        doc_label = f"`{filename}`" if filename else "your document"
        answer = (
            f"**Summary of Relevant Sections from {doc_label} ({tgt_name}):**\n\n"
            + "\n".join(f"- {line}" for line in translated_lines)
        )
        return answer, engine

    @staticmethod
    def _retrieve_relevant_excerpts(
        question: str,
        segments: list[dict[str, Any]],
        trans_by_id: dict[str, dict[str, Any]],
        max_items: int = 18,
        max_chars: int = 11000,
    ) -> list[dict[str, Any]]:
        if not segments:
            return []

        q_tokens = {
            w.lower()
            for w in re.findall(r"[\w\u0900-\u0D7F]+", question)
            if len(w) >= 2
        }
        q_low = question.lower().strip()
        target_pages: set[int] = {
            int(m.group(1))
            for m in re.finditer(r"\b(?:page|pg\.?|p\.?)\s*(\d+)\b", q_low)
        }
        for rm in re.finditer(r"\b(?:pages?|pgs?\.?|p\.?)\s*(\d+)\s*(?:to|through|-|–)\s*(\d+)\b", q_low):
            lo, hi = int(rm.group(1)), int(rm.group(2))
            if 1 <= lo <= hi and (hi - lo) <= 60:
                target_pages.update(range(lo, hi + 1))

        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, seg in enumerate(segments):
            txt = str(seg.get("text") or "").strip()
            sid = str(seg.get("segment_id") or "")
            pnum = int(seg.get("page_number") or 1)
            tr_txt = str((trans_by_id.get(sid) or {}).get("translated_text") or seg.get("translated_text") or "").strip()
            if not txt and not tr_txt:
                continue
            hay = f"{txt} {tr_txt}".lower()

            score = 0.0
            if target_pages and pnum in target_pages:
                score += 20.0
            if q_low and q_low in hay:
                score += 10.0
            for tok in q_tokens:
                if tok in hay:
                    score += 2.0 if len(tok) >= 4 else 1.0
            # Slight tie-break preference for informative segments
            score += min(0.8, len(tr_txt or txt) / 400.0)
            scored.append((score, idx, {
                "segment_id": sid,
                "page_number": pnum,
                "text": txt or tr_txt,
                "translated_text": tr_txt,
            }))

        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen_by_idx: dict[int, dict[str, Any]] = {}
        char_budget = 0
        for _, idx, item in scored[:max_items]:
            if chosen_by_idx and char_budget + len(item["text"]) > max_chars:
                break
            chosen_by_idx[idx] = item
            char_budget += len(item["text"])

        # Always include first 2 segments plus evenly spaced anchors if budget remains
        anchor_indices = [0, 1]
        if len(segments) > 6:
            anchor_indices.extend([len(segments) // 2, len(segments) - 1])
        for idx in anchor_indices:
            if 0 <= idx < len(segments) and idx not in chosen_by_idx and len(chosen_by_idx) < max_items:
                seg = segments[idx]
                txt = str(seg.get("text") or "").strip()
                if txt and char_budget + len(txt) <= max_chars:
                    sid = str(seg.get("segment_id") or "")
                    tr_txt = str((trans_by_id.get(sid) or {}).get("translated_text") or "").strip()
                    chosen_by_idx[idx] = {
                        "segment_id": sid,
                        "page_number": int(seg.get("page_number") or 1),
                        "text": txt,
                        "translated_text": tr_txt,
                    }
                    char_budget += len(txt)

        return [chosen_by_idx[i] for i in sorted(chosen_by_idx)]

