"""
Translation Quality Evaluator & Selective Stage-B Refinement Selector (AI-DOC Translator 2.0).

Implements:
  - Selective grammar/terminology issue detection (`find_flagged_segments`) so only
    problematic segments enter Stage B LLM repair instead of wasting double tokens.
  - Automated translation quality metrics:
      * Completeness ratio & failed/untranslated segment counts
      * Script & language compliance rate
      * Terminology consistency rate against glossary
      * Placeholder, URL, number, and structural token preservation
      * Reproducible pure-Python chrF (character n-gram F-score) and smoothed BLEU-4
        when ground-truth references are provided (strictly null otherwise)
      * Character Error Rate (CER) helper for OCR validation benchmarks
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from app.services.languages import expected_script_matches, resolve_language_code

_NUM_OR_URL_RE = re.compile(
    r"(https?://\S+|\{[A-Za-z0-9_.-]+\}|%[sd]|%\([A-Za-z0-9_]+\)[sd]|\b\d+(?:[.,]\d+)?\b)"
)


def find_flagged_segments(
    segments: list[dict[str, Any]],
    source_lang: str,
    target_lang: str,
    glossary: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """
    Identify ONLY segments that genuinely warrant targeted Stage B grammar/terminology repair:
      - marked `failed` or missing translation
      - verbatim untranslated echo when source != target
      - unexpected script leakage / target script mismatch
      - missing glossary term or missing structural placeholder/URL
      - suspiciously truncated translation (<22% of long source length)
    """
    src_code = resolve_language_code(source_lang)
    tgt_code = resolve_language_code(target_lang)
    glossary_items = [
        (k.strip(), str(v).strip())
        for k, v in (glossary or {}).items()
        if len(str(k).strip()) >= 3 and str(v).strip()
    ]

    flagged: list[dict[str, Any]] = []
    for seg in segments:
        src_txt = (seg.get("text") or "").strip()
        tgt_txt = (seg.get("translated_text") or "").strip()
        if not src_txt:
            continue
        reasons: list[str] = []

        if seg.get("translation_status") == "failed" or not tgt_txt:
            reasons.append("missing_or_failed")

        if src_code != tgt_code and tgt_txt:
            if tgt_txt == src_txt and len(src_txt) >= 16:
                reasons.append("untranslated_echo")
            elif not expected_script_matches(tgt_txt, tgt_code):
                reasons.append("script_mismatch")
            elif len(src_txt) >= 60 and len(tgt_txt) < max(8, int(len(src_txt) * 0.22)):
                reasons.append("possible_truncation")

        # Structural placeholder / URL check
        src_tokens = {m.group(0) for m in _NUM_OR_URL_RE.finditer(src_txt)}
        if src_tokens and tgt_txt:
            # Check critical placeholders / URLs (digits may occasionally be localized cleanly, so flag missing URLs/{placeholders})
            critical = [tok for tok in src_tokens if tok.startswith(("http://", "https://", "{", "%"))]
            for tok in critical:
                if tok not in tgt_txt:
                    reasons.append(f"missing_token:{tok}")
                    break

        # Approved glossary enforcement check
        if glossary_items and tgt_txt:
            src_low = src_txt.lower()
            tgt_low = tgt_txt.lower()
            for g_src, g_tgt in glossary_items[:25]:
                if re.search(rf"\b{re.escape(g_src.lower())}\b", src_low):
                    if g_tgt.lower() not in tgt_low:
                        reasons.append(f"glossary:{g_src}->{g_tgt}")
                        break

        if reasons:
            flagged.append({**seg, "_flag_reasons": reasons})

    return flagged


def compute_chrf(hypothesis: str, reference: str, char_order: int = 6, beta: float = 2.0) -> float:
    """
    Compute Popovic's chrF character n-gram F-score (0.0..100.0) without external dependencies.
    """
    hyp = re.sub(r"\s+", " ", (hypothesis or "").strip())
    ref = re.sub(r"\s+", " ", (reference or "").strip())
    if not hyp and not ref:
        return 100.0
    if not hyp or not ref:
        return 0.0

    precisions: list[float] = []
    recalls: list[float] = []
    for n in range(1, char_order + 1):
        h_ngrams = Counter(hyp[i : i + n] for i in range(max(0, len(hyp) - n + 1)))
        r_ngrams = Counter(ref[i : i + n] for i in range(max(0, len(ref) - n + 1)))
        if not h_ngrams or not r_ngrams:
            continue
        overlap = sum(min(h_ngrams[g], r_ngrams[g]) for g in h_ngrams)
        precisions.append(overlap / max(1, sum(h_ngrams.values())))
        recalls.append(overlap / max(1, sum(r_ngrams.values())))

    if not precisions or not recalls:
        return 0.0
    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    if avg_p + avg_r == 0:
        return 0.0
    beta_sq = beta * beta
    score = ((1.0 + beta_sq) * avg_p * avg_r) / ((beta_sq * avg_p) + avg_r)
    return round(score * 100.0, 2)


def compute_bleu(hypothesis: str, reference: str) -> float:
    """Compute smoothed sentence/corpus BLEU-4 score (0.0..100.0)."""
    hyp_toks = re.findall(r"\w+|[^\w\s]", (hypothesis or "").lower())
    ref_toks = re.findall(r"\w+|[^\w\s]", (reference or "").lower())
    if not hyp_toks or not ref_toks:
        return 0.0

    max_n = min(4, len(hyp_toks), len(ref_toks))
    if max_n == 0:
        return 0.0

    log_prec = 0.0
    for n in range(1, max_n + 1):
        h_ngrams = Counter(tuple(hyp_toks[i : i + n]) for i in range(len(hyp_toks) - n + 1))
        r_ngrams = Counter(tuple(ref_toks[i : i + n]) for i in range(len(ref_toks) - n + 1))
        clipped = sum(min(h_ngrams[g], r_ngrams[g]) for g in h_ngrams)
        total = sum(h_ngrams.values())
        # Chen & Cherry +1 smoothing
        p_n = (clipped + 1.0) / (total + 1.0)
        log_prec += math.log(p_n) / max_n

    bp = 1.0 if len(hyp_toks) >= len(ref_toks) else math.exp(1.0 - (len(ref_toks) / len(hyp_toks)))
    return round(bp * math.exp(log_prec) * 100.0, 2)


def compute_cer(hypothesis: str, reference: str) -> float:
    """Compute Character Error Rate (Levenshtein edit distance / len(reference))."""
    h = (hypothesis or "").strip()
    r = (reference or "").strip()
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, start=1):
        curr = [i]
        for j, hc in enumerate(h, start=1):
            cost = 0 if rc == hc else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return round(prev[-1] / len(r), 4)


def evaluate_translation_quality(
    segments: list[dict[str, Any]],
    source_lang: str,
    target_lang: str,
    glossary: dict[str, str] | None = None,
    references: list[str] | None = None,
) -> dict[str, Any]:
    """
    Produce an objective multi-metric quality audit of translated document segments.
    Reference-based scores (`chrf`, `bleu`) are computed ONLY when `references` are given.
    """
    total = len(segments)
    if total == 0:
        return {
            "total_segments": 0,
            "completeness_ratio": 1.0,
            "failed_segments": 0,
            "script_compliance_ratio": 1.0,
            "terminology_consistency_ratio": 1.0,
            "structural_preservation_ratio": 1.0,
            "flagged_count": 0,
            "chrf": None,
            "bleu": None,
            "warnings": [],
        }

    src_code = resolve_language_code(source_lang)
    tgt_code = resolve_language_code(target_lang)
    glossary_items = [
        (k.strip(), str(v).strip())
        for k, v in (glossary or {}).items()
        if len(str(k).strip()) >= 3 and str(v).strip()
    ]

    failed = 0
    translated_ok = 0
    script_ok = 0
    struct_checked = 0
    struct_ok = 0
    gloss_checked = 0
    gloss_ok = 0

    for seg in segments:
        src_txt = (seg.get("text") or "").strip()
        tgt_txt = (seg.get("translated_text") or "").strip()
        if seg.get("translation_status") == "failed" or not tgt_txt:
            failed += 1
        else:
            translated_ok += 1

        if src_code == tgt_code or (tgt_txt and expected_script_matches(tgt_txt, tgt_code)):
            script_ok += 1

        crit = [m.group(0) for m in _NUM_OR_URL_RE.finditer(src_txt) if m.group(0).startswith(("http://", "https://", "{", "%"))]
        if crit:
            struct_checked += 1
            if tgt_txt and all(tok in tgt_txt for tok in crit):
                struct_ok += 1

        if glossary_items and tgt_txt:
            src_low = src_txt.lower()
            tgt_low = tgt_txt.lower()
            for g_src, g_tgt in glossary_items[:25]:
                if re.search(rf"\b{re.escape(g_src.lower())}\b", src_low):
                    gloss_checked += 1
                    if g_tgt.lower() in tgt_low:
                        gloss_ok += 1
                    break

    flagged = find_flagged_segments(segments, source_lang, target_lang, glossary)

    chrf_val = None
    bleu_val = None
    if references and len(references) == len(segments):
        hyp_doc = "\n".join((s.get("translated_text") or "").strip() for s in segments)
        ref_doc = "\n".join((r or "").strip() for r in references)
        chrf_val = compute_chrf(hyp_doc, ref_doc)
        bleu_val = compute_bleu(hyp_doc, ref_doc)

    completeness = round(translated_ok / total, 4)
    script_ratio = round(script_ok / total, 4)
    term_ratio = round(gloss_ok / gloss_checked, 4) if gloss_checked else 1.0
    struct_ratio = round(struct_ok / struct_checked, 4) if struct_checked else 1.0

    warnings: list[str] = []
    if failed > 0:
        warnings.append(f"{failed} segment(s) failed translation and are marked for targeted batch retry.")
    if script_ratio < 0.9:
        warnings.append(f"Target script compliance is {script_ratio:.0%}; review non-matching lines.")
    if term_ratio < 0.85 and gloss_checked > 0:
        warnings.append(f"Glossary consistency across key terms was {term_ratio:.0%}.")

    return {
        "total_segments": total,
        "translated_segments": translated_ok,
        "failed_segments": failed,
        "completeness_ratio": completeness,
        "script_compliance_ratio": script_ratio,
        "terminology_consistency_ratio": term_ratio,
        "structural_preservation_ratio": struct_ratio,
        "flagged_count": len(flagged),
        "chrf": chrf_val,
        "bleu": bleu_val,
        "warnings": warnings,
    }
