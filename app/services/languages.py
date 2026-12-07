"""Dynamic multilingual language catalog, alias resolution, and script-aware detection."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from langdetect import LangDetectException, detect


@dataclass(frozen=True)
class LanguageEntry:
    code: str
    name: str
    region: str = "Global"
    iso_aliases: tuple[str, ...] = ()


# Comprehensive catalog covering Indian/local regional languages and global languages
CORE_LANGUAGES: list[LanguageEntry] = [
    LanguageEntry("eng_Latn", "English", "Global", ("en", "eng", "english")),
    LanguageEntry("hin_Deva", "Hindi", "India", ("hi", "hin", "hindi")),
    LanguageEntry("tel_Telu", "Telugu", "India", ("te", "tel", "telugu")),
    LanguageEntry("tam_Taml", "Tamil", "India", ("ta", "tam", "tamil")),
    LanguageEntry("kan_Knda", "Kannada", "India", ("kn", "kan", "kannada")),
    LanguageEntry("mal_Mlym", "Malayalam", "India", ("ml", "mal", "malayalam")),
    LanguageEntry("ben_Beng", "Bengali", "India / South Asia", ("bn", "ben", "bengali", "bangla")),
    LanguageEntry("mar_Deva", "Marathi", "India", ("mr", "mar", "marathi")),
    LanguageEntry("guj_Gujr", "Gujarati", "India", ("gu", "guj", "gujarati")),
    LanguageEntry("pan_Guru", "Punjabi", "India / South Asia", ("pa", "pan", "punjabi")),
    LanguageEntry("ori_Orya", "Odia (Oriya)", "India", ("or", "ori", "odia", "oriya")),
    LanguageEntry("asm_Beng", "Assamese", "India", ("as", "asm", "assamese")),
    LanguageEntry("urd_Arab", "Urdu", "South Asia", ("ur", "urd", "urdu")),
    LanguageEntry("nep_Deva", "Nepali", "South Asia", ("ne", "nep", "nepali")),
    LanguageEntry("sin_Sinh", "Sinhala", "South Asia", ("si", "sin", "sinhala")),
    LanguageEntry("san_Deva", "Sanskrit", "India", ("sa", "san", "sanskrit")),
    LanguageEntry("mai_Deva", "Maithili", "India", ("mai", "maithili")),
    LanguageEntry("bho_Deva", "Bhojpuri", "India", ("bho", "bhojpuri")),
    LanguageEntry("kok_Deva", "Konkani", "India", ("kok", "gom", "konkani")),
    LanguageEntry("tcy_Knda", "Tulu", "India", ("tcy", "tulu")),
    LanguageEntry("doi_Deva", "Dogri", "India", ("doi", "dogri")),
    LanguageEntry("mni_Beng", "Manipuri (Meitei)", "India", ("mni", "manipuri", "meitei")),
    LanguageEntry("lus_Latn", "Mizo", "India", ("lus", "mizo")),
    LanguageEntry("kas_Arab", "Kashmiri", "India", ("ks", "kas", "kashmiri")),
    LanguageEntry("snd_Arab", "Sindhi", "South Asia", ("sd", "snd", "sindhi")),
    LanguageEntry("spa_Latn", "Spanish", "Global", ("es", "spa", "spanish")),
    LanguageEntry("fra_Latn", "French", "Global", ("fr", "fra", "french")),
    LanguageEntry("deu_Latn", "German", "Europe", ("de", "deu", "german")),
    LanguageEntry("ita_Latn", "Italian", "Europe", ("it", "ita", "italian")),
    LanguageEntry("por_Latn", "Portuguese", "Global", ("pt", "por", "portuguese")),
    LanguageEntry("nld_Latn", "Dutch", "Europe", ("nl", "nld", "dutch")),
    LanguageEntry("pol_Latn", "Polish", "Europe", ("pl", "pol", "polish")),
    LanguageEntry("ron_Latn", "Romanian", "Europe", ("ro", "ron", "romanian")),
    LanguageEntry("ces_Latn", "Czech", "Europe", ("cs", "ces", "czech")),
    LanguageEntry("swe_Latn", "Swedish", "Europe", ("sv", "swe", "swedish")),
    LanguageEntry("dan_Latn", "Danish", "Europe", ("da", "dan", "danish")),
    LanguageEntry("fin_Latn", "Finnish", "Europe", ("fi", "fin", "finnish")),
    LanguageEntry("nor_Latn", "Norwegian", "Europe", ("no", "nb", "nor", "norwegian")),
    LanguageEntry("hun_Latn", "Hungarian", "Europe", ("hu", "hun", "hungarian")),
    LanguageEntry("ell_Grek", "Greek", "Europe", ("el", "ell", "greek")),
    LanguageEntry("tur_Latn", "Turkish", "Middle East / Europe", ("tr", "tur", "turkish")),
    LanguageEntry("rus_Cyrl", "Russian", "Eastern Europe / Asia", ("ru", "rus", "russian")),
    LanguageEntry("ukr_Cyrl", "Ukrainian", "Europe", ("uk", "ukr", "ukrainian")),
    LanguageEntry("ara_Arab", "Arabic", "Middle East / North Africa", ("ar", "ara", "arabic")),
    LanguageEntry("pes_Arab", "Persian (Farsi)", "Middle East", ("fa", "pes", "fas", "persian", "farsi")),
    LanguageEntry("pus_Arab", "Pashto", "South / Central Asia", ("ps", "pus", "pashto")),
    LanguageEntry("ckb_Arab", "Kurdish (Sorani)", "Middle East", ("ckb", "ku", "kurdish")),
    LanguageEntry("heb_Hebr", "Hebrew", "Middle East", ("he", "heb", "hebrew")),
    LanguageEntry("zho_Hans", "Chinese (Simplified)", "East Asia", ("zh", "zh-cn", "zh-hans", "zho", "chinese")),
    LanguageEntry("zho_Hant", "Chinese (Traditional)", "East Asia", ("zh-tw", "zh-hant")),
    LanguageEntry("jpn_Jpan", "Japanese", "East Asia", ("ja", "jpn", "japanese")),
    LanguageEntry("kor_Hang", "Korean", "East Asia", ("ko", "kor", "korean")),
    LanguageEntry("vie_Latn", "Vietnamese", "Southeast Asia", ("vi", "vie", "vietnamese")),
    LanguageEntry("tha_Thai", "Thai", "Southeast Asia", ("th", "tha", "thai")),
    LanguageEntry("ind_Latn", "Indonesian", "Southeast Asia", ("id", "ind", "indonesian")),
    LanguageEntry("zsm_Latn", "Malay", "Southeast Asia", ("ms", "zsm", "msa", "malay")),
    LanguageEntry("tgl_Latn", "Tagalog / Filipino", "Southeast Asia", ("tl", "fil", "tgl", "tagalog", "filipino")),
    LanguageEntry("jav_Latn", "Javanese", "Southeast Asia", ("jv", "jav", "javanese")),
    LanguageEntry("sun_Latn", "Sundanese", "Southeast Asia", ("su", "sun", "sundanese")),
    LanguageEntry("mya_Mymr", "Burmese", "Southeast Asia", ("my", "mya", "burmese")),
    LanguageEntry("khm_Khmr", "Khmer", "Southeast Asia", ("km", "khm", "khmer")),
    LanguageEntry("lao_Laoo", "Lao", "Southeast Asia", ("lo", "lao")),
    LanguageEntry("bod_Tibt", "Tibetan", "East / South Asia", ("bo", "bod", "tibetan")),
    LanguageEntry("swh_Latn", "Swahili", "Africa", ("sw", "swh", "swahili")),
    LanguageEntry("amh_Ethi", "Amharic", "Africa", ("am", "amh", "amharic")),
    LanguageEntry("yor_Latn", "Yoruba", "Africa", ("yo", "yor", "yoruba")),
    LanguageEntry("hau_Latn", "Hausa", "Africa", ("ha", "hau", "hausa")),
    LanguageEntry("ibo_Latn", "Igbo", "Africa", ("ig", "ibo", "igbo")),
    LanguageEntry("som_Latn", "Somali", "Africa", ("so", "som", "somali")),
    LanguageEntry("zul_Latn", "Zulu", "Africa", ("zu", "zul", "zulu")),
    LanguageEntry("xho_Latn", "Xhosa", "Africa", ("xh", "xho", "xhosa")),
    LanguageEntry("afr_Latn", "Afrikaans", "Africa", ("af", "afr", "afrikaans")),
    LanguageEntry("cym_Latn", "Welsh", "Europe", ("cy", "cym", "welsh")),
    LanguageEntry("gle_Latn", "Irish", "Europe", ("ga", "gle", "irish")),
    LanguageEntry("gla_Latn", "Scottish Gaelic", "Europe", ("gd", "gla", "scottish gaelic")),
    LanguageEntry("eus_Latn", "Basque", "Europe", ("eu", "eus", "basque")),
    LanguageEntry("glg_Latn", "Galician", "Europe", ("gl", "glg", "galician")),
    LanguageEntry("cat_Latn", "Catalan", "Europe", ("ca", "cat", "catalan")),
    LanguageEntry("slk_Latn", "Slovak", "Europe", ("sk", "slk", "slovak")),
    LanguageEntry("slv_Latn", "Slovenian", "Europe", ("sl", "slv", "slovenian")),
    LanguageEntry("bul_Cyrl", "Bulgarian", "Europe", ("bg", "bul", "bulgarian")),
    LanguageEntry("srp_Cyrl", "Serbian", "Europe", ("sr", "srp", "serbian")),
    LanguageEntry("hrv_Latn", "Croatian", "Europe", ("hr", "hrv", "croatian")),
    LanguageEntry("bos_Latn", "Bosnian", "Europe", ("bs", "bos", "bosnian")),
    LanguageEntry("sqi_Latn", "Albanian", "Europe", ("sq", "sqi", "albanian")),
    LanguageEntry("isl_Latn", "Icelandic", "Europe", ("is", "isl", "icelandic")),
    LanguageEntry("mlt_Latn", "Maltese", "Europe", ("mt", "mlt", "maltese")),
    LanguageEntry("lit_Latn", "Lithuanian", "Europe", ("lt", "lit", "lithuanian")),
    LanguageEntry("lav_Latn", "Latvian", "Europe", ("lv", "lav", "latvian")),
    LanguageEntry("est_Latn", "Estonian", "Europe", ("et", "est", "estonian")),
    LanguageEntry("kat_Geor", "Georgian", "Caucasus", ("ka", "kat", "georgian")),
    LanguageEntry("hye_Armn", "Armenian", "Caucasus", ("hy", "hye", "armenian")),
    LanguageEntry("azj_Latn", "Azerbaijani", "Caucasus", ("az", "azj", "azerbaijani")),
    LanguageEntry("kaz_Cyrl", "Kazakh", "Central Asia", ("kk", "kaz", "kazakh")),
    LanguageEntry("uzn_Latn", "Uzbek", "Central Asia", ("uz", "uzn", "uzbek")),
    LanguageEntry("kir_Cyrl", "Kyrgyz", "Central Asia", ("ky", "kir", "kyrgyz")),
    LanguageEntry("tgk_Cyrl", "Tajik", "Central Asia", ("tg", "tgk", "tajik")),
    LanguageEntry("mon_Cyrl", "Mongolian", "East Asia", ("mn", "mon", "mongolian")),
    LanguageEntry("hat_Latn", "Haitian Creole", "Americas", ("ht", "hat", "haitian creole")),
    LanguageEntry("epo_Latn", "Esperanto", "Constructed", ("eo", "epo", "esperanto")),
    LanguageEntry("lat_Latn", "Latin", "Classical", ("la", "lat", "latin")),
]

_CODE_TO_ENTRY: dict[str, LanguageEntry] = {e.code: e for e in CORE_LANGUAGES}
_ALIAS_TO_CODE: dict[str, str] = {}
for _entry in CORE_LANGUAGES:
    _ALIAS_TO_CODE[_entry.code.lower()] = _entry.code
    _ALIAS_TO_CODE[_entry.name.lower()] = _entry.code
    for _alias in _entry.iso_aliases:
        _ALIAS_TO_CODE[_alias.lower()] = _entry.code

# Unicode script ranges -> likely NLLB code
_SCRIPT_RANGES: list[tuple[int, int, str]] = [
    (0x0900, 0x097F, "hin_Deva"),  # Devanagari
    (0x0980, 0x09FF, "ben_Beng"),  # Bengali
    (0x0A00, 0x0A7F, "pan_Guru"),  # Gurmukhi
    (0x0A80, 0x0AFF, "guj_Gujr"),  # Gujarati
    (0x0B00, 0x0B7F, "ori_Orya"),  # Oriya
    (0x0B80, 0x0BFF, "tam_Taml"),  # Tamil
    (0x0C00, 0x0C7F, "tel_Telu"),  # Telugu
    (0x0C80, 0x0CFF, "kan_Knda"),  # Kannada
    (0x0D00, 0x0D7F, "mal_Mlym"),  # Malayalam
    (0x0D80, 0x0DFF, "sin_Sinh"),  # Sinhala
    (0x0E00, 0x0E7F, "tha_Thai"),  # Thai
    (0x0600, 0x06FF, "ara_Arab"),  # Arabic
    (0x0590, 0x05FF, "heb_Hebr"),  # Hebrew
    (0x0400, 0x04FF, "rus_Cyrl"),  # Cyrillic
    (0x0370, 0x03FF, "ell_Grek"),  # Greek
    (0x3040, 0x30FF, "jpn_Jpan"),  # Hiragana / Katakana
    (0xAC00, 0xD7AF, "kor_Hang"),  # Hangul
    (0x4E00, 0x9FFF, "zho_Hans"),  # CJK Unified Ideographs
]

_NON_LATIN_SCRIPT_BLOCKS: dict[str, tuple[int, int]] = {
    "Deva": (0x0900, 0x097F),
    "Beng": (0x0980, 0x09FF),
    "Guru": (0x0A00, 0x0A7F),
    "Gujr": (0x0A80, 0x0AFF),
    "Orya": (0x0B00, 0x0B7F),
    "Taml": (0x0B80, 0x0BFF),
    "Telu": (0x0C00, 0x0C7F),
    "Knda": (0x0C80, 0x0CFF),
    "Mlym": (0x0D00, 0x0D7F),
    "Sinh": (0x0D80, 0x0DFF),
    "Thai": (0x0E00, 0x0E7F),
    "Arab": (0x0600, 0x06FF),
    "Hebr": (0x0590, 0x05FF),
    "Cyrl": (0x0400, 0x04FF),
    "Grek": (0x0370, 0x03FF),
    "Hang": (0xAC00, 0xD7AF),
    "Hans": (0x4E00, 0x9FFF),
    "Hant": (0x4E00, 0x9FFF),
}


def get_language_catalog(extra_codes: Iterable[str] | None = None) -> list[dict[str, str]]:
    """Return full language catalog, optionally enriched with model-discovered codes."""
    seen: dict[str, dict[str, str]] = {}
    for entry in CORE_LANGUAGES:
        seen[entry.code] = {
            "code": entry.code,
            "name": entry.name,
            "region": entry.region,
        }

    if extra_codes:
        for code in extra_codes:
            if not code or "_" not in code:
                continue
            if code not in seen:
                prefix, script = code.split("_", 1)
                seen[code] = {
                    "code": code,
                    "name": f"{prefix.upper()} ({script})",
                    "region": "Extended",
                }
    return list(seen.values())


def resolve_language_code(lang: str) -> str:
    """Resolve an ISO code, language name, or NLLB code into a canonical code (or preserve custom name)."""
    if not lang:
        return "auto"
    cleaned = lang.strip()
    if cleaned.lower() == "auto":
        return "auto"
    if cleaned in _CODE_TO_ENTRY:
        return cleaned
    mapped = _ALIAS_TO_CODE.get(cleaned.lower())
    if mapped:
        return mapped
    return cleaned


def get_language_name(code: str) -> str:
    """Return human-readable language name for a code or custom language string."""
    if not code or code.lower() == "auto":
        return "Auto-detected"
    resolved = resolve_language_code(code)
    entry = _CODE_TO_ENTRY.get(resolved)
    return entry.name if entry else resolved


def nllb_to_iso(code: str) -> str:
    """Convert an NLLB code (e.g. hin_Deva, zho_Hans) or custom name to standard ISO/web code."""
    resolved = resolve_language_code(code)
    if resolved == "auto":
        return "auto"
    special = {
        "zho_Hans": "zh-CN",
        "zho_Hant": "zh-TW",
        "pes_Arab": "fa",
        "zsm_Latn": "ms",
        "tgl_Latn": "tl",
        "swh_Latn": "sw",
        "heb_Hebr": "iw",
    }
    if resolved in special:
        return special[resolved]
    entry = _CODE_TO_ENTRY.get(resolved)
    if entry and entry.iso_aliases:
        return entry.iso_aliases[0]
    if "_" in resolved:
        return resolved.split("_")[0]
    return resolved.lower()


def expected_script_matches(text: str, target_lang: str) -> bool:
    """
    Sanity-check whether translated text contains expected non-Latin script characters
    when translating into a non-Latin script target (e.g. Telugu, Hindi, Tamil, Arabic).
    """
    resolved = resolve_language_code(target_lang)
    if "_" not in resolved or not text or len(text.strip()) < 6:
        return True
    script = resolved.split("_", 1)[1]
    if script == "Latn":
        return True
    if script == "Jpan":
        return any(
            (0x3040 <= ord(c) <= 0x30FF) or (0x4E00 <= ord(c) <= 0x9FFF)
            for c in text
        )
    rng = _NON_LATIN_SCRIPT_BLOCKS.get(script)
    if not rng:
        return True
    lo, hi = rng
    return any(lo <= ord(c) <= hi for c in text)


def detect_language(text: str) -> str:
    """Detect source language using Unicode script heuristics + langdetect."""
    sample = (text or "").strip()[:3000]
    if not sample:
        return "eng_Latn"

    script_counts: dict[str, int] = {}
    for ch in sample:
        cp = ord(ch)
        if cp < 0x0250:
            continue
        for start, end, lang_code in _SCRIPT_RANGES:
            if start <= cp <= end:
                script_counts[lang_code] = script_counts.get(lang_code, 0) + 1
                break

    if script_counts:
        top_script_lang, top_count = max(script_counts.items(), key=lambda x: x[1])
        if top_script_lang == "zho_Hans" and script_counts.get("jpn_Jpan", 0) >= 3:
            return "jpn_Jpan"
        if top_count >= 5:
            try:
                iso = detect(sample)
                resolved = resolve_language_code(iso)
                if resolved in _CODE_TO_ENTRY and iso in {"mr", "ne", "hi", "ur", "fa", "ar", "uk", "ru", "bg"}:
                    return resolved
            except LangDetectException:
                pass
            return top_script_lang

    try:
        iso = detect(sample)
        return resolve_language_code(iso)
    except LangDetectException:
        return "eng_Latn"


def detect_language_from_hints(
    filename: str = "",
    toc_titles: Iterable[str] | None = None,
    metadata: dict[str, str] | None = None,
    font_names: Iterable[str] | None = None,
) -> tuple[str | None, str]:
    """
    Infer likely document language from non-body signals (TOC bookmarks, metadata,
    embedded PDF fonts, and filename) when text extraction is sparse or image-only.
    Returns (nllb_code_or_none, explanation).
    """
    toc_text = "\n".join(t for t in (toc_titles or []) if t).strip()
    meta_vals = " ".join(str(v) for v in (metadata or {}).values() if v).strip()
    combined_non_ascii = f"{toc_text}\n{meta_vals}".strip()

    if combined_non_ascii and any(ord(ch) >= 0x0250 for ch in combined_non_ascii):
        code = detect_language(combined_non_ascii)
        return code, "Detected from document metadata / bookmarks script."

    fonts_low = " ".join(str(f).lower() for f in (font_names or []))
    font_markers: list[tuple[tuple[str, ...], str, str]] = [
        (("mincho", "gothic", "hiragino", "meiryo", "yugothic", "yumincho", "kozgop", "kozmin", "ryumin", "notosansjp", "ms-pgothic", "ms-pm"), "jpn_Jpan", "Japanese font signature"),
        (("batang", "gulim", "dotum", "malgun", "nanum", "notosanskr"), "kor_Hang", "Korean font signature"),
        (("simsun", "simhei", "microsoft yahei", "pingfang", "songti", "kaiti", "notosanssc"), "zho_Hans", "Chinese font signature"),
        (("mangal", "krutidev", "devanagari", "kokila", "aparajita", "notosansdevanagari"), "hin_Deva", "Devanagari font signature"),
        (("gautami", "vani", "notosanstelugu"), "tel_Telu", "Telugu font signature"),
        (("latha", "vijaya", "notosanstamil"), "tam_Taml", "Tamil font signature"),
        (("tunga", "notosanskannada"), "kan_Knda", "Kannada font signature"),
        (("kartika", "notosansmalayalam"), "mal_Mlym", "Malayalam font signature"),
        (("vrinda", "shonar", "notosansbengali"), "ben_Beng", "Bengali font signature"),
        (("shruti", "notosansgujarati"), "guj_Gujr", "Gujarati font signature"),
    ]
    for needles, code, desc in font_markers:
        if any(n in fonts_low for n in needles):
            return code, f"Detected via embedded {desc}."

    name_low = f"{filename} {meta_vals} {toc_text}".lower()
    if any(k in name_low for k in ("manga", "raw jp", "japanese", "nihongo", "shonen", "tankobon")):
        return "jpn_Jpan", "Inferred Japanese from manga/document title metadata."
    if any(k in name_low for k in ("manhwa", "korean", "hangul", "webtoon")):
        return "kor_Hang", "Inferred Korean from comic/document title metadata."
    if any(k in name_low for k in ("manhua", "chinese", "mandarin")):
        return "zho_Hans", "Inferred Chinese from document title metadata."
    for entry in CORE_LANGUAGES:
        if entry.code == "eng_Latn":
            continue
        if re.search(rf"\b{re.escape(entry.name.lower().split('(')[0].strip())}\b", name_low):
            return entry.code, f"Matched '{entry.name}' in document title/metadata."

    return None, ""
