"""
Persistent Translation Memory, Approved Terminology Glossary, Prompt Registry,
and Opt-In Correction Feedback Store (AI-DOC Translator 2.0).

Privacy & Governance guarantees:
  - All records are strictly partitioned by `user_id`.
  - User-uploaded documents are NEVER used for model fine-tuning or shared across
    users without explicit opt-in `consent_for_improvement=True`.
  - Exact & normalized TM lookup plus approved glossary term injection enable
    consistent terminology across large multi-document projects.
"""
from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)

PROMPT_VERSIONS: dict[str, dict[str, str]] = {
    "contextual_batch": {
        "version": "v2.0-contextual-batch",
        "description": "Style-calibrated, glossary-aware, section-continuous JSON batch translator.",
    },
    "selective_refinement": {
        "version": "v2.0-selective-refinement",
        "description": "Targeted Stage B grammar, script compliance, and glossary repair pass for flagged segments only.",
    },
    "comic_bubble": {
        "version": "v2.0-comic-bubble",
        "description": "Reading-order comic dialogue & expressive SFX localization prompt.",
    },
}


def _normalize_for_tm(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    return s


def _tm_hash(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8", errors="ignore")).hexdigest()


class TranslationMemoryStore:
    """User-isolated SQLite Translation Memory, Glossary, and Feedback store."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        base_dir = Path(settings.OUTPUT_DIR)
        base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else (base_dir / "aidoc_tm.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS tm_entries (
                        user_id TEXT NOT NULL,
                        source_hash TEXT NOT NULL,
                        source_lang TEXT NOT NULL,
                        target_lang TEXT NOT NULL,
                        style TEXT NOT NULL,
                        source_text TEXT NOT NULL,
                        source_norm TEXT NOT NULL,
                        target_text TEXT NOT NULL,
                        model TEXT NOT NULL,
                        approved INTEGER NOT NULL DEFAULT 0,
                        hits INTEGER NOT NULL DEFAULT 0,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (user_id, source_hash, source_lang, target_lang, style)
                    );
                    CREATE INDEX IF NOT EXISTS idx_tm_lookup ON tm_entries(user_id, source_lang, target_lang, style);

                    CREATE TABLE IF NOT EXISTS glossary_terms (
                        user_id TEXT NOT NULL,
                        source_term TEXT NOT NULL,
                        source_lang TEXT NOT NULL,
                        target_lang TEXT NOT NULL,
                        target_term TEXT NOT NULL,
                        domain TEXT NOT NULL DEFAULT 'general',
                        approved INTEGER NOT NULL DEFAULT 1,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (user_id, source_term, source_lang, target_lang)
                    );

                    CREATE TABLE IF NOT EXISTS correction_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL,
                        job_id TEXT NOT NULL,
                        segment_id TEXT NOT NULL,
                        source_text TEXT NOT NULL,
                        original_translation TEXT NOT NULL,
                        corrected_translation TEXT NOT NULL,
                        source_lang TEXT NOT NULL,
                        target_lang TEXT NOT NULL,
                        status TEXT NOT NULL,
                        consent_for_improvement INTEGER NOT NULL DEFAULT 0,
                        created_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_corr_user ON correction_history(user_id, job_id);
                    """
                )
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _ns(user_id: str | None) -> str:
        return str(user_id or "").strip() or "anonymous_local"

    def lookup_batch(
        self,
        user_id: str | None,
        texts: list[str],
        source_lang: str,
        target_lang: str,
        style: str = "natural",
        fuzzy_threshold: float = 0.94,
    ) -> dict[str, dict[str, Any]]:
        """Look up exact (and optionally high-confidence fuzzy normalized) TM matches."""
        if not texts:
            return {}
        ns = self._ns(user_id)
        hash_to_orig: dict[str, str] = {}
        for t in texts:
            clean = (t or "").strip()
            if clean:
                hash_to_orig[_tm_hash(clean)] = clean

        hashes = list(hash_to_orig.keys())
        found: dict[str, dict[str, Any]] = {}
        with self._lock:
            conn = self._connect()
            try:
                for start in range(0, len(hashes), 250):
                    chunk = hashes[start : start + 250]
                    ph = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"SELECT source_hash, target_text, approved, model FROM tm_entries "
                        f"WHERE user_id=? AND source_lang=? AND target_lang=? AND style=? AND source_hash IN ({ph})",
                        [ns, source_lang, target_lang, style, *chunk],
                    ).fetchall()
                    for shash, tgt_txt, approved, model in rows:
                        orig = hash_to_orig.get(shash)
                        if orig:
                            found[orig] = {
                                "translated_text": tgt_txt,
                                "match_type": "tm_exact",
                                "approved": bool(approved),
                                "model": model,
                            }

                # Fuzzy normalized lookup only for short/medium unmatched strings when user TM is moderate
                unmatched = [t for t in hash_to_orig.values() if t not in found and 12 <= len(t) <= 260]
                if unmatched:
                    candidates = conn.execute(
                        "SELECT source_norm, target_text, approved FROM tm_entries "
                        "WHERE user_id=? AND source_lang=? AND target_lang=? AND style=? "
                        "ORDER BY approved DESC, updated_at DESC LIMIT 300",
                        (ns, source_lang, target_lang, style),
                    ).fetchall()
                    if candidates:
                        for orig in unmatched:
                            norm = _normalize_for_tm(orig)
                            for c_norm, c_tgt, c_app in candidates:
                                if abs(len(norm) - len(c_norm)) > max(6, int(len(norm) * 0.12)):
                                    continue
                                ratio = SequenceMatcher(None, norm, c_norm).ratio()
                                if ratio >= fuzzy_threshold:
                                    found[orig] = {
                                        "translated_text": c_tgt,
                                        "match_type": "tm_fuzzy",
                                        "similarity": round(ratio, 3),
                                        "approved": bool(c_app),
                                    }
                                    break
            except Exception as exc:
                logger.debug("TM lookup skipped: %s", exc)
            finally:
                conn.close()
        return found

    def store_batch(
        self,
        user_id: str | None,
        pairs: list[tuple[str, str]],
        source_lang: str,
        target_lang: str,
        style: str = "natural",
        model: str = "unknown",
        approved: bool = False,
    ) -> int:
        ns = self._ns(user_id)
        now = time.time()
        rows = []
        for src, tgt in pairs:
            s_clean = (src or "").strip()
            t_clean = (tgt or "").strip()
            if not s_clean or not t_clean or len(s_clean) > 2000:
                continue
            rows.append(
                (
                    ns,
                    _tm_hash(s_clean),
                    source_lang,
                    target_lang,
                    style,
                    s_clean,
                    _normalize_for_tm(s_clean),
                    t_clean,
                    model,
                    1 if approved else 0,
                    now,
                )
            )
        if not rows:
            return 0
        with self._lock:
            conn = self._connect()
            try:
                conn.executemany(
                    """
                    INSERT INTO tm_entries (
                        user_id, source_hash, source_lang, target_lang, style,
                        source_text, source_norm, target_text, model, approved, hits, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    ON CONFLICT(user_id, source_hash, source_lang, target_lang, style) DO UPDATE SET
                        target_text=CASE
                            WHEN tm_entries.approved=1 AND excluded.approved=0 THEN tm_entries.target_text
                            ELSE excluded.target_text
                        END,
                        approved=MAX(tm_entries.approved, excluded.approved),
                        model=excluded.model,
                        updated_at=excluded.updated_at
                    """,
                    rows,
                )
                conn.commit()
                return len(rows)
            except Exception as exc:
                logger.debug("TM store failed: %s", exc)
                return 0
            finally:
                conn.close()

    def get_user_glossary(
        self, user_id: str | None, source_lang: str, target_lang: str
    ) -> dict[str, str]:
        ns = self._ns(user_id)
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT source_term, target_term FROM glossary_terms "
                    "WHERE user_id=? AND source_lang=? AND target_lang=? AND approved=1 "
                    "ORDER BY updated_at DESC LIMIT 120",
                    (ns, source_lang, target_lang),
                ).fetchall()
                return {src: tgt for src, tgt in rows}
            finally:
                conn.close()

    def upsert_glossary_terms(
        self,
        user_id: str | None,
        terms: dict[str, str],
        source_lang: str,
        target_lang: str,
        domain: str = "general",
    ) -> int:
        ns = self._ns(user_id)
        now = time.time()
        rows = [
            (ns, str(k).strip(), source_lang, target_lang, str(v).strip(), domain, 1, now)
            for k, v in (terms or {}).items()
            if str(k).strip() and str(v).strip()
        ]
        if not rows:
            return 0
        with self._lock:
            conn = self._connect()
            try:
                conn.executemany(
                    """
                    INSERT INTO glossary_terms (
                        user_id, source_term, source_lang, target_lang, target_term, domain, approved, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(user_id, source_term, source_lang, target_lang) DO UPDATE SET
                        target_term=excluded.target_term,
                        domain=excluded.domain,
                        approved=1,
                        updated_at=excluded.updated_at
                    """,
                    rows,
                )
                conn.commit()
                return len(rows)
            finally:
                conn.close()

    def record_correction(
        self,
        user_id: str | None,
        job_id: str,
        segment_id: str,
        source_text: str,
        original_translation: str,
        corrected_translation: str,
        source_lang: str,
        target_lang: str,
        status: str = "edited",
        style: str = "natural",
        consent_for_improvement: bool = False,
    ) -> dict[str, Any]:
        """
        Save user approval/correction/rejection cleanly.
        If `status` is 'approved' or 'edited', promote into the user's own approved TM.
        `consent_for_improvement` must be explicitly opted into by the user.
        """
        ns = self._ns(user_id)
        now = time.time()
        clean_status = status if status in {"approved", "edited", "rejected"} else "edited"
        final_tgt = (corrected_translation or original_translation).strip()

        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO correction_history (
                        user_id, job_id, segment_id, source_text, original_translation,
                        corrected_translation, source_lang, target_lang, status,
                        consent_for_improvement, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ns,
                        str(job_id),
                        str(segment_id),
                        source_text,
                        original_translation,
                        final_tgt,
                        source_lang,
                        target_lang,
                        clean_status,
                        1 if consent_for_improvement else 0,
                        now,
                    ),
                )
                conn.commit()
                rec_id = int(cur.lastrowid or 0)
            finally:
                conn.close()

        if clean_status in {"approved", "edited"} and final_tgt:
            self.store_batch(
                user_id=ns,
                pairs=[(source_text, final_tgt)],
                source_lang=source_lang,
                target_lang=target_lang,
                style=style,
                model="user_approved",
                approved=True,
            )

        return {
            "id": rec_id,
            "job_id": str(job_id),
            "segment_id": str(segment_id),
            "status": clean_status,
            "consent_for_improvement": bool(consent_for_improvement),
            "tm_promoted": clean_status in {"approved", "edited"} and bool(final_tgt),
        }

    def list_corrections(self, user_id: str | None, job_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        ns = self._ns(user_id)
        with self._lock:
            conn = self._connect()
            try:
                if job_id:
                    rows = conn.execute(
                        "SELECT id, job_id, segment_id, source_text, original_translation, corrected_translation, "
                        "source_lang, target_lang, status, consent_for_improvement, created_at "
                        "FROM correction_history WHERE user_id=? AND job_id=? ORDER BY id DESC LIMIT ?",
                        (ns, str(job_id), limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT id, job_id, segment_id, source_text, original_translation, corrected_translation, "
                        "source_lang, target_lang, status, consent_for_improvement, created_at "
                        "FROM correction_history WHERE user_id=? ORDER BY id DESC LIMIT ?",
                        (ns, limit),
                    ).fetchall()
                return [
                    {
                        "id": r[0],
                        "job_id": r[1],
                        "segment_id": r[2],
                        "source_text": r[3],
                        "original_translation": r[4],
                        "corrected_translation": r[5],
                        "source_lang": r[6],
                        "target_lang": r[7],
                        "status": r[8],
                        "consent_for_improvement": bool(r[9]),
                        "created_at": r[10],
                    }
                    for r in rows
                ]
            finally:
                conn.close()


_DEFAULT_TM: TranslationMemoryStore | None = None
_TM_LOCK = threading.Lock()


def get_tm_store() -> TranslationMemoryStore:
    global _DEFAULT_TM
    with _TM_LOCK:
        if _DEFAULT_TM is None:
            _DEFAULT_TM = TranslationMemoryStore()
        return _DEFAULT_TM
