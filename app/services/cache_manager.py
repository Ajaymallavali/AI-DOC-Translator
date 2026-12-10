"""
Multi-Level User-Isolated Persistent Cache (AI-DOC Translator 2.0).

Provides thread-safe SQLite-backed caching across 5 stages with strict `user_id`
namespace isolation, SHA-256 content keys, TTL expiry, and model/language/style
invalidation:
  1. DocumentCache (doc hash + model + target_lang + style + config)
  2. ExtractionCache (file hash + ocr_mode)
  3. OCRCache (page image hash + source_lang + ocr_engine)
  4. TranslationCache (segment hash + source_lang + target_lang + style + model)
  5. TerminologyCache (doc hash + target_lang + style)
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 30 * 24 * 3600  # 30 days


def compute_text_sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()


def compute_bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data or b"").hexdigest()


def compute_file_sha256(file_path: str | Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class MultiLevelCacheManager:
    """Thread-safe, user-isolated SQLite cache manager."""

    def __init__(self, db_path: str | Path | None = None, default_ttl_s: int = DEFAULT_TTL_SECONDS) -> None:
        base_dir = Path(settings.OUTPUT_DIR)
        base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else (base_dir / "aidoc_cache.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_ttl_s = max(60, int(default_ttl_s))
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
                    CREATE TABLE IF NOT EXISTS kv_cache (
                        user_id TEXT NOT NULL,
                        level TEXT NOT NULL,
                        cache_key TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        expires_at REAL NOT NULL,
                        hits INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (user_id, level, cache_key)
                    );
                    CREATE INDEX IF NOT EXISTS idx_kv_cache_exp ON kv_cache(expires_at);
                    CREATE INDEX IF NOT EXISTS idx_kv_cache_user ON kv_cache(user_id, level);
                    """
                )
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _ns(user_id: str | None) -> str:
        val = str(user_id or "").strip()
        return val or "anonymous_local"

    def get(self, user_id: str | None, level: str, cache_key: str) -> Any | None:
        ns = self._ns(user_id)
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT payload_json, expires_at FROM kv_cache WHERE user_id=? AND level=? AND cache_key=?",
                    (ns, level, cache_key),
                ).fetchone()
                if not row:
                    return None
                payload_json, expires_at = row
                if now > float(expires_at):
                    conn.execute(
                        "DELETE FROM kv_cache WHERE user_id=? AND level=? AND cache_key=?",
                        (ns, level, cache_key),
                    )
                    conn.commit()
                    return None
                conn.execute(
                    "UPDATE kv_cache SET hits = hits + 1 WHERE user_id=? AND level=? AND cache_key=?",
                    (ns, level, cache_key),
                )
                conn.commit()
                return json.loads(payload_json)
            except Exception as exc:
                logger.debug("Cache read missed (%s/%s): %s", level, cache_key[:12], exc)
                return None
            finally:
                conn.close()

    def set(
        self,
        user_id: str | None,
        level: str,
        cache_key: str,
        value: Any,
        ttl_s: int | None = None,
    ) -> None:
        ns = self._ns(user_id)
        now = time.time()
        exp = now + float(ttl_s if ttl_s is not None else self.default_ttl_s)
        serialized = json.dumps(value, ensure_ascii=False)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO kv_cache (user_id, level, cache_key, payload_json, created_at, expires_at, hits)
                    VALUES (?, ?, ?, ?, ?, ?, 0)
                    ON CONFLICT(user_id, level, cache_key) DO UPDATE SET
                        payload_json=excluded.payload_json,
                        created_at=excluded.created_at,
                        expires_at=excluded.expires_at
                    """,
                    (ns, level, cache_key, serialized, now, exp),
                )
                conn.commit()
            except Exception as exc:
                logger.debug("Cache write skipped (%s/%s): %s", level, cache_key[:12], exc)
            finally:
                conn.close()

    def get_many_translations(
        self,
        user_id: str | None,
        source_texts: list[str],
        source_lang: str,
        target_lang: str,
        style: str,
        model: str,
    ) -> dict[str, dict[str, Any]]:
        """Batch-lookup cached translations for the isolated user."""
        if not source_texts:
            return {}
        ns = self._ns(user_id)
        now = time.time()
        key_to_text: dict[str, str] = {}
        for txt in source_texts:
            k = self.build_translation_key(txt, source_lang, target_lang, style, model)
            key_to_text[k] = txt

        keys = list(key_to_text.keys())
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            conn = self._connect()
            try:
                for start in range(0, len(keys), 250):
                    chunk = keys[start : start + 250]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"SELECT cache_key, payload_json, expires_at FROM kv_cache "
                        f"WHERE user_id=? AND level='translation' AND cache_key IN ({placeholders})",
                        [ns, *chunk],
                    ).fetchall()
                    for c_key, p_json, exp in rows:
                        if now <= float(exp):
                            orig = key_to_text.get(c_key)
                            if orig is not None:
                                out[orig] = json.loads(p_json)
            except Exception as exc:
                logger.debug("Batch cache lookup failed: %s", exc)
            finally:
                conn.close()
        return out

    def set_many_translations(
        self,
        user_id: str | None,
        entries: list[tuple[str, dict[str, Any]]],
        source_lang: str,
        target_lang: str,
        style: str,
        model: str,
        ttl_s: int | None = None,
    ) -> None:
        if not entries:
            return
        ns = self._ns(user_id)
        now = time.time()
        exp = now + float(ttl_s if ttl_s is not None else self.default_ttl_s)
        rows = [
            (
                ns,
                "translation",
                self.build_translation_key(src_txt, source_lang, target_lang, style, model),
                json.dumps(val, ensure_ascii=False),
                now,
                exp,
            )
            for src_txt, val in entries
            if (src_txt or "").strip() and len(src_txt) <= 4000
        ]
        if not rows:
            return
        with self._lock:
            conn = self._connect()
            try:
                conn.executemany(
                    """
                    INSERT INTO kv_cache (user_id, level, cache_key, payload_json, created_at, expires_at, hits)
                    VALUES (?, ?, ?, ?, ?, ?, 0)
                    ON CONFLICT(user_id, level, cache_key) DO UPDATE SET
                        payload_json=excluded.payload_json,
                        created_at=excluded.created_at,
                        expires_at=excluded.expires_at
                    """,
                    rows,
                )
                conn.commit()
            except Exception as exc:
                logger.debug("Batch cache write skipped: %s", exc)
            finally:
                conn.close()

    @staticmethod
    def build_extraction_key(doc_sha256: str, ocr_mode: str = "auto") -> str:
        return compute_text_sha256(f"extract:{doc_sha256}:{ocr_mode}")

    @staticmethod
    def build_terminology_key(doc_sha256: str, target_lang: str, style: str) -> str:
        return compute_text_sha256(f"term:{doc_sha256}:{target_lang}:{style}")

    @staticmethod
    def build_translation_key(
        text: str, source_lang: str, target_lang: str, style: str, model: str
    ) -> str:
        norm = (text or "").strip()
        return compute_text_sha256(f"tr:{source_lang}->{target_lang}:{style}:{model}:{norm}")

    @staticmethod
    def build_document_key(
        doc_sha256: str, target_lang: str, style: str, model: str, config_sig: str = ""
    ) -> str:
        return compute_text_sha256(f"doc:{doc_sha256}:{target_lang}:{style}:{model}:{config_sig}")

    def clear_user_cache(self, user_id: str | None, level: str | None = None) -> int:
        ns = self._ns(user_id)
        with self._lock:
            conn = self._connect()
            try:
                if level:
                    cur = conn.execute("DELETE FROM kv_cache WHERE user_id=? AND level=?", (ns, level))
                else:
                    cur = conn.execute("DELETE FROM kv_cache WHERE user_id=?", (ns,))
                conn.commit()
                return int(cur.rowcount or 0)
            finally:
                conn.close()

    def stats(self, user_id: str | None) -> dict[str, Any]:
        ns = self._ns(user_id)
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT level, COUNT(*), COALESCE(SUM(hits), 0) FROM kv_cache WHERE user_id=? GROUP BY level",
                    (ns,),
                ).fetchall()
                by_level = {lvl: {"entries": int(cnt), "hits": int(hits)} for lvl, cnt, hits in rows}
                return {
                    "user_id": ns,
                    "total_entries": sum(v["entries"] for v in by_level.values()),
                    "total_hits": sum(v["hits"] for v in by_level.values()),
                    "levels": by_level,
                }
            finally:
                conn.close()


_DEFAULT_CACHE: MultiLevelCacheManager | None = None
_CACHE_SINGLETON_LOCK = threading.Lock()


def get_cache_manager() -> MultiLevelCacheManager:
    global _DEFAULT_CACHE
    with _CACHE_SINGLETON_LOCK:
        if _DEFAULT_CACHE is None:
            _DEFAULT_CACHE = MultiLevelCacheManager()
        return _DEFAULT_CACHE
