"""Persistent HTTP response cache. One key = (url, request body).

A hit returns exactly the bytes the network returned the first time, so nothing
downstream changes: every caller still parses the same JSON and applies the same
judgement. Positive bibliographic records are cached permanently; negative (0-hit)
search responses carry a 24-hour TTL so transient empty responses automatically heal.

The cache is deliberately bypassable and never fatal. Any storage error degrades
to a plain network call, because a cache failure must not lose a long run.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

OFF = "off"
READ = "read"
WRITE = "write"
ON = "on"
_MODES = {OFF, READ, WRITE, ON}
NEGATIVE_TTL_SECONDS = 86400

_STATE: dict = {
    "mode": ON,
    "path": None,
    "conn": None,
    "hits": 0,
    "misses": 0,
    "writes": 0,
    "errors": 0,
}
# configure() calls settings() while holding the lock, so it must be reentrant.
_LOCK = RLock()


def _default_path() -> Path:
    return Path(__file__).resolve().parent.parent / "cache" / "http.sqlite"


def key_for(url: str, data: bytes | None) -> str:
    """Headers are excluded on purpose: an API key must never enter the cache key."""
    digest = hashlib.sha256()
    digest.update(url.encode("utf-8"))
    digest.update(b"\0")
    digest.update(data or b"")
    return digest.hexdigest()


def _is_zero_hit_payload(body: bytes) -> bool:
    if not body or len(body) > 4096:
        return False
    return any(
        marker in body
        for marker in (
            b'"count":"0"',
            b'"count": "0"',
            b'"hitCount":0',
            b'"hitCount": 0',
            b'"total":0',
            b'"total": 0',
            b'"list":[]',
        )
    )


def _connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    except Exception:
        pass
    conn.execute(
        """CREATE TABLE IF NOT EXISTS responses (
            key TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            hits INTEGER NOT NULL DEFAULT 0,
            body BLOB NOT NULL
        )"""
    )
    conn.commit()
    return conn


def configure(*, mode: str | None = None, path: str | Path | None = None) -> dict:
    """Select the cache mode for this process. Returns the effective settings."""
    chosen = (mode or os.environ.get("INDICHAIN_CACHE") or ON).strip().lower()
    if chosen not in _MODES:
        chosen = ON
    chosen_path = Path(path) if path else (
        Path(os.environ["INDICHAIN_CACHE_DIR"]) if os.environ.get("INDICHAIN_CACHE_DIR")
        else _default_path()
    )
    with _LOCK:
        if _STATE["conn"] is not None and (_STATE["path"] != str(chosen_path) or chosen == OFF):
            try:
                _STATE["conn"].close()
            except Exception:
                pass
            _STATE["conn"] = None
        _STATE["mode"] = chosen
        _STATE["path"] = str(chosen_path)
        # A configure() call starts a new run's accounting.
        for counter in ("hits", "misses", "writes", "errors"):
            _STATE[counter] = 0
        if chosen == OFF or _STATE["conn"] is not None:
            return settings()
        try:
            _STATE["conn"] = _connect(chosen_path)
        except Exception:
            _STATE["conn"] = None
            _STATE["errors"] += 1
            _STATE["mode"] = OFF
    return settings()


def settings() -> dict:
    with _LOCK:
        return {
            "mode": _STATE["mode"],
            "path": _STATE["path"],
            "hits": _STATE["hits"],
            "misses": _STATE["misses"],
            "writes": _STATE["writes"],
            "errors": _STATE["errors"],
        }


def cached_body(url: str, data: bytes | None, *, ttl_seconds: int | None = None) -> bytes | None:
    with _LOCK:
        mode = _STATE["mode"]
        conn = _STATE["conn"]
    if mode not in {READ, ON} or conn is None:
        return None
    try:
        k = key_for(url, data)
        with _LOCK:
            row = conn.execute("SELECT created_at, body FROM responses WHERE key = ?", (k,)).fetchone()
            if row is None:
                _STATE["misses"] += 1
                return None
            created_raw, body_blob = row[0], bytes(row[1])
            eff_ttl = ttl_seconds if ttl_seconds is not None else (
                NEGATIVE_TTL_SECONDS if _is_zero_hit_payload(body_blob) else None
            )
            if eff_ttl is not None and created_raw:
                try:
                    created_dt = datetime.fromisoformat(str(created_raw))
                    if created_dt.tzinfo is None:
                        created_dt = created_dt.replace(tzinfo=timezone.utc)
                    age = (datetime.now(timezone.utc) - created_dt).total_seconds()
                    if age > eff_ttl:
                        conn.execute("DELETE FROM responses WHERE key = ?", (k,))
                        conn.commit()
                        _STATE["misses"] += 1
                        return None
                except Exception:
                    pass
            conn.execute("UPDATE responses SET hits = hits + 1 WHERE key = ?", (k,))
            conn.commit()
            _STATE["hits"] += 1
        return body_blob
    except Exception:
        with _LOCK:
            _STATE["errors"] += 1
        return None


def store_body(url: str, data: bytes | None, body: bytes) -> None:
    with _LOCK:
        mode = _STATE["mode"]
        conn = _STATE["conn"]
    if mode not in {WRITE, ON} or conn is None or not body:
        return
    try:
        k = key_for(url, data)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with _LOCK:
            conn.execute(
                "INSERT OR REPLACE INTO responses(key, created_at, hits, body) "
                "VALUES (?, ?, COALESCE((SELECT hits FROM responses WHERE key = ?), 0), ?)",
                (k, now_iso, k, sqlite3.Binary(body)),
            )
            conn.commit()
            _STATE["writes"] += 1
    except Exception:
        with _LOCK:
            _STATE["errors"] += 1


def close() -> None:
    with _LOCK:
        conn = _STATE["conn"]
        _STATE["conn"] = None
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
