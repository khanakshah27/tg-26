"""Disk response cache (``.cache/llm/``) so evaluations are resumable and reproducible."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ..config import ROOT

CACHE_DIR = ROOT / ".cache" / "llm"
_enabled = os.environ.get("TRUSTGUARD_LLM_NO_CACHE", "").lower() not in ("1", "true", "yes")


def set_enabled(on: bool) -> None:
    global _enabled
    _enabled = on


def enabled() -> bool:
    return _enabled


def make_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def get(key: str) -> dict | None:
    if not _enabled:
        return None
    p = CACHE_DIR / f"{key}.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return None


def put(key: str, value: dict) -> None:
    if not _enabled:
        return
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = Path(CACHE_DIR / f"{key}.tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(CACHE_DIR / f"{key}.json")
    except OSError:
        pass
