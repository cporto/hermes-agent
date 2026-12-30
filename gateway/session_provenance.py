"""Who created an API-server session — recorded at creation, keyed by session id.

A chat the user opened in the browser and a probe chat a script created look identical in
the ``sessions`` row: same ``source``, same ``origin_json``, same ``user_id``. The HTTP
request that created the row already said which one it was, and that information was
thrown away. This store keeps it: ``{session_id: {"client": ..., "ua": ..., "ts": ...}}``
in ``<hermes home>/state/session-provenance.json``.

``client`` is one of ``probe`` / ``browser`` / ``script`` / ``unknown``:

- a caller may declare itself with the ``X-Hermes-Client`` header (our own probe helpers
  send ``probe``); a declared value in CLIENT_CLASSES always wins;
- otherwise the ``User-Agent`` decides: script clients (urllib, requests, aiohttp, curl,
  node, ...) are ``script``, browser User-Agents are ``browser``;
- no User-Agent at all is ``unknown``.

Cleanup code can therefore ask this store before it deletes anything: a row whose
creator is ``browser`` is the user's chat, whatever its title or message count says.
Best-effort and dependency-free: every operation swallows errors and degrades to
``None`` / the classified string, so it can never break a session create.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Optional

from utils import atomic_json_write, read_json_or_empty

CLIENT_CLASSES = ("probe", "browser", "script", "unknown")
_BROWSER_TOKENS = ("mozilla/", "applewebkit", "chrome/", "firefox/", "safari/", "edg/")
_SCRIPT_TOKENS = (
    "python-urllib", "python-requests", "python/", "aiohttp", "httpx", "curl/", "wget/",
    "httpie", "go-http-client", "undici", "node-fetch", "okhttp", "postmanruntime",
    "insomnia",
)
_MAX_ENTRIES = 20000
_LOCK = threading.Lock()
# (path, file stamp) -> parsed dict, so a session list does not re-read the store per row
_CACHE: dict[str, Any] = {"path": None, "stamp": None, "data": {}}


def classify_client(user_agent: Optional[str], declared: Optional[str] = None) -> str:
    """Classify the creating HTTP client: probe / browser / script / unknown."""
    wanted = (declared or "").strip().lower()
    if wanted in CLIENT_CLASSES and wanted != "unknown":
        return wanted
    ua = (user_agent or "").strip().lower()
    if not ua:
        return "unknown"
    if any(token in ua for token in _SCRIPT_TOKENS):
        return "script"
    if any(token in ua for token in _BROWSER_TOKENS):
        return "browser"
    return "unknown"


def _store_path() -> str:
    from hermes_constants import get_hermes_home  # honors the active profile override
    return os.path.join(str(get_hermes_home()), "state", "session-provenance.json")


def _load(path: str) -> dict:
    try:
        st = os.stat(path)
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    if _CACHE["path"] == path and _CACHE["stamp"] == stamp:
        return _CACHE["data"]
    data = read_json_or_empty(path)
    if not isinstance(data, dict):
        data = {}
    _CACHE.update(path=path, stamp=stamp, data=data)
    return data


def record_creation(session_id: Any, *, user_agent: Optional[str] = None,
                    declared: Optional[str] = None) -> str:
    """Record who created ``session_id``; returns the classified client (never raises)."""
    client = classify_client(user_agent, declared)
    sid = str(session_id or "").strip()
    if not sid:
        return client
    path = _store_path()
    with _LOCK:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            data = _load(path)
            entry: dict[str, Any] = {"client": client, "ts": int(time.time())}
            ua = (user_agent or "").strip()
            if ua:
                entry["ua"] = ua[:160]
            data[sid] = entry
            if len(data) > _MAX_ENTRIES:  # trim oldest by timestamp
                for key, _ in sorted(data.items(), key=lambda kv: kv[1].get("ts", 0))[: len(data) - _MAX_ENTRIES]:
                    data.pop(key, None)
            atomic_json_write(path, data, indent=None)
            st = os.stat(path)
            _CACHE.update(path=path, stamp=(st.st_mtime_ns, st.st_size), data=data)
        except Exception:
            return client
    return client


def lookup_client(session_id: Any) -> Optional[str]:
    """The recorded creator class for ``session_id``, or None when nothing was recorded."""
    sid = str(session_id or "").strip()
    if not sid:
        return None
    try:
        entry = _load(_store_path()).get(sid)
    except Exception:
        return None
    if not isinstance(entry, dict):
        return None
    client = entry.get("client")
    return client if isinstance(client, str) and client else None
