"""Process-wide throttle for Gemini free-tier request-per-minute limits.

The free tier allows ~15 generate-content requests/minute. A long evaluation run
fires many calls back-to-back, so without throttling some requests get
HTTP 429 (which then surfaces as a failed request). This limiter keeps us under
the cap and retries the occasional 429 instead of failing.
"""

from __future__ import annotations

import threading
import time

_WINDOW_SECONDS = 60.0
_LIMIT = 12  # stay under the 15/min free-tier cap
_lock = threading.Lock()
_calls: list[float] = []


def _acquire() -> None:
    while True:
        with _lock:
            now = time.monotonic()
            while _calls and now - _calls[0] > _WINDOW_SECONDS:
                _calls.pop(0)
            if len(_calls) < _LIMIT:
                _calls.append(now)
                return
            wait = _WINDOW_SECONDS - (now - _calls[0]) + 0.25
        time.sleep(max(wait, 0.25))


def _is_transient(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("429", "resource_exhausted", "rate", "503", "unavailable", "overloaded")
    )


def invoke_limited(model, messages, *, throttle: bool = True, attempts: int = 2):
    for attempt in range(attempts):
        if throttle:
            _acquire()
        try:
            return model.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - only retry transient failures
            if attempt == attempts - 1 or not _is_transient(exc):
                raise
            time.sleep(12)
