"""Tiny stdlib JSON-over-HTTP transport (tests replace ``post_json`` / ``get_json``)."""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request


class HTTPFailure(Exception):
    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.status is None or self.status == 429 or self.status >= 500


def _request(req: urllib.request.Request, timeout: float) -> dict:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        ra = e.headers.get("Retry-After") if e.headers else None
        try:
            detail = json.loads(e.read().decode("utf-8", "replace"))
            detail = (detail.get("error") or detail) if isinstance(detail, dict) else detail
            detail = detail.get("message", detail) if isinstance(detail, dict) else detail
        except Exception:  # noqa: BLE001
            detail = e.reason
        raise HTTPFailure(f"HTTP {e.code}: {str(detail)[:300]}", e.code, float(ra) if ra and ra.isdigit() else None) from None
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
        raise HTTPFailure(f"network error: {getattr(e, 'reason', e)}") from None
    except ValueError as e:
        raise HTTPFailure(f"invalid JSON from server: {e}") from None


def post_json(url: str, headers: dict, body: dict, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    return _request(req, timeout)


def get_json(url: str, headers: dict | None = None, timeout: float = 2.0) -> dict:
    return _request(urllib.request.Request(url, headers=headers or {}), timeout)
