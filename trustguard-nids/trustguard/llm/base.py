"""LLM client protocol, result type and the shared generate() pipeline.

Every provider only implements ``build_request`` and ``parse_response``; caching,
retries with backoff, rate-limit handling, JSON parsing and cost estimation live here
so that all providers behave the same and are easy to test with HTTP mocked.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from . import cache
from .http import HTTPFailure, post_json

DEFAULT_MAX_TOKENS = 700


@dataclass
class LLMResult:
    text: str = ""
    parsed: Any = None                 # parsed JSON when a json_schema was requested and the text is valid JSON
    model: str = ""
    provider: str = ""
    latency_s: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None      # None when the price is unknown
    error: str | None = None
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict:
        return asdict(self)


class LLMClient(Protocol):
    id: str
    provider: str
    model: str

    def generate(self, messages: list[dict], *, system: str | None = None, temperature: float = 0.0,
                 max_tokens: int = DEFAULT_MAX_TOKENS, json_schema: dict | None = None,
                 seed: int | None = None) -> LLMResult: ...


def extract_json(text: str) -> Any:
    """Parse JSON from model text, tolerating code fences and surrounding prose."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    try:
        return json.loads(t)
    except ValueError:
        pass
    start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
    if start < 0:
        return None
    for end in range(len(t), start, -1):
        if t[end - 1] in "}]":
            try:
                return json.loads(t[start:end])
            except ValueError:
                continue
    return None


def schema_instruction(schema: dict) -> str:
    return ("Respond with ONLY a single JSON object (no prose, no code fences) that conforms to this JSON schema:\n"
            + json.dumps(schema, separators=(",", ":")))


class HTTPClient:
    """Shared behaviour; subclasses implement build_request / parse_response."""
    provider = "base"
    max_attempts = 3
    backoff_s = 1.0
    timeout_s = 60.0

    def __init__(self, id: str, model: str, base_url: str | None = None, api_key: str | None = None,
                 price_in: float | None = None, price_out: float | None = None) -> None:
        self.id, self.model, self.base_url = id, model, base_url
        self._api_key = api_key
        self.price_in, self.price_out = price_in, price_out    # USD per 1M tokens

    # -- to be provided by providers ------------------------------------
    def build_request(self, messages: list[dict], system: str | None, temperature: float, max_tokens: int,
                      json_schema: dict | None, seed: int | None) -> tuple[str, dict, dict]:
        raise NotImplementedError

    def parse_response(self, data: dict) -> tuple[str, int | None, int | None]:
        raise NotImplementedError

    # -- shared ---------------------------------------------------------
    def _scrub(self, msg: str) -> str:
        return msg.replace(self._api_key, "***") if self._api_key else msg

    def _cost(self, pt: int | None, ct: int | None) -> float | None:
        if self.price_in is None or self.price_out is None or pt is None or ct is None:
            return 0.0 if self.price_in == 0 and self.price_out == 0 else None
        return (pt * self.price_in + ct * self.price_out) / 1e6

    def generate(self, messages: list[dict], *, system: str | None = None, temperature: float = 0.0,
                 max_tokens: int = DEFAULT_MAX_TOKENS, json_schema: dict | None = None,
                 seed: int | None = None) -> LLMResult:
        key = cache.make_key(self.provider, self.model, self.base_url, messages, system, temperature, max_tokens,
                             json_schema, seed)
        hit = cache.get(key)
        if hit is not None:
            return LLMResult(**{**hit, "cached": True})
        t0 = time.time()
        res = LLMResult(model=self.model, provider=self.provider)
        try:
            url, headers, body = self.build_request(messages, system, temperature, max_tokens, json_schema, seed)
            data = self._with_retries(url, headers, body)
            res.text, res.prompt_tokens, res.completion_tokens = self.parse_response(data)
            res.cost_usd = self._cost(res.prompt_tokens, res.completion_tokens)
            if json_schema is not None:
                res.parsed = extract_json(res.text)
        except Exception as e:  # noqa: BLE001 - every failure becomes a reported error, never a crash
            res.error = self._scrub(f"{type(e).__name__}: {e}")
        res.latency_s = round(time.time() - t0, 4)
        if res.error is None:
            cache.put(key, res.to_dict())
        return res

    def _with_retries(self, url: str, headers: dict, body: dict) -> dict:
        last: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                return post_json(url, headers, body, self.timeout_s)
            except HTTPFailure as e:
                last = e
                if not e.retryable or attempt == self.max_attempts - 1:
                    break
                time.sleep(min(30.0, e.retry_after if e.retry_after is not None else self.backoff_s * 2 ** attempt))
        assert last is not None
        raise last
