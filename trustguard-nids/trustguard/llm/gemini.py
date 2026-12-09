"""Google Gemini via the REST generateContent endpoint."""
from __future__ import annotations

from .base import HTTPClient

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiClient(HTTPClient):
    provider = "gemini"

    def __init__(self, id: str, model: str, base_url: str | None = None, api_key: str | None = None, **kw) -> None:
        super().__init__(id, model, (base_url or GEMINI_URL).rstrip("/"), api_key, **kw)

    def build_request(self, messages, system, temperature, max_tokens, json_schema, seed):
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages]
        cfg: dict = {"temperature": temperature, "maxOutputTokens": max_tokens}
        if seed is not None:
            cfg["seed"] = seed
        if json_schema is not None:
            cfg["responseMimeType"] = "application/json"
        body: dict = {"contents": contents, "generationConfig": cfg}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        # key goes in a header, never in the URL, so it cannot leak into logs
        return f"{self.base_url}/models/{self.model}:generateContent", {"x-goog-api-key": self._api_key or ""}, body

    def parse_response(self, data):
        cands = data.get("candidates") or []
        parts = (cands[0].get("content", {}).get("parts", []) if cands else [])
        u = data.get("usageMetadata") or {}
        return "".join(p.get("text", "") for p in parts), u.get("promptTokenCount"), u.get("candidatesTokenCount")
