"""Anthropic Messages API (plain HTTP, no SDK)."""
from __future__ import annotations

from .base import HTTPClient, schema_instruction

ANTHROPIC_URL = "https://api.anthropic.com/v1"


class AnthropicClient(HTTPClient):
    provider = "anthropic"

    def __init__(self, id: str, model: str, base_url: str | None = None, api_key: str | None = None, **kw) -> None:
        super().__init__(id, model, (base_url or ANTHROPIC_URL).rstrip("/"), api_key, **kw)

    def build_request(self, messages, system, temperature, max_tokens, json_schema, seed):
        sys_text = system or ""
        if json_schema is not None:
            sys_text = (sys_text + "\n\n" + schema_instruction(json_schema)).strip()
        body: dict = {"model": self.model, "max_tokens": max_tokens, "temperature": temperature, "messages": list(messages)}
        if sys_text:
            body["system"] = sys_text
        headers = {"x-api-key": self._api_key or "", "anthropic-version": "2023-06-01"}
        return f"{self.base_url}/messages", headers, body        # the API has no seed parameter

    def parse_response(self, data):
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage") or {}
        return text, u.get("input_tokens"), u.get("output_tokens")
