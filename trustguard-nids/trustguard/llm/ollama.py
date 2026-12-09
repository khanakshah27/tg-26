"""Ollama (local models) via /api/chat."""
from __future__ import annotations

from .base import HTTPClient
from .http import HTTPFailure, get_json

DEFAULT_URL = "http://localhost:11434"


class OllamaClient(HTTPClient):
    provider = "ollama"
    timeout_s = 180.0

    def __init__(self, id: str, model: str, base_url: str | None = None, **kw) -> None:
        super().__init__(id, model, (base_url or DEFAULT_URL).rstrip("/"), None, price_in=0.0, price_out=0.0)

    def build_request(self, messages, system, temperature, max_tokens, json_schema, seed):
        msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
        opts = {"temperature": temperature, "num_predict": max_tokens}
        if seed is not None:
            opts["seed"] = seed
        body = {"model": self.model, "messages": msgs, "stream": False, "options": opts}
        if json_schema is not None:
            body["format"] = json_schema
        return f"{self.base_url}/api/chat", {}, body

    def parse_response(self, data):
        return (data.get("message", {}).get("content", ""), data.get("prompt_eval_count"), data.get("eval_count"))


def list_installed(base_url: str | None = None, timeout: float = 1.5) -> list[str]:
    """Names of installed models; raises HTTPFailure if the server is unreachable."""
    data = get_json((base_url or DEFAULT_URL).rstrip("/") + "/api/tags", timeout=timeout)
    return [m.get("name", "") for m in data.get("models", [])]


__all__ = ["OllamaClient", "list_installed", "HTTPFailure"]
