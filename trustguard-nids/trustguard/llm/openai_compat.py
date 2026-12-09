"""OpenAI API and any OpenAI-compatible server (LM Studio, vLLM, llama.cpp server, ...)."""
from __future__ import annotations

from .base import HTTPClient, schema_instruction

OPENAI_URL = "https://api.openai.com/v1"


class OpenAICompatClient(HTTPClient):
    provider = "openai"

    def __init__(self, id: str, model: str, base_url: str | None = None, api_key: str | None = None, **kw) -> None:
        super().__init__(id, model, (base_url or OPENAI_URL).rstrip("/"), api_key, **kw)

    def build_request(self, messages, system, temperature, max_tokens, json_schema, seed):
        sys_text = system or ""
        if json_schema is not None:
            sys_text = (sys_text + "\n\n" + schema_instruction(json_schema)).strip()
        msgs = ([{"role": "system", "content": sys_text}] if sys_text else []) + list(messages)
        body: dict = {"model": self.model, "messages": msgs, "temperature": temperature}
        # the hosted OpenAI API uses max_completion_tokens; most compatible servers still expect max_tokens
        body["max_completion_tokens" if self.base_url == OPENAI_URL else "max_tokens"] = max_tokens
        if seed is not None:
            body["seed"] = seed
        if json_schema is not None:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        return f"{self.base_url}/chat/completions", headers, body

    def parse_response(self, data):
        text = data["choices"][0]["message"].get("content") or ""
        u = data.get("usage") or {}
        return text, u.get("prompt_tokens"), u.get("completion_tokens")
