"""Model registry: reads ``llm_models.yaml`` and builds clients.

``available_models()`` reports reachability without making paid calls: Ollama is pinged
(``/api/tags``), hosted providers are checked for a key in the environment only.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from ..config import ROOT
from .base import HTTPClient, LLMClient
from .http import HTTPFailure

CONFIG_PATHS = [ROOT / "llm_models.yaml", ROOT / "llm_models.yml", ROOT / "llm_models.json"]
DEFAULT_MODEL = "mock-grounded"
_active: str | None = None


@dataclass
class ModelSpec:
    id: str
    provider: str                       # ollama | openai | gemini | anthropic | mock
    model: str
    tier: str = "llm"                   # llm | slm
    base_url: str | None = None
    api_key_env: str | None = None
    price_in: float | None = None       # USD per 1M input tokens
    price_out: float | None = None
    enabled: bool = True
    behaviours: list[str] = field(default_factory=list)   # mock only
    note: str = ""


def load_specs(path=None) -> list[ModelSpec]:
    paths = [path] if path else CONFIG_PATHS
    for p in paths:
        if p and os.path.exists(p):
            text = open(p, encoding="utf-8").read()
            if str(p).endswith(".json"):
                raw = json.loads(text)
            else:
                import yaml  # lazy: only needed when a YAML config is used
                raw = yaml.safe_load(text)
            items = raw.get("models", raw) if isinstance(raw, dict) else raw
            return [ModelSpec(**m) for m in items]
    return [ModelSpec("mock-grounded", "mock", "mock-grounded", "slm", note="built-in offline model")]


def spec_for(model_id: str, path=None) -> ModelSpec:
    for s in load_specs(path):
        if s.id == model_id:
            return s
    raise KeyError(f"unknown model id '{model_id}' (see llm_models.yaml)")


def _key(spec: ModelSpec) -> str | None:
    return os.environ.get(spec.api_key_env) if spec.api_key_env else None


def get_client(model_id: str | None = None, path=None) -> LLMClient:
    spec = spec_for(model_id or active_id(), path)
    if spec.provider == "mock":
        from .mock import MockClient
        return MockClient(spec.id, spec.model, spec.behaviours)
    kw = dict(id=spec.id, model=spec.model, base_url=spec.base_url)
    price = dict(price_in=spec.price_in, price_out=spec.price_out)
    if spec.provider == "ollama":
        from .ollama import OllamaClient
        return OllamaClient(**kw)
    key = _key(spec)
    if spec.provider == "openai":
        from .openai_compat import OpenAICompatClient
        return OpenAICompatClient(**kw, api_key=key, **price)
    if spec.provider == "gemini":
        from .gemini import GeminiClient
        return GeminiClient(**kw, api_key=key, **price)
    if spec.provider == "anthropic":
        from .anthropic import AnthropicClient
        return AnthropicClient(**kw, api_key=key, **price)
    raise ValueError(f"unknown provider '{spec.provider}'")


def check(spec: ModelSpec) -> tuple[bool, str]:
    """(available, reason). No paid calls: key presence and local pings only."""
    if spec.provider == "mock":
        return True, "offline mock model (not a real LLM)"
    if spec.provider == "ollama":
        from .ollama import list_installed
        try:
            names = list_installed(spec.base_url)
        except HTTPFailure as e:
            return False, f"Ollama not reachable ({e})"
        base = spec.model.split(":")[0]
        if spec.model in names or (":" not in spec.model and any(n.split(":")[0] == base for n in names)):
            return True, "installed in Ollama"
        return False, f"model not installed (run: ollama pull {spec.model})"
    if spec.api_key_env and not os.environ.get(spec.api_key_env):
        return False, f"{spec.api_key_env} is not set"
    if spec.provider == "openai" and spec.base_url and not spec.api_key_env:
        from .http import get_json
        try:
            get_json(spec.base_url.rstrip("/") + "/models", timeout=1.5)
            return True, "server reachable"
        except HTTPFailure as e:
            return False, f"server not reachable ({e})"
    return True, "API key present (not verified until first call)"


def available_models(path=None) -> list[dict]:
    out = []
    for s in load_specs(path):
        ok, why = check(s) if s.enabled else (False, "disabled in config")
        out.append({"id": s.id, "provider": s.provider, "model": s.model, "tier": s.tier, "enabled": s.enabled,
                    "available": ok, "reason": why, "mock": s.provider == "mock", "note": s.note})
    return out


def active_id() -> str:
    return _active or os.environ.get("TRUSTGUARD_LLM_MODEL") or DEFAULT_MODEL


def set_active(model_id: str) -> None:
    global _active
    spec_for(model_id)
    _active = model_id
