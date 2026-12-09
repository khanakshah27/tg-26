"""Provider-agnostic LLM layer (no vendor SDKs, stdlib HTTP only)."""
from .base import LLMClient, LLMResult
from .registry import active_id, available_models, get_client, set_active

__all__ = ["LLMClient", "LLMResult", "get_client", "available_models", "active_id", "set_active"]
