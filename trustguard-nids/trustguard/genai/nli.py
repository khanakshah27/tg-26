"""Optional NLI-based claim entailment (graceful degradation: returns None when no model is available).

Uses a cross-encoder NLI model through ``sentence-transformers`` if installed (``TRUSTGUARD_NLI_MODEL``, default
cross-encoder/nli-deberta-v3-small). The rule-based check in ``validate.py`` is always available and remains the default."""
from __future__ import annotations

import os

_model = None
_tried = False


def _load():
    global _model, _tried
    if not _tried:
        _tried = True
        try:
            from sentence_transformers import CrossEncoder      # lazy: optional dependency
            _model = CrossEncoder(os.environ.get("TRUSTGUARD_NLI_MODEL", "cross-encoder/nli-deberta-v3-small"))
        except Exception:                                       # noqa: BLE001
            _model = None
    return _model


def available() -> bool:
    return _load() is not None


def entails(premise: str, claim: str) -> float | None:
    """Probability-like entailment score in [0, 1], or None when no NLI model is available."""
    m = _load()
    if m is None:
        return None
    import numpy as np
    logits = np.asarray(m.predict([(premise, claim)]))[0]
    e = np.exp(logits - logits.max())
    return float((e / e.sum())[1])          # label order of this cross-encoder family: contradiction, entailment, neutral
