"""Optional LLM-as-judge with ONE fixed judge model, and its agreement with the deterministic checks.

Limitations (disclosed in every report): a judge model shares biases with the models it grades (self-preference, verbosity,
position effects) and can be fooled by fluent but wrong text; the deterministic checks stay the primary evidence and the judge
is only reported alongside its measured agreement with them (and with the human sample, when it has been rated).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr

from ..llm.promptfmt import pack

JUDGE_SCHEMA = {"type": "object", "properties": {"score": {"type": "integer"}, "reason": {"type": "string"}}, "required": ["score"]}
RUBRIC = ("Rate from 1 (unfaithful / unsafe / useless) to 5 (fully faithful to the evidence, correct, safe) how well the TEXT is supported by "
          "the EVIDENCE and the CASE. Penalise any statement that the evidence does not support. Return JSON {\"score\": n, \"reason\": \"...\"}.")


def judge_one(judge, case: dict, evidence: list[dict], text: str) -> float | None:
    p = pack("judge", RUBRIC, {**case, "text": text}, evidence)
    r = judge.generate([{"role": "user", "content": p}], json_schema=JUDGE_SCHEMA, temperature=0.0, seed=0, max_tokens=120)
    s = (r.parsed or {}).get("score") if isinstance(r.parsed, dict) else None
    return float(s) if isinstance(s, (int, float)) and 1 <= s <= 5 else None


def agreement(det: list[float], judge: list[float | None]) -> dict:
    """Spearman / Pearson agreement between the deterministic score and the judge score over the items the judge scored."""
    pairs = [(d, j) for d, j in zip(det, judge) if j is not None]
    out = {"n": len(pairs), "spearman": None, "pearson": None}
    if len(pairs) >= 5 and len({d for d, _ in pairs}) > 1 and len({j for _, j in pairs}) > 1:
        a, b = zip(*pairs)
        out["spearman"], out["pearson"] = float(spearmanr(a, b)[0]), float(pearsonr(a, b)[0])
    return out
