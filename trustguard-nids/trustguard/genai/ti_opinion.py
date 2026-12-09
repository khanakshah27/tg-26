"""LLM second opinion for the Threat-Intel validator (advisory unless config says ensemble)."""
from __future__ import annotations

from ..intel.vocab import INDICATORS, NORMAL_QUERY
from ..llm.promptfmt import pack
from .rag import evidence_payload

VERDICT_SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string"}, "reasons": {"type": "array", "items": {"type": "string"}},
                                                  "evidence_ids": {"type": "array", "items": {"type": "string"}}},
                  "required": ["verdict", "reasons", "evidence_ids"]}
INSTRUCTION_VARIANTS = [(
    "Decide whether the retrieved evidence SUPPORTS, is INCONCLUSIVE about, or CONTRADICTS the proposed label for a network flow "
    "with the given behavioural indicators. Only a 'Benign' label can be CONTRADICTED (when the evidence clearly describes the "
    "behaviour as malicious); never condemn an attack label for lack of evidence. Return verdict as one of "
    "SUPPORTED, INCONCLUSIVE, CONTRADICTED, with short reasons and the evidence ids you relied on."
),
    ("Judge the proposed label for the flow in the case block against the evidence list. Answer SUPPORTED if the evidence agrees, CONTRADICTED only if the "
     "label is Benign and the evidence clearly describes the behaviour as malicious, otherwise INCONCLUSIVE. Absence of evidence never contradicts an attack label. "
     "Return JSON with verdict, reasons and the ids you used."),
    ("Is the label correct? Compare the flow's behavioural indicators with the retrieved evidence and return JSON {verdict, reasons, evidence_ids}, where verdict is "
     "SUPPORTED, INCONCLUSIVE or CONTRADICTED. Only a Benign label can be CONTRADICTED; do not condemn attack labels for lack of evidence."),
]
INSTRUCTIONS = INSTRUCTION_VARIANTS[0]
CODES = {"SUPPORTED": 0, "INCONCLUSIVE": 1, "CONTRADICTED": 2}


def second_opinion(retriever, keys: list[str], label_name: str, client, *, temperature: float = 0.0, seed: int | None = None, variant: int = 0) -> dict:
    q = " ".join(INDICATORS[k][0] for k in keys) if keys else NORMAL_QUERY
    hits = retriever.search(q, k=6, min_rel=0.06)           # already trust-filtered when the retriever is in trust mode
    payload = evidence_payload(hits)
    case = {"proposed_label": label_name, "indicators": [INDICATORS[k][1] for k in keys]}
    res = client.generate([{"role": "user", "content": pack("ti_verdict", INSTRUCTION_VARIANTS[variant % len(INSTRUCTION_VARIANTS)], case, payload)}],
                          temperature=temperature, json_schema=VERDICT_SCHEMA, seed=seed, max_tokens=400)
    out = {"model": res.model, "provider": res.provider, "mock": res.provider == "mock", "latency_s": res.latency_s,
           "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "cost_usd": res.cost_usd}
    p = res.parsed
    if res.error or not isinstance(p, dict) or str(p.get("verdict", "")).upper() not in CODES:
        return {**out, "valid": False, "code": CODES["INCONCLUSIVE"], "verdict": "INVALID", "reasons": [res.error or "invalid output"], "evidence_ids": []}
    ids = {h.entry.id for h in hits}
    cited = [i for i in p.get("evidence_ids", []) if i in ids]
    v = str(p["verdict"]).upper()
    if label_name != "Benign" and v == "CONTRADICTED":      # rule shared with the deterministic validator
        v = "INCONCLUSIVE"
    return {**out, "valid": True, "code": CODES[v], "verdict": v, "reasons": [str(r) for r in p.get("reasons", [])][:3], "evidence_ids": cited}
