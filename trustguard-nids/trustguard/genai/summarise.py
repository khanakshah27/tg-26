"""Incident / batch summariser.

Input is ONLY the structured ``process_batch`` record and the audit lines of that round: no
free-form facts.  The LLM output is checked against the record (deterministic fact checks);
if it contradicts the record the deterministic template summary is used instead.
"""
from __future__ import annotations

import re

from ..config import FEATURE_PLAIN
from ..llm.promptfmt import pack

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"},
                   "key_facts": {"type": "array", "items": {"type": "object", "properties": {
                       "field": {"type": "string"}, "value": {}}, "required": ["field", "value"]}},
                   "review_items": {"type": "array", "items": {"type": "string"}}},
    "required": ["summary", "key_facts", "review_items"],
}
INSTRUCTION_VARIANTS = [(
    "Write a short plain-language report (at most 90 words) for a non-expert about this batch of network training data: "
    "what changed, the Judge's verdict, how many samples were held and rescued, whether a hidden trigger was found, "
    "the model version now in use, and what a person should review. Use ONLY facts and numbers in the case block; do not add "
    "anything else. Also return key_facts as {field, value} pairs copied exactly from the record."
),
    ("Summarise the batch record in the case block for a non-expert in under 90 words: what changed, the Judge's verdict, how many samples were held "
     "and rescued, whether a hidden trigger was found, the model version in use, and what a person should check. Do not add any fact or number that "
     "is not in the record. Return key_facts as {field, value} pairs copied exactly from the record."),
    ("Write an incident note (plain language, at most 90 words) from the case block only. Cover the verdict, held/rescued counts, trigger finding, "
     "update outcome, model version and follow-up items. No outside facts. Provide key_facts as exact {field, value} copies from the record."),
]
INSTRUCTIONS = INSTRUCTION_VARIANTS[0]
VERDICT_NAMES = ("STABLE", "BENIGN_DRIFT", "POISONING_SUSPECTED", "MIXED")


def batch_record(info: dict, audit: list[dict]) -> dict:
    """Flatten the structured process_batch output (+ this round's audit lines) into the summariser input."""
    judge, upd = info["judge"], info["update"]
    trig = judge.get("trigger") or {}
    return {
        "round": info["round"], "n": info["n"], "verdict": info["verdict"], "meaning": info["meaning"],
        "shift_strength": round(info["shift_strength"], 2), "poison_score": round(info["poison_score"], 2),
        "n_quarantined": info["n_quarantined"], "n_accepted": info["n_accepted"], "n_rescued": info["n_rescued"],
        "ti_supported": info["ti"]["supported"], "ti_contradicted": info["ti"]["contradicted"],
        "ti_inconclusive": info["ti"]["inconclusive"],
        "update_status": upd["status"], "update_reason": upd["reason"], "model_version": info["model_version"],
        "val_f1_before": round(upd["val_f1_before"], 3), "val_f1_after": round(upd["val_f1_after"], 3),
        "trigger_found": bool(trig.get("found")),
        "trigger_features": [FEATURE_PLAIN.get(f, f) for f in (trig.get("features") or {})],
        "shifted_features": [s["label"] for s in judge.get("shifted_features", [])],
        "audit": [{"agent": a["agent"], "event": a["event"]} for a in audit if a["round"] == info["round"]],
    }


def template_summary(r: dict) -> dict:
    parts = [f"Round {r['round']}: {r['meaning']}",
             f"{r['n_quarantined']} of {r['n']} samples were held back and {r['n_rescued']} unusual-but-genuine ones were rescued by threat intelligence.",
             {"committed": f"The model was updated and is now version {r['model_version']}.",
              "rejected": f"The proposed update failed the safety checks and was rolled back; the model stays at version {r['model_version']}.",
              "held": f"The whole batch was put on hold; the model stays at version {r['model_version']}.",
              "skipped": f"Nothing was safe enough to learn from; the model stays at version {r['model_version']}."}[r["update_status"]]]
    if r["trigger_found"]:
        parts.append("A hidden trigger pattern was found in the new data.")
    review = ["Review the quarantine inbox."] if r["n_quarantined"] else []
    return {"summary": " ".join(parts), "review_items": review,
            "key_facts": [{"field": "verdict", "value": r["verdict"]}, {"field": "n_quarantined", "value": r["n_quarantined"]},
                          {"field": "update_status", "value": r["update_status"]}]}


def check_summary(out, r: dict) -> dict:
    """Deterministic fact checks of an LLM summary against the record."""
    if not isinstance(out, dict) or not isinstance(out.get("summary"), str) or not isinstance(out.get("key_facts"), list):
        return {"valid": False, "factuality": 0.0, "problems": ["not valid structured output"]}
    problems: list[str] = []
    text = out["summary"]
    bad_facts = [f for f in out["key_facts"] if isinstance(f, dict) and f.get("field") in r and f.get("value") != r[f["field"]]]
    if bad_facts:
        problems.append(f"key fact(s) contradict the record: {', '.join(str(f['field']) for f in bad_facts)}")
    allowed = {str(r[k]) for k in ("round", "n", "n_quarantined", "n_accepted", "n_rescued", "model_version",
                                  "ti_supported", "ti_contradicted", "ti_inconclusive")}
    allowed |= {str(round(r["shift_strength"] * 100)), str(round(r["poison_score"] * 100))}
    bad_nums = [x for x in re.findall(r"(?<![\w.])\d+(?![\w.]*\d)", text) if x not in allowed]
    if bad_nums:
        problems.append(f"number(s) not in the record: {', '.join(sorted(set(bad_nums)))}")
    named = [v for v in VERDICT_NAMES if v in text or v.replace("_", " ").lower() in text.lower()]
    if any(v != r["verdict"] for v in named):
        problems.append("names a different verdict than the Judge's")
    st = r["update_status"]
    if st != "committed" and re.search(r"\b(model|detector) (was|has been) updated\b", text, re.I) and not re.search(r"not|rolled back|rejected", text, re.I):
        problems.append("claims an update that did not happen")
    if st == "committed" and re.search(r"rolled back|rejected", text, re.I):
        problems.append("claims a rollback that did not happen")
    if r["trigger_found"] is False and re.search(r"hidden trigger|back ?door", text, re.I) and not re.search(r"no |not |without", text, re.I):
        problems.append("mentions a trigger that was not found")
    checks = 5
    return {"valid": True, "factuality": max(0.0, 1 - len(problems) / checks), "problems": problems}


def summarise(record: dict, client=None, *, temperature: float = 0.0, seed: int | None = None, variant: int = 0) -> dict:
    base = {"record": record}
    if client is None:
        return {**base, **template_summary(record), "source": "template", "factuality": 1.0, "problems": []}
    res = client.generate([{"role": "user", "content": pack("summarise", INSTRUCTION_VARIANTS[variant % len(INSTRUCTION_VARIANTS)], {"batch_record": record})}],
                          temperature=temperature, json_schema=SUMMARY_SCHEMA, seed=seed, max_tokens=500)
    meta = {"model": res.model, "provider": res.provider, "mock": res.provider == "mock", "latency_s": res.latency_s,
            "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "cost_usd": res.cost_usd}
    if res.error:
        return {**base, **meta, **template_summary(record), "source": "template (LLM unavailable)", "factuality": 1.0,
                "problems": [res.error]}
    chk = check_summary(res.parsed, record)
    if not chk["valid"] or chk["factuality"] < 1.0:
        return {**base, **meta, **template_summary(record), "source": "template (LLM summary failed fact check)",
                "factuality": chk["factuality"], "problems": chk["problems"], "rejected_llm_summary": (res.text or "")[:600]}
    return {**base, **meta, "summary": res.parsed["summary"], "key_facts": res.parsed["key_facts"],
            "review_items": [str(x) for x in res.parsed["review_items"]], "source": "llm", "factuality": 1.0, "problems": []}
