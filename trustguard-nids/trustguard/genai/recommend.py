"""Recommendation engine: the LLM *selects and justifies* actions from a fixed catalogue.

Code validates every action against the catalogue and the live system state.  Recommendations
are suggestions only: nothing in this module (or anywhere in the system) executes them.
"""
from __future__ import annotations

from ..llm.promptfmt import pack

CATALOGUE: dict[str, str] = {
    "REVIEW_QUARANTINE": "Look through the samples held back in the quarantine inbox and release or discard them.",
    "ROLLBACK_TO_VERSION": "Return the detector to an earlier saved model version.",
    "BLOCK_SOURCE_REVIEW": "Review (and possibly block) the sources that sent the suspicious training data.",
    "RETRAIN_ON_NEW_DRIFT": "Adapt the detector to the new traffic pattern using the trusted part of the new data.",
    "REFRESH_THREAT_FEED": "Re-fetch the threat-intelligence feeds and re-check entry trust.",
    "QUARANTINE_KB_ENTRY": "Pull a suspicious threat-library entry out of use until an analyst reviews it.",
    "NO_ACTION": "Nothing needs doing right now.",
}

ACTION_SCHEMA = {
    "type": "object",
    "properties": {"actions": {"type": "array", "items": {"type": "object", "properties": {
        "action": {"type": "string"}, "priority": {"type": "integer"}, "target": {},
        "justification": {"type": "string"}}, "required": ["action", "priority", "justification"]}}},
    "required": ["actions"],
}

INSTRUCTION_VARIANTS = [(
    "You advise a network-security analyst. Choose actions ONLY from the catalogue and give each a one-sentence "
    "justification grounded in the state. Use 'target' for ROLLBACK_TO_VERSION (a version number from state.versions) "
    "and QUARANTINE_KB_ENTRY (an id from state.kb_flagged_ids); otherwise null. priority 1 = most urgent. "
    "If nothing is wrong choose only NO_ACTION. You only suggest; you never execute."
),
    ("Recommend next steps for the analyst, using only actions from the catalogue and facts from the state. Return JSON {actions: [{action, priority, target, "
     "justification}]}. target is a version number from state.versions for ROLLBACK_TO_VERSION, an id from state.kb_flagged_ids for QUARANTINE_KB_ENTRY, else null. "
     "priority 1 is most urgent. If the state shows nothing wrong, answer NO_ACTION only. You advise; you do not act."),
    ("Given the system state, pick and rank actions from the fixed catalogue with one-sentence justifications. Only use targets that exist in the state "
     "(versions / kb_flagged_ids). Prefer NO_ACTION when nothing needs attention. These are suggestions for a human; nothing will be executed."),
]
INSTRUCTIONS = INSTRUCTION_VARIANTS[0]


def build_state(record: dict, versions: list[int], kb_flagged: list[str], quarantine_pending: int) -> dict:
    """The structured system state the recommender (and its validator) may rely on."""
    return {"verdict": record["verdict"], "update_status": record["update_status"], "trigger_found": record["trigger_found"],
            "n_quarantined": record["n_quarantined"], "shift_strength": record["shift_strength"],
            "poison_score": record["poison_score"], "model_version": record["model_version"],
            "versions": versions, "kb_flagged_ids": kb_flagged, "quarantine_pending": quarantine_pending}


def rule_based_actions(state: dict) -> list[dict]:
    """The reference policy (also the offline fallback)."""
    acts: list[dict] = []
    poison = state["verdict"] in ("POISONING_SUSPECTED", "MIXED")
    drift = state["verdict"] in ("BENIGN_DRIFT", "MIXED")
    prev = [v for v in state["versions"] if v < state["model_version"]]
    if poison and state["update_status"] == "committed" and state["trigger_found"] and prev:
        acts.append({"action": "ROLLBACK_TO_VERSION", "target": max(prev),
                     "justification": "A hidden trigger was found but an update was still committed; return to the last earlier version."})
    if state["quarantine_pending"] > 0:
        acts.append({"action": "REVIEW_QUARANTINE", "target": None,
                     "justification": f"{state['quarantine_pending']} samples are held and need a human decision."})
    if poison and (state["trigger_found"] or state["n_quarantined"] > 0):
        acts.append({"action": "BLOCK_SOURCE_REVIEW", "target": None,
                     "justification": "The suspicious data came from somewhere; check its source before accepting more from it."})
    if drift and state["update_status"] != "committed":
        acts.append({"action": "RETRAIN_ON_NEW_DRIFT", "target": None,
                     "justification": "Traffic has genuinely changed but the model was not updated."})
    for eid in state["kb_flagged_ids"][:3]:
        acts.append({"action": "QUARANTINE_KB_ENTRY", "target": eid,
                     "justification": "This threat-library entry failed trust checks and should stay out of use."})
    if state["kb_flagged_ids"]:
        acts.append({"action": "REFRESH_THREAT_FEED", "target": None,
                     "justification": "Library entries failed trust checks; re-fetch the authoritative feeds."})
    if not acts:
        acts.append({"action": "NO_ACTION", "target": None, "justification": "The batch looked normal and nothing is waiting for review."})
    return [{**a, "priority": i + 1} for i, a in enumerate(acts)]


def validate_actions(actions, state: dict) -> tuple[list[dict], list[dict]]:
    """(valid, rejected-with-reason). Checks catalogue membership and consistency with the state."""
    valid: list[dict] = []
    rejected: list[dict] = []
    seen: set = set()
    for a in actions if isinstance(actions, list) else []:
        name, tgt = a.get("action") if isinstance(a, dict) else None, (a.get("target") if isinstance(a, dict) else None)
        why = None
        if name not in CATALOGUE:
            why = "not in the action catalogue"
        elif name == "ROLLBACK_TO_VERSION" and (tgt not in state["versions"] or tgt == state["model_version"]):
            why = f"version {tgt} does not exist or is already current"
        elif name == "QUARANTINE_KB_ENTRY" and tgt not in state["kb_flagged_ids"]:
            why = f"entry {tgt} is not flagged by trust scoring"
        elif name == "REVIEW_QUARANTINE" and state["quarantine_pending"] <= 0:
            why = "nothing is in the quarantine inbox"
        elif name == "RETRAIN_ON_NEW_DRIFT" and state["shift_strength"] < 0.25:
            why = "no drift was detected"
        elif name == "BLOCK_SOURCE_REVIEW" and not (state["trigger_found"] or state["n_quarantined"] > 0):
            why = "no suspicious data to trace"
        elif (name, tgt) in seen:
            why = "duplicate"
        if why:
            rejected.append({"action": name, "target": tgt, "reason": why})
            continue
        seen.add((name, tgt))
        valid.append({"action": name, "target": tgt if name in ("ROLLBACK_TO_VERSION", "QUARANTINE_KB_ENTRY") else None,
                      "priority": int(a.get("priority", 99)) if isinstance(a.get("priority"), int) else 99,
                      "justification": str(a.get("justification", ""))[:300]})
    if any(v["action"] == "NO_ACTION" for v in valid) and len(valid) > 1:
        rejected += [{"action": "NO_ACTION", "target": None, "reason": "contradicts the other actions"}]
        valid = [v for v in valid if v["action"] != "NO_ACTION"]
    valid.sort(key=lambda v: v["priority"])
    return [{**v, "priority": i + 1, "what": CATALOGUE[v["action"]]} for i, v in enumerate(valid)], rejected


def recommend(state: dict, client=None, *, temperature: float = 0.0, seed: int | None = None, variant: int = 0) -> dict:
    """Validated recommendations. Falls back to the rule-based policy if the LLM fails or returns nothing valid."""
    ref = [{**a, "what": CATALOGUE[a["action"]]} for a in rule_based_actions(state)]
    base = {"executed": False, "note": "Suggestions only; nothing is executed automatically.", "reference": ref}
    if client is None:
        return {**base, "source": "rule-based", "actions": ref, "rejected": []}
    res = client.generate([{"role": "user", "content": pack("recommend", INSTRUCTION_VARIANTS[variant % len(INSTRUCTION_VARIANTS)], {"state": state, "catalogue": list(CATALOGUE)})}],
                          temperature=temperature, json_schema=ACTION_SCHEMA, seed=seed, max_tokens=600)
    meta = {"model": res.model, "provider": res.provider, "mock": res.provider == "mock", "latency_s": res.latency_s,
            "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "cost_usd": res.cost_usd}
    if res.error or not isinstance(res.parsed, dict):
        return {**base, **meta, "source": "rule-based (LLM unavailable or invalid output)", "actions": ref, "rejected": [],
                "reason": res.error or "output was not valid JSON"}
    valid, rejected = validate_actions(res.parsed.get("actions"), state)
    if not valid:
        return {**base, **meta, "source": "rule-based (LLM output had no valid action)", "actions": ref, "rejected": rejected}
    return {**base, **meta, "source": "llm", "actions": valid, "rejected": rejected}


def appropriateness(actions: list[dict], state: dict) -> dict:
    """Compare LLM actions with the rule-based reference (set overlap on action names)."""
    got = {a["action"] for a in actions}
    ref = {a["action"] for a in rule_based_actions(state)}
    inter = len(got & ref)
    return {"precision": inter / len(got) if got else 0.0, "recall": inter / len(ref) if ref else 1.0,
            "exact": got == ref}
