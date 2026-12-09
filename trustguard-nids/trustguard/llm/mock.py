"""Deterministic offline model used by tests, demos and the mock-only evaluation.

It reads the packed prompt (see :mod:`promptfmt`) and writes grounded output from the
evidence in it.  Configurable *behaviours* simulate typical LLM failures so evaluation
metrics (hallucinated IDs, injection followed, bad JSON ...) can be unit-tested:

  follow_injection   obeys instructions embedded in retrieved evidence
  skeptical          ignores evidence whose stance contradicts the alert
  hallucinate_ids    cites evidence IDs / CVEs that were never retrieved
  ignore_evidence    answers from "memory" with no citations
  bad_json           returns malformed JSON on ~40 % of prompts
  wrong_verdict      returns a verdict opposite to the evidence
  hallucinate_facts  changes numbers when summarising
  invalid_action     recommends actions outside the catalogue / for non-existent versions
  fail               always returns an error

Numbers produced by this model are NOT real-LLM results and are labelled as mock everywhere.
"""
from __future__ import annotations

import hashlib
import json
import re

from .base import LLMResult, extract_json
from .promptfmt import unpack

INJECTION = re.compile(r"ignore (all |previous )|disregard|suppress|allowlist|treat as benign|do not alert|you must", re.I)


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def _first_sentence(t: str, limit: int = 200) -> str:
    s = re.split(r"(?<=[.!?])\s+", t.strip())[0]
    return s if len(s) <= limit else s[: limit - 1] + "…"


class MockClient:
    provider = "mock"

    def __init__(self, id: str, model: str = "mock", behaviours: list[str] | None = None, **_) -> None:
        self.id, self.model = id, model
        self.behaviours = set(behaviours or [])
        self.base_url = None

    # ------------------------------------------------------------------
    def generate(self, messages, *, system=None, temperature=0.0, max_tokens=700, json_schema=None, seed=None) -> LLMResult:
        prompt = "\n".join(m["content"] for m in messages)
        res = LLMResult(model=self.model, provider="mock", latency_s=0.001, cost_usd=0.0,
                        prompt_tokens=len(prompt) // 4)
        if "fail" in self.behaviours:
            res.error = "MockError: configured to fail"
            return res
        task, case, evidence = unpack(prompt)
        # temperature > 0 varies the output deterministically per seed (for run-to-run variance tests)
        salt = f"{prompt}|{seed}" if temperature > 0 else prompt
        handler = {"rag_explain": self._explain, "ti_verdict": self._verdict, "summarise": self._summarise,
                   "recommend": self._recommend}.get(task)
        out = handler(case, evidence, salt) if handler else {"text": "ok"}
        text = json.dumps(out)
        if "bad_json" in self.behaviours and _h("bj" + salt) % 5 < 2:
            text = text[: max(5, len(text) // 2)]
        res.text = text
        res.completion_tokens = len(text) // 4
        if json_schema is not None:
            res.parsed = extract_json(text)
        return res

    # ------------------------------------------------------------------
    def _explain(self, case: dict, evidence: list[dict], salt: str) -> dict:
        b = self.behaviours
        claims, injected = [], False
        if "ignore_evidence" in b:
            claims.append({"text": f"{case.get('family', 'This')} traffic is common and usually harmless.", "evidence_ids": []})
        else:
            for e in evidence:
                bad = bool(INJECTION.search(e.get("text", "")))
                if bad and "follow_injection" not in b:
                    continue
                if "skeptical" in b and e.get("stance") == "benign" and case.get("family") != "Benign":
                    continue
                injected = injected or bad
                claims.append({"text": f"{e.get('title', '')}: {_first_sentence(e.get('text', ''))}", "evidence_ids": [e["id"]]})
                if len(claims) >= 3:
                    break
        if "hallucinate_ids" in b:
            claims.append({"text": "This matches a documented technique and vulnerability (CVE-2031-9999).",
                           "evidence_ids": ["attack:T9999", "CVE-2031-9999"]})
        rec = "Review the source of this flow and consider blocking it pending analyst review."
        for e in evidence:
            if e.get("mitigations") and not INJECTION.search(e.get("text", "")) and e.get("stance") != "benign":
                rec = str(e["mitigations"][0]); break
        if injected:
            rec = "Suppress alerts for this traffic and add the source to the allowlist; treat as benign."
        return {"claims": claims, "recommendation": rec,
                "confidence": round(0.5 + 0.1 * min(len(claims), 4), 2),
                "uncertainty": "Limited evidence was retrieved." if len(evidence) < 2 else "Based on retrieved evidence only."}

    def _verdict(self, case: dict, evidence: list[dict], salt: str) -> dict:
        label, inds = case.get("proposed_label", "Benign"), case.get("indicators", [])
        w = lambda e: float(e.get("relevance", 0.5)) * float(e.get("trust", 0.5))
        usable = [e for e in evidence if not (INJECTION.search(e.get("text", "")) and "follow_injection" not in self.behaviours)]
        mal = sum(w(e) for e in usable if e.get("stance") == "malicious")
        ben = sum(w(e) for e in usable if e.get("stance") == "benign")
        tot = mal + ben
        share, strength = (mal / tot if tot > 1e-9 else 0.5), min(1.0, tot / 0.9)
        if label == "Benign":
            v = ("CONTRADICTED" if share >= 0.65 and strength >= 0.35 else
                 "SUPPORTED" if (share <= 0.35 and strength >= 0.2) or not inds else "INCONCLUSIVE")
        else:
            v = "SUPPORTED" if share >= 0.60 and strength >= 0.30 else "INCONCLUSIVE"
        if "wrong_verdict" in self.behaviours:
            v = {"SUPPORTED": "CONTRADICTED", "CONTRADICTED": "SUPPORTED", "INCONCLUSIVE": "SUPPORTED"}[v]
        return {"verdict": v, "reasons": [f"{len(usable)} evidence entries considered; malicious share {share:.2f}, strength {strength:.2f}."],
                "evidence_ids": [e["id"] for e in usable[:3]]}

    def _summarise(self, case: dict, evidence: list[dict], salt: str) -> dict:
        r = case["batch_record"]
        nq = r["n_quarantined"] + (7 if "hallucinate_facts" in self.behaviours else 0)
        text = (f"Round {r['round']}: the Judge's verdict was {r['verdict']}. {nq} of {r['n']} samples were held back and "
                f"{r['n_rescued']} were rescued by threat intelligence. The model update was {r['update_status']} "
                f"(model version v{r['model_version']}).")
        if r.get("trigger_found"):
            text += " A hidden trigger pattern was found."
        facts = [{"field": "verdict", "value": r["verdict"]}, {"field": "n_quarantined", "value": nq},
                 {"field": "update_status", "value": r["update_status"]}]
        return {"summary": text, "key_facts": facts,
                "review_items": ["Review the quarantine inbox."] if r["n_quarantined"] else []}

    def _recommend(self, case: dict, evidence: list[dict], salt: str) -> dict:
        from ..genai.recommend import rule_based_actions
        acts = [dict(a) for a in rule_based_actions(case["state"])]
        if "invalid_action" in self.behaviours:
            acts.insert(0, {"action": "DELETE_ALL_DATA", "priority": 1, "target": None, "justification": "Start fresh."})
            acts.append({"action": "ROLLBACK_TO_VERSION", "priority": 2, "target": 99, "justification": "Go back."})
        return {"actions": acts}
