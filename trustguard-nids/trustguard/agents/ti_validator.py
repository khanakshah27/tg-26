"""Threat Intelligence Validation Agent.

Gives each candidate training sample an *independent* second opinion.  The sample's
raw behaviour is turned into plain-English indicators; those are used to retrieve
evidence (MITRE ATT&CK, CVE/NVD, CISA KEV, baseline profiles) from the trust-scored
knowledge base; and the evidence is compared with the label that the sample carries.

Verdicts
--------
SUPPORTED     the evidence agrees with the proposed label
INCONCLUSIVE  there is not enough / mixed evidence
CONTRADICTED  the evidence clearly says the label is wrong (only used for 'benign' labels:
              attacks can be stealthy, so absence of evidence never condemns an attack label)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import BENIGN, CLASSES
from ..intel.retriever import TrustScoredRetriever
from ..intel.vocab import INDICATOR_KEYS, INDICATORS, NORMAL_QUERY
from .behaviour import BehaviourExtractor

SUPPORTED, INCONCLUSIVE, CONTRADICTED = 0, 1, 2
VERDICT_NAME = {0: "supported", 1: "inconclusive", 2: "contradicted"}


@dataclass
class Evidence:
    mal: float            # share of weighted evidence that is malicious (0..1)
    strength: float       # how much evidence there is (0..1)
    top: list             # [(entry_id, relevance, trust, stance)]
    indicators: list      # indicator keys


class ThreatIntelValidationAgent:
    name = "Threat-Intel Validator"

    def __init__(self, retriever: TrustScoredRetriever, behaviour: BehaviourExtractor | None = None,
                 llm_vote: str = "off", llm_client=None) -> None:
        self.retriever = retriever
        self.behaviour = behaviour or BehaviourExtractor()
        self._cache: dict[tuple, Evidence] = {}
        # "off" | "advisory" (LLM opinion is logged and measured, the deterministic verdict stays authoritative)
        # | "ensemble" (when the LLM and the deterministic verdict disagree the sample is INCONCLUSIVE)
        self.llm_vote = llm_vote
        self.llm_client = llm_client
        self.llm_log: list[dict] = []          # every disagreement, for the audit trail

    def set_retriever(self, retriever: TrustScoredRetriever) -> None:
        self.retriever = retriever
        self._cache.clear()

    # ------------------------------------------------------------------
    def evidence_for(self, pattern: tuple[bool, ...]) -> Evidence:
        if pattern in self._cache:
            return self._cache[pattern]
        keys = [k for k, on in zip(INDICATOR_KEYS, pattern) if on]
        q = " ".join(INDICATORS[k][0] for k in keys) if keys else NORMAL_QUERY
        hits = self.retriever.search(q, k=6, min_rel=0.06)
        w = [(h.relevance * h.trust if self.retriever.trust_on else h.relevance, h) for h in hits]
        mal = sum(x for x, h in w if h.entry.stance == "malicious")
        ben = sum(x for x, h in w if h.entry.stance == "benign")
        tot = mal + ben
        # patterns that are common in normal traffic can never be strong evidence either way
        discount = float(np.clip(1.0 - self.behaviour.prevalence(pattern) / 0.04, 0.0, 1.0)) if keys else 1.0
        ev = Evidence(mal=(mal / tot) if tot > 1e-9 else 0.5, strength=float(min(1.0, tot / 0.9)) * discount,
                      top=[(h.entry.id, round(h.relevance, 3), round(h.trust, 3), h.entry.stance) for _, h in w[:4]],
                      indicators=keys)
        self._cache[pattern] = ev
        return ev

    # ------------------------------------------------------------------
    def validate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Return per-sample verdict codes and evidence summaries."""
        ind = self.behaviour.indicators(X)
        n = len(y)
        verdict = np.full(n, INCONCLUSIVE, dtype=int)
        mal = np.zeros(n); strength = np.zeros(n)
        pats = [tuple(bool(v) for v in row) for row in ind]
        cache = {}
        for p in set(pats):
            cache[p] = self.evidence_for(p)
        for i, p in enumerate(pats):
            ev = cache[p]
            mal[i], strength[i] = ev.mal, ev.strength
            if y[i] == BENIGN:
                if ev.mal >= 0.65 and ev.strength >= 0.35:
                    verdict[i] = CONTRADICTED
                elif (ev.mal <= 0.35 and ev.strength >= 0.2) or not any(p):
                    verdict[i] = SUPPORTED
            else:
                if ev.mal >= 0.60 and ev.strength >= 0.30:
                    verdict[i] = SUPPORTED
        out = {"verdict": verdict, "mal": mal, "strength": strength, "indicators": ind, "patterns": pats}
        if self.llm_vote != "off" and self.llm_client is not None:
            out["llm"] = self._llm_opinions(pats, y, verdict)
            if self.llm_vote == "ensemble":
                dis = out["llm"]["verdict"] != verdict
                out["verdict"] = np.where(dis, INCONCLUSIVE, verdict)
        return out

    def _llm_opinions(self, pats: list, y: np.ndarray, det_verdict: np.ndarray) -> dict:
        """One LLM call per distinct (indicator pattern, label) pair; disagreements are logged."""
        from ..genai.ti_opinion import second_opinion
        cache: dict[tuple, dict] = {}
        codes = np.full(len(y), INCONCLUSIVE, dtype=int)
        for i, p in enumerate(pats):
            key = (p, int(y[i] == BENIGN))
            if key not in cache:
                keys = [k for k, on in zip(INDICATOR_KEYS, p) if on]
                cache[key] = second_opinion(self.retriever, keys, "Benign" if y[i] == BENIGN else CLASSES[int(y[i])], self.llm_client)
            codes[i] = cache[key]["code"]
        n_dis = int((codes != det_verdict).sum())
        for key, o in cache.items():
            det = [det_verdict[i] for i, p in enumerate(pats) if (p, int(y[i] == BENIGN)) == key]
            if det and o["code"] != det[0]:
                self.llm_log.append({"indicators": [k for k, on in zip(INDICATOR_KEYS, key[0]) if on], "label_benign": bool(key[1]),
                                     "deterministic": VERDICT_NAME[int(det[0])], "llm": o["verdict"], "reasons": o["reasons"]})
        self.llm_log = self.llm_log[-200:]
        return {"verdict": codes, "disagreements": n_dis, "agreement": 1 - n_dis / max(len(y), 1),
                "calls": len(cache), "model": next(iter(cache.values()))["model"] if cache else None,
                "mode": self.llm_vote}

    def describe_sample(self, x: np.ndarray, label: int) -> dict:
        """Human-readable validation of a single flow (used by the UI)."""
        ind = self.behaviour.indicators(x[None, :])[0]
        pat = tuple(bool(v) for v in ind)
        ev = self.evidence_for(pat)
        res = self.validate(x[None, :], np.array([label]))
        return {"verdict": VERDICT_NAME[int(res["verdict"][0])], "evidence_malicious_share": round(ev.mal, 3),
                "evidence_strength": round(ev.strength, 3),
                "indicators": [{"key": k, "label": INDICATORS[k][1]} for k in ev.indicators],
                "top_evidence": [{"id": a, "relevance": b, "trust": c, "stance": d} for a, b, c, d in ev.top]}
