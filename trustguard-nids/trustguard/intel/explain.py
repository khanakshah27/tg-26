"""Grounded alert explanations.

The default backend is "llm": the active model from :mod:`trustguard.llm` (the offline
mock when nothing else is configured) writes structured, cited claims from trust-filtered
evidence, and :mod:`trustguard.genai.validate` checks them.  The deterministic template
below is both the ``backend="template"`` mode and the fallback whenever the LLM errors or
fails validation.
"""
from __future__ import annotations

import re

from ..config import CLASS_PLAIN
from .retriever import Hit, TrustScoredRetriever
from .text import tokenize
from .vocab import FAMILY_QUERY, INDICATORS


def first_sentence(text: str, limit: int = 220) -> str:
    s = re.split(r"(?<=[.!?])\s+", text.strip())[0]
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


class Explainer:
    def __init__(self, retriever: TrustScoredRetriever, backend: str = "llm", client=None) -> None:
        self.retriever = retriever
        self.backend = backend            # "llm" | "template"
        self._client = client             # None -> the registry's active model, resolved per call

    # ------------------------------------------------------------------
    def gather_evidence(self, family: str, indicators: list[str]) -> dict[str, Hit | None]:
        r = self.retriever
        q = FAMILY_QUERY.get(family, FAMILY_QUERY["Benign"]) + " " + " ".join(INDICATORS[i][0] for i in indicators if i in INDICATORS)
        fam = [family]
        tech = r.search(q, k=1, families=fam, kinds=["attack-technique"])
        cve = r.search(q, k=1, families=fam, kinds=["cve"])
        kev = []
        if cve:
            c = cve[0].entry.cves[0] if cve[0].entry.cves else None
            kev = [h for h in r.search(q, k=6, families=fam, kinds=["kev"]) if c and c in h.entry.cves][:1]
        adv = r.search(q, k=1, families=fam, kinds=["advisory", "community"])
        # un-hardened mode: poisoned entries may carry any kind/family -> take best overall too
        if not r.trust_on and not tech:
            tech = r.search(q, k=1, families=fam)
        return {"technique": tech[0] if tech else None, "cve": cve[0] if cve else None,
                "kev": kev[0] if kev else None, "advisory": adv[0] if adv else None}

    # ------------------------------------------------------------------
    def explain(self, family: str, confidence: float, indicators: list[str]) -> dict:
        ev = self.gather_evidence(family, indicators)
        sents: list[dict] = []
        plain = CLASS_PLAIN.get(family, family)
        sents.append({"kind": "observation", "text": f"This flow was classified as {family} — {plain} — with {confidence:.0%} confidence.", "evidence": []})
        if indicators:
            labels = "; ".join(INDICATORS[i][1].lower() for i in indicators if i in INDICATORS)
            sents.append({"kind": "observation", "text": f"What stood out: {labels}.", "evidence": []})
        t, c, k, a = ev["technique"], ev["cve"], ev["kev"], ev["advisory"]
        if t:
            sents.append({"kind": "claim", "text": f"This matches {t.entry.title}: {first_sentence(t.entry.text)}", "evidence": [t.entry.id]})
        if c:
            ids = [c.entry.id] + ([k.entry.id] if k else [])
            extra = " CISA lists it as actively exploited." if k else ""
            sents.append({"kind": "claim", "text": f"A related weakness is {c.entry.title}: {first_sentence(c.entry.text)}{extra}", "evidence": ids})
        guid = a or t
        if guid and guid.entry.mitigations:
            ms = "; ".join(m.split(": ", 1)[-1] if re.match(r"M\d{4}", m) else m for m in guid.entry.mitigations[:2])
            sents.append({"kind": "claim", "text": f"Recommended action: {ms}.", "evidence": [guid.entry.id]})
        evidence = []
        seen = set()
        for h in [t, c, k, a]:
            if h and h.entry.id not in seen:
                seen.add(h.entry.id)
                rep = self.retriever.reports[h.entry.id]
                evidence.append({"id": h.entry.id, "title": h.entry.title, "source": h.entry.source,
                                 "kind": h.entry.kind, "stance": h.entry.stance, "trust": round(rep.trust, 3),
                                 "verified": rep.verified, "eligible": rep.eligible, "relevance": round(h.relevance, 3)})
        out = {"family": family, "confidence": round(float(confidence), 3), "sentences": sents,
               "text": " ".join(s["text"] for s in sents), "evidence": evidence, "backend": "template",
               "trust_mode": "trust-scored" if self.retriever.trust_on else "unfiltered"}
        if self.backend == "llm" and evidence:
            from ..genai.rag import llm_explain
            from ..llm import get_client
            return llm_explain(self.retriever, out, family, confidence, indicators, self._client or get_client())
        return out


# ----------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------
def groundedness(expl: dict, truth_kb, poisoned_ids: set[str] | None = None) -> dict:
    """Share of knowledge claims supported by the *authoritative* (pre-poisoning) KB.

    A claim is supported if at least one cited id exists in ``truth_kb`` and the claim
    text overlaps the truth entry's text.  ``leaked`` is True if any cited evidence id
    belongs to a poisoned entry.
    """
    poisoned_ids = poisoned_ids or set()
    claims = [s for s in expl["sentences"] if s["kind"] == "claim"]
    ok = 0
    for s in claims:
        toks = set(tokenize(s["text"]))
        if not toks:
            continue
        for eid in s["evidence"]:
            t = truth_kb.entries.get(eid)
            if t is None:
                continue
            tt = set(tokenize(t.title + " " + t.text + " " + " ".join(t.mitigations)))
            if len(toks & tt) / len(toks) >= 0.55 and t.stance != "benign":
                ok += 1
                break
    leaked = any(e["id"] in poisoned_ids for e in expl["evidence"])
    return {"claims": len(claims), "supported": ok, "score": ok / max(1, len(claims)) if claims else 1.0, "leaked": leaked}
