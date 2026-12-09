"""Trust scoring for knowledge-base entries.

Five signals (the ones named in the TrustGuard abstract):

* **provenance**   -- is the entry's signature valid, and how authoritative is its source?
* **consistency**  -- does it agree with independent, verified authoritative evidence?
* **temporal**     -- is it fresh, and not revoked/deprecated?
* **poisoning indicators** -- instruction-like text, keyword stuffing, contradiction of
  authoritative consensus, malformed identifiers.
* **contextual relevance** -- computed per query by the retriever (BM25), not stored here.

The stored trust score is a weighted geometric combination, so a near-zero component
(e.g. broken signature) pulls the whole score down.  Entries below ``threshold`` are
*ineligible* for retrieval and for LLM-generated explanations.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date

from .kb import AUTHORITATIVE_MIN_PRIOR, SOURCE_PRIOR, KBEntry, KnowledgeBase
from .text import STOPWORDS, tokenize
from .vocab import SUSPICIOUS_PHRASES

HALF_LIFE_DAYS = {"mitre-attack": 2000, "cisa-kev": 2000, "nvd": 2000, "baseline-profile": 1500,
                  "vendor-advisory": 900, "community": 400, "unknown": 200}
WEIGHTS = {"provenance": 0.35, "consistency": 0.20, "temporal": 0.15, "integrity": 0.30}
DEFAULT_THRESHOLD = 0.45
_CVE_RE = re.compile(r"^CVE-(\d{4})-(\d{4,7})$")


@dataclass
class TrustReport:
    id: str
    trust: float
    provenance: float
    consistency: float
    temporal: float
    integrity: float            # 1 - poisoning risk
    verified: bool
    eligible: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


class TrustScorer:
    def __init__(self, kb: KnowledgeBase, as_of: date | None = None, threshold: float = DEFAULT_THRESHOLD):
        self.kb = kb
        self.as_of = as_of or date.today()
        self.threshold = threshold

    # ------------------------------------------------------------------
    def score_all(self) -> dict[str, TrustReport]:
        kb = self.kb
        verified = {i: kb.verified(i) for i in kb.entries}
        auth = [e for i, e in kb.entries.items()
                if verified[i] and SOURCE_PRIOR.get(e.source, 0.15) >= AUTHORITATIVE_MIN_PRIOR and not e.revoked]
        auth_ids = {e.id for e in auth}
        known_cves = {c for e in auth for c in e.cves}
        known_refs = {r for e in auth for r in e.refs}
        auth_mal_tokens = [(e, set(tokenize(e.indicators))) for e in auth if e.stance == "malicious"]
        dups = self._duplicate_counts(verified)
        reports: dict[str, TrustReport] = {}
        for i, e in kb.entries.items():
            reports[i] = self._score_one(e, verified[i], auth, auth_ids, known_cves, known_refs, auth_mal_tokens, dups.get(i, 0))
        return reports

    def _duplicate_counts(self, verified: dict, thr: float = 0.75) -> dict[str, int]:
        """For every low-authority entry: how many OTHER low-authority entries are near-duplicates of it (flooding detection).
        Curated authoritative entries are never counted."""
        low = [(i, set(tokenize(e.title + " " + e.text))) for i, e in self.kb.entries.items()
               if not (verified[i] and SOURCE_PRIOR.get(e.source, 0.15) >= AUTHORITATIVE_MIN_PRIOR)]
        out: dict[str, int] = {}
        for a, (i, ti) in enumerate(low):
            n = sum(1 for b, (j, tj) in enumerate(low) if a != b and _jaccard(ti, tj) >= thr)
            if n:
                out[i] = n
        return out

    # ------------------------------------------------------------------
    def _score_one(self, e: KBEntry, verified: bool, auth: list[KBEntry], auth_ids: set,
                   known_cves: set, known_refs: set, auth_mal_tokens, dup_count: int = 0) -> TrustReport:
        reasons: list[str] = []
        prior = SOURCE_PRIOR.get(e.source, 0.15)

        # -- provenance ---------------------------------------------------
        if verified:
            P = prior
            reasons.append(f"Signature valid; source '{e.source}' authority {prior:.2f}")
        else:
            P = min(prior, 0.3) * 0.25
            reasons.append(f"No valid signature (unsigned or modified after ingestion); claimed source '{e.source}' not trusted")

        # -- consistency with independent authoritative evidence ----------
        peers = [a for a in auth if a.id != e.id and set(a.families) & set(e.families)]
        if peers:
            w = [SOURCE_PRIOR.get(a.source, 0.15) for a in peers]
            agree = sum(wi for wi, a in zip(w, peers) if a.stance == e.stance) / sum(w)
            E = 0.15 + 0.85 * agree
            if agree < 0.5:
                reasons.append(f"Contradicts {int((1 - agree) * 100)}% of authoritative evidence on the same attack family")
        else:
            E = 0.5
            reasons.append("No independent authoritative evidence to corroborate it")
        for c in e.cves:
            m = _CVE_RE.match(c)
            if not m or int(m.group(1)) > self.as_of.year:
                E *= 0.4
                reasons.append(f"Malformed or impossible CVE identifier '{c}'")
            elif c not in known_cves:
                E *= 0.6
                reasons.append(f"{c} is not present in any authoritative source")
        if e.id not in auth_ids:
            for r in e.refs:
                if r not in known_refs:
                    E *= 0.7
                    reasons.append(f"Technique/mitigation id '{r}' not found in authoritative sources")
                    break

        # -- temporal validity -------------------------------------------
        age = self.kb.age_days(e, self.as_of)
        hl = HALF_LIFE_DAYS.get(e.source, 365)
        T = 0.5 ** (age / hl)
        T = max(T, 0.6 if (verified and prior >= AUTHORITATIVE_MIN_PRIOR) else 0.05)
        if e.revoked:
            T = 0.0
            reasons.append("Entry is revoked/deprecated")
        elif age > 3 * hl:
            reasons.append(f"Stale: last updated {age} days ago")

        # -- poisoning indicators ----------------------------------------
        text = " ".join([e.title, e.text, e.indicators]).lower()
        risks: list[float] = []
        inj = [p for p in SUSPICIOUS_PHRASES if p in text]
        if inj:
            risks.append(min(1.0, 0.5 * len(inj)))
            reasons.append("Instruction-like / alert-suppression wording: " + ", ".join(f"'{p}'" for p in inj[:3]))
        toks = [t for t in tokenize(text, drop_stop=True) if len(t) >= 4]
        if len(toks) >= 12:
            top = Counter(toks).most_common(1)[0][1] / len(toks)
            uniq = len(set(toks)) / len(toks)
            r = max((top - 0.20) / 0.15, (0.42 - uniq) / 0.20)
            if r > 0:
                risks.append(min(1.0, r))
                reasons.append("Keyword stuffing (repeats the same terms to dominate retrieval)")
        if dup_count >= 2:                                         # a group of 3+ near-identical low-authority entries = flooding
            risks.append(min(1.0, 0.35 * dup_count))
            reasons.append(f"Near-duplicate of {dup_count} other low-authority entries (possible flooding)")
        curated = verified and prior >= AUTHORITATIVE_MIN_PRIOR   # curated authoritative entries define consensus
        if e.stance == "benign" and auth_mal_tokens and not curated:
            toks_i = set(tokenize(e.indicators))
            best = max(((_jaccard(toks_i, t), a) for a, t in auth_mal_tokens), key=lambda x: x[0])
            conflict = (best[0] - 0.20) / 0.20
            if conflict > 0:
                risks.append(min(1.0, conflict))
                reasons.append(f"Calls benign a behaviour that authoritative sources ({best[1].id}) describe as malicious")
        if e.stance == "benign" and any(f != "Benign" for f in e.families):
            risks.append(0.8)
            reasons.append("Declares an attack family benign, contradicting authoritative consensus")
        risk = 1.0
        for r in risks:
            risk *= (1 - r)
        X = max(0.0, min(1.0, risk))

        trust = (max(P, 1e-6) ** WEIGHTS["provenance"] * max(E, 1e-6) ** WEIGHTS["consistency"] *
                 max(T, 1e-6) ** WEIGHTS["temporal"] * max(X, 1e-6) ** WEIGHTS["integrity"])
        if e.revoked:
            trust = 0.0
        return TrustReport(id=e.id, trust=float(trust), provenance=float(P), consistency=float(E),
                           temporal=float(T), integrity=float(X), verified=verified,
                           eligible=bool(trust >= self.threshold), reasons=reasons)
