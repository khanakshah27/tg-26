"""BM25 retriever with trust-gated eligibility.

``trust_on=True``  -> only entries whose trust >= threshold are retrievable and
                      hits are ranked by relevance x trust  (TrustGuard).
``trust_on=False`` -> every stored entry is retrievable, ranked by relevance only
                      (a conventional, un-hardened RAG knowledge base).
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import date

from .kb import KBEntry, KnowledgeBase
from .text import tokenize
from .trust import DEFAULT_THRESHOLD, TrustReport, TrustScorer


@dataclass
class Hit:
    entry: KBEntry
    relevance: float      # 0..1, absolute scale
    trust: float
    score: float          # ranking score
    eligible: bool

    def to_dict(self) -> dict:
        return {"id": self.entry.id, "title": self.entry.title, "source": self.entry.source,
                "kind": self.entry.kind, "stance": self.entry.stance, "families": self.entry.families,
                "relevance": round(self.relevance, 3), "trust": round(self.trust, 3),
                "score": round(self.score, 3), "eligible": self.eligible}


class TrustScoredRetriever:
    K1, B = 1.5, 0.75

    def __init__(self, kb: KnowledgeBase, trust_on: bool = True, threshold: float = DEFAULT_THRESHOLD,
                 as_of: date | None = None) -> None:
        self.kb = kb
        self.trust_on = trust_on
        self.threshold = threshold
        self.as_of = as_of
        self.reindex()

    # ------------------------------------------------------------------
    def reindex(self) -> None:
        self.scorer = TrustScorer(self.kb, as_of=self.as_of, threshold=self.threshold)
        self.reports: dict[str, TrustReport] = self.scorer.score_all()
        self.ids = list(self.kb.entries)
        self.doc_tokens = [Counter(tokenize(self.kb.entries[i].search_text())) for i in self.ids]
        self.doc_len = [sum(c.values()) for c in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / max(1, len(self.doc_len))) or 1.0
        df: Counter = Counter()
        for c in self.doc_tokens:
            df.update(c.keys())
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self._cache: dict = {}

    def set_mode(self, trust_on: bool) -> None:
        self.trust_on = trust_on
        self._cache.clear()

    def is_eligible(self, entry_id: str) -> bool:
        return (not self.trust_on) or self.reports[entry_id].eligible

    # ------------------------------------------------------------------
    def _relevance(self, query: str) -> list[float]:
        """Relevance of every entry to ``query`` on a 0..1 scale (BM25; overridden by the hybrid retriever)."""
        return self._bm25(tokenize(query))

    def _bm25(self, q_tokens: list[str]) -> list[float]:
        max_possible = sum(self.idf.get(t, 0.0) * (self.K1 + 1) for t in set(q_tokens)) or 1.0
        scores = []
        for c, dl in zip(self.doc_tokens, self.doc_len):
            s = 0.0
            for t in set(q_tokens):
                f = c.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.K1 + 1) / (f + self.K1 * (1 - self.B + self.B * dl / self.avg_len))
            scores.append(min(1.0, s / max_possible))
        return scores

    def search(self, query: str, k: int = 5, families: list[str] | None = None,
               kinds: list[str] | None = None, min_rel: float = 0.04, include_ineligible: bool = False) -> list[Hit]:
        key = (query, k, tuple(families or ()), tuple(kinds or ()), min_rel, include_ineligible, self.trust_on)
        if key in self._cache:
            return self._cache[key]
        rel = self._relevance(query)
        hits: list[Hit] = []
        for i, r in zip(self.ids, rel):
            e = self.kb.entries[i]
            if r < min_rel:
                continue
            if families and not set(families) & set(e.families):
                continue
            if kinds and e.kind not in kinds:
                continue
            rep = self.reports[i]
            elig = (not self.trust_on) or rep.eligible
            if not elig and not include_ineligible:
                continue
            score = r * rep.trust if self.trust_on else r
            hits.append(Hit(e, r, rep.trust, score, elig))
        hits.sort(key=lambda h: -h.score)
        out = hits[:k]
        self._cache[key] = out
        return out

    # ------------------------------------------------------------------
    def integrity_summary(self) -> dict:
        elig = [i for i, r in self.reports.items() if r.eligible]
        return {"entries": len(self.reports), "eligible": len(elig), "excluded": len(self.reports) - len(elig),
                "threshold": self.threshold}
