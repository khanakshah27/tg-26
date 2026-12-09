"""Dense and hybrid retrieval on top of the trust-scored retriever.

``mode``: "bm25" (the original), "dense" (embedding cosine similarity) or "hybrid" (weighted fusion).  Trust filtering is
inherited unchanged: ineligible entries are removed *before* ranking, so nothing low-trust can reach the LLM whatever the mode.

Embedders (all optional, lazily imported, graceful fallback):
  "lsa"     TF-IDF + truncated SVD fitted on the library; offline, deterministic, a lightweight stand-in (NOT a neural model)
  "st"      sentence-transformers (``TRUSTGUARD_ST_MODEL``, default all-MiniLM-L6-v2)
  "ollama"  an Ollama embedding model (``TRUSTGUARD_OLLAMA_EMBED_MODEL``, default nomic-embed-text)
Select with ``TRUSTGUARD_EMBEDDER``; if the requested embedder is unavailable the LSA embedder is used and ``embedder.name`` says so.
"""
from __future__ import annotations

import os
from datetime import date

import numpy as np

from .kb import KnowledgeBase
from .retriever import TrustScoredRetriever
from .trust import DEFAULT_THRESHOLD


class LSAEmbedder:
    name = "lsa-offline"

    def __init__(self, dim: int = 64, seed: int = 0) -> None:
        self.dim, self.seed = dim, seed
        self.vec = self.svd = None

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1)
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=max(2, min(self.dim, X.shape[0] - 1, X.shape[1] - 1)), random_state=self.seed).fit(X)
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        E = self.svd.transform(self.vec.transform(texts))
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)


class SentenceTransformerEmbedder:
    def __init__(self, model: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer      # lazy: optional dependency
        self.model_name = model or os.environ.get("TRUSTGUARD_ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.m = SentenceTransformer(self.model_name)
        self.name = f"st:{self.model_name}"

    def fit(self, texts):
        return self

    def embed(self, texts):
        return np.asarray(self.m.encode(texts, normalize_embeddings=True))


class OllamaEmbedder:
    def __init__(self, model: str | None = None, base_url: str = "http://localhost:11434") -> None:
        from ..llm.http import post_json
        self.post, self.base = post_json, base_url.rstrip("/")
        self.model = model or os.environ.get("TRUSTGUARD_OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.name = f"ollama:{self.model}"
        self.embed(["ping"])                                       # fail early if the server / model is missing

    def fit(self, texts):
        return self

    def embed(self, texts):
        E = np.array([self.post(f"{self.base}/api/embeddings", {}, {"model": self.model, "prompt": t}, 30)["embedding"] for t in texts])
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)


def get_embedder(kind: str | None = None):
    kind = (kind or os.environ.get("TRUSTGUARD_EMBEDDER", "lsa")).lower()
    try:
        if kind == "st":
            return SentenceTransformerEmbedder()
        if kind == "ollama":
            return OllamaEmbedder()
    except Exception:                                              # noqa: BLE001 - missing package / server: degrade, do not crash
        pass
    return LSAEmbedder()


class HybridRetriever(TrustScoredRetriever):
    def __init__(self, kb: KnowledgeBase, mode: str = "hybrid", trust_on: bool = True, threshold: float = DEFAULT_THRESHOLD,
                 as_of: date | None = None, embedder=None, alpha: float = 0.5) -> None:
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(mode)
        self.mode, self.alpha = mode, alpha
        self.embedder = embedder or get_embedder()
        super().__init__(kb, trust_on, threshold, as_of)

    def reindex(self) -> None:
        super().reindex()
        texts = [self.kb.entries[i].search_text() for i in self.ids]
        self.embedder.fit(texts)
        self.E = self.embedder.embed(texts)

    def _relevance(self, query: str) -> list[float]:
        bm = np.asarray(super()._relevance(query))
        if self.mode == "bm25":
            return bm.tolist()
        dense = np.clip(self.E @ self.embedder.embed([query])[0], 0.0, 1.0)
        return (dense if self.mode == "dense" else self.alpha * bm + (1 - self.alpha) * dense).tolist()
