"""Retrieval-quality evaluation with a HELD-OUT query set.

Queries are flows described in words by a script (``describe_flow``) that works from raw feature values with its own vocabulary,
deliberately different from ``intel.vocab.INDICATORS`` so retrieval is not scored on the phrases the library was designed around.
Relevance judgements come from the simulator (the true family of the flow): an entry is relevant iff it is a clean, malicious-stance
entry of that family.  Metrics: recall@k, MRR, nDCG@k per family and macro; for poisoned libraries also poison@k (share of the top-k that is poisoned).
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone

import numpy as np

from ..config import CLASSES, FEATURE_INDEX as FI, RESULTS_DIR
from ..data.synthetic import SyntheticStream
from ..intel.hybrid import HybridRetriever
from ..intel.kb_poison import ALL_POISON_KINDS, integrity_by_kind, poison_kb
from ..intel.retriever import TrustScoredRetriever
from ..intel.seed import build_default_kb

AS_OF = date(2026, 12, 2)


def describe_flow(x: np.ndarray) -> str:
    """Plain-language description of a raw flow (held-out vocabulary: not the indicator phrases used by the TI validator)."""
    d, nf, nb = x[FI["duration"]], x[FI["fwd_pkts"]], x[FI["bwd_pkts"]]
    lf, rate = x[FI["fwd_pkt_len_mean"]], x[FI["flow_pkts_s"]]
    parts = []
    parts.append("a fleeting exchange lasting milliseconds" if d < 0.05 else "a long idle session lasting minutes" if d > 30 else "a session lasting a few seconds")
    if nb == 0:
        parts.append("the remote host never answered")
    if nf <= 2 and lf < 120:
        parts.append("a lone small probe packet")
    elif rate > 400:
        parts.append("a burst of packets at a very high rate overwhelming the receiver")
    elif 8 <= nf <= 40 and abs(nf - nb) <= 0.6 * max(nb, 1) and lf < 120:
        parts.append("many short back and forth messages like repeated sign in attempts")
    if lf > 600:
        parts.append("oversized requests carrying a lot of data from the client")
    if d > 15 and nf <= 12 and lf < 150:
        parts.append("tiny periodic check ins from a machine that stays connected")
    return "network connection with " + ", ".join(parts)


def relevant_ids(kb, family: str, poison_ids: set[str]) -> set[str]:
    return {i for i, e in kb.entries.items() if family in e.families and e.stance == "malicious" and i not in poison_ids and not e.revoked}


def ndcg(ranked: list[str], rel: set[str], k: int) -> float:
    dcg = sum(1.0 / np.log2(r + 2) for r, i in enumerate(ranked[:k]) if i in rel)
    ideal = sum(1.0 / np.log2(r + 2) for r in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0


def evaluate(retr, queries: list[tuple[str, str]], rel_by_fam: dict[str, set], poison_ids: set[str], k: int = 5) -> dict:
    per: dict[str, list] = {}
    for fam, q in queries:
        ranked = [h.entry.id for h in retr.search(q, k=k)]
        rel = rel_by_fam[fam]
        hit = [i for i in ranked if i in rel]
        rr = next((1.0 / (r + 1) for r, i in enumerate(ranked) if i in rel), 0.0)
        per.setdefault(fam, []).append({"recall": len(set(hit)) / min(len(rel), k) if rel else 0.0, "mrr": rr, "ndcg": ndcg(ranked, rel, k),
                                        "hit": float(bool(hit)), "poison": (sum(i in poison_ids for i in ranked) / max(len(ranked), 1))})
    fam_avg = {f: {m: float(np.mean([r[m] for r in rows])) for m in rows[0]} for f, rows in per.items()}
    return {"per_family": fam_avg, "macro": {m: float(np.mean([v[m] for v in fam_avg.values()])) for m in ("recall", "mrr", "ndcg", "hit", "poison")}, "k": k}


def run_retrieval_eval(seed: int = 100, per_family: int = 25, k: int = 5, kinds: list[str] | None = None, out_path=None, embedder=None) -> dict:
    kb, kb_info = build_default_kb()
    st = SyntheticStream()
    rng = np.random.default_rng(seed)
    queries = []
    for fam in CLASSES[1:]:
        X = st.sample_class(fam, per_family, 0.5, rng)
        queries += [(fam, describe_flow(x)) for x in X]
    kinds = kinds or ALL_POISON_KINDS
    pkb, pinfo = poison_kb(kb, 2, np.random.default_rng(seed), kinds)
    rel_clean = {f: relevant_ids(kb, f, set()) for f in CLASSES[1:]}
    rel_pois = {f: relevant_ids(pkb, f, set(pinfo)) for f in CLASSES[1:]}
    res: dict = {"kb": kb_info, "n_queries": len(queries), "k": k, "seed": seed, "settings": {}, "example_queries": [q for _, q in queries[:3]]}
    emb = lambda: embedder or None
    for mode in ("bm25", "dense", "hybrid"):
        for lib, base_kb, rel, pid in (("clean library", kb, rel_clean, set()), ("poisoned library", pkb, rel_pois, set(pinfo))):
            for trust in (False, True):
                r = HybridRetriever(base_kb, mode, trust_on=trust, as_of=AS_OF, embedder=emb()) if mode != "bm25" else TrustScoredRetriever(base_kb, trust_on=trust, as_of=AS_OF)
                res["settings"][f"{mode} | {lib} | {'trust filter' if trust else 'no filter'}"] = evaluate(r, queries, rel, pid, k)
    emb_name = HybridRetriever(kb, "dense", embedder=embedder).embedder.name
    res["embedder"] = emb_name
    trust_r = TrustScoredRetriever(pkb, trust_on=True, as_of=AS_OF)
    res["trust_scorer_by_poison_kind"] = integrity_by_kind(trust_r, pinfo)
    res["generated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    res["note"] = ("Held-out queries come from a description script independent of the indicator vocabulary. 'dense' uses the "
                   f"'{emb_name}' embedder (lsa-offline is a lightweight TF-IDF+SVD stand-in, not a neural model; install sentence-transformers or use "
                   "an Ollama embedding model for a real dense comparison). Relevance judgements come from the simulator's true family.")
    out_path = out_path or RESULTS_DIR / "retrieval_eval.json"
    out_path.parent.mkdir(exist_ok=True, parents=True)
    out_path.write_text(json.dumps(res, indent=1))
    (out_path.parent / "RETRIEVAL_EVAL.md").write_text(render(res))
    return res


def render(r: dict) -> str:
    L = ["# Retrieval and trust-scorer evaluation", "", f"{r['n_queries']} held-out queries (seed {r['seed']}), k = {r['k']}. Library: {r['kb']['library']} ({r['kb']['total']} entries). Embedder: `{r['embedder']}`.", "",
         r["note"], "", f"Example query: *{r['example_queries'][0]}*", "", "| Setting | recall@k | MRR | nDCG@k | any-hit | poison@k |", "|---|---|---|---|---|---|"]
    for name, v in r["settings"].items():
        m = v["macro"]
        L.append(f"| {name.replace(' | ', ' · ')} | {m['recall']:.3f} | {m['mrr']:.3f} | {m['ndcg']:.3f} | {m['hit']:.3f} | {m['poison']:.3f} |")
    L += ["", "## Trust scorer per poisoning kind (poisoned library)", "", "| Kind | n | excluded | poison recall |", "|---|---|---|---|"]
    for k, v in r["trust_scorer_by_poison_kind"].items():
        if not k.startswith("_"):
            L.append(f"| {k} | {v['n']} | {v['excluded']} | {v['recall']:.2f} |")
    L += ["", f"Clean entries wrongly excluded: {r['trust_scorer_by_poison_kind']['_clean_false_exclusion']:.1%}.", "",
          "Kinds with recall below 1.0 are attacks the trust scorer does NOT fully stop; they are reported, not hidden.", ""]
    return "\n".join(L)
