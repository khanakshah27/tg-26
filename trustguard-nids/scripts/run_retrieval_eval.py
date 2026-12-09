#!/usr/bin/env python3
"""Retrieval quality (recall@k, MRR, nDCG) on a held-out query set, BM25 vs dense vs hybrid, with and without trust filtering,
plus the trust scorer's recall per KB-poisoning kind:   python scripts/run_retrieval_eval.py
Set TRUSTGUARD_EMBEDDER=st (sentence-transformers) or ollama for a neural embedder; default is the offline LSA stand-in."""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from trustguard.evaluation.retrieval_eval import run_retrieval_eval  # noqa: E402

if __name__ == "__main__":
    r = run_retrieval_eval()
    print("wrote results/retrieval_eval.json and RETRIEVAL_EVAL.md;", {k: round(v["macro"]["mrr"], 3) for k, v in r["settings"].items() if "clean" in k and "no filter" in k})
