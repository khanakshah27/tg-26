"""Generative-AI layer: grounded RAG explanations, summaries, recommendations.

The LLM only ever *writes* or *suggests*; deterministic validators check every output
against the retrieved evidence, the fixed action catalogue and the live system state.
"""
