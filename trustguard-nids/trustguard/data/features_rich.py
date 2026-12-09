"""Richer, non-leaky per-dataset feature sets.

The 13-feature universal schema stays (cross-dataset work and plain-language explanations need it). On top
of it, ~30-40 informative columns are selected by mutual information **on the training split only**.
Identifiers (IPs, ports, flow ids, timestamps) and labels can never be features.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from .cleaning import LABEL_COLS

IDENTIFIER = re.compile(r"(^|_)(ip|srcip|dstip|src|dst|source|destination|port|sport|dsport|dport|id|flow_id|timestamp|stime|ltime|time|date|"
                        r"index|unnamed_0)(_|$)|^(srcip|dstip|sport|dsport|stime|ltime)$")


def candidate_columns(df: pd.DataFrame) -> list[str]:
    out = []
    for c in df.columns:
        if c in LABEL_COLS or c in ("label_raw", "block"):
            continue
        if IDENTIFIER.search(c) or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        out.append(c)
    return out


def select_features(train: pd.DataFrame, k: int = 36, *, max_rows: int = 20000, corr_cut: float = 0.98, seed: int = 0) -> list[dict]:
    """Top-k columns by mutual information with the family label, after removing near-duplicates.
    Uses ONLY the frame it is given: pass the training split."""
    cols = candidate_columns(train)
    if not cols:
        return []
    rng = np.random.default_rng(seed)
    d = train if len(train) <= max_rows else train.iloc[np.sort(rng.choice(len(train), max_rows, replace=False))]
    X = np.log1p(np.clip(d[cols].to_numpy(dtype=float), 0, None))
    y = pd.factorize(d["label"])[0]
    mi = mutual_info_classif(X, y, random_state=seed)
    order = np.argsort(-mi)
    chosen: list[int] = []
    for j in order:
        if len(chosen) >= k:
            break
        if all(abs(np.corrcoef(X[:, j], X[:, i])[0, 1]) < corr_cut or np.isnan(np.corrcoef(X[:, j], X[:, i])[0, 1]) for i in chosen):
            chosen.append(j)
    return [{"feature": cols[j], "mutual_information": float(mi[j])} for j in chosen]
