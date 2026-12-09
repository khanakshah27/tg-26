"""Leakage-controlled, time-ordered splits.

Rules enforced here (and tested):
* blocks are whole capture days / files in time order; a flow is never in two blocks;
* inside a block the earlier rows are the *train pool* and the later rows the *test pool*, separated by an
  embargo gap, so train and test never contain flows from the same burst;
* class caps are applied to train pools only; test pools keep the natural class imbalance (random subsample,
  time order preserved).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def order_by_day(names: list[str]) -> list[str]:
    """Sort capture files chronologically by weekday name (CIC-IDS2017), falling back to the file name."""
    def key(n: str):
        low = n.lower()
        d = next((i for i, w in enumerate(_DAYS) if w in low), 99)
        part = re.findall(r"(\d+)", low)
        return (d, low if not part else low)
    return sorted(names, key=key)


def time_split(n: int, test_frac: float = 0.25, embargo_frac: float = 0.02) -> tuple[slice, slice]:
    """(train slice, test slice) over n time-ordered rows with an embargo gap between them."""
    cut = int(round(n * (1 - test_frac)))
    gap = int(round(n * embargo_frac))
    return slice(0, max(cut - gap, 0)), slice(min(cut + gap, n), n)


def cap_per_class(df: pd.DataFrame, cap: int, rng: np.random.Generator, label: str = "label") -> pd.DataFrame:
    """At most ``cap`` rows per class, chosen at random, original time order kept."""
    keep = []
    for _, g in df.groupby(label, sort=False):
        idx = g.index.to_numpy()
        keep.append(idx if len(idx) <= cap else rng.choice(idx, cap, replace=False))
    return df.loc[np.sort(np.concatenate(keep))] if keep else df


def cap_total(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Random subsample of n rows (natural class mix preserved), time order kept."""
    if len(df) <= n:
        return df
    return df.loc[np.sort(rng.choice(df.index.to_numpy(), n, replace=False))]


@dataclass
class SplitPlan:
    dataset: str
    blocks: list[dict]          # [{name, train_rows, test_rows, train_counts, test_counts}]
    test_frac: float
    embargo_frac: float
    cap_per_class: int
    test_cap: int
    seed: int
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def counts(df: pd.DataFrame) -> dict:
    return {str(k): int(v) for k, v in df["label"].value_counts().items()}


def split_block(df: pd.DataFrame, rng: np.random.Generator, *, test_frac=0.25, embargo_frac=0.02, cap: int = 20000,
                test_cap: int = 20000) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, te = time_split(len(df), test_frac, embargo_frac)
    return cap_per_class(df.iloc[tr], cap, rng), cap_total(df.iloc[te], test_cap, rng)
