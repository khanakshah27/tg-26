"""Cleaning pipeline for the raw CIC-IDS2017 / UNSW-NB15 flow CSVs.

Every step is logged (rows removed and why) so the dataset card is an honest account of what was done.
Design choices, all documented in the card:

* ±inf -> NaN, then rows with NaN are **dropped** (default) because mean/median imputation of rate features
  (Flow Bytes/s etc.) invents values; ``impute=True`` fills with the column median instead.
* Impossible negatives (duration / packet / byte counts) are dropped. Initial TCP-window values of -1 (the CIC
  convention for "no value") are mapped to 0, not dropped.
* Exact duplicate rows are removed (they inflate scores when copies land on both sides of a split).
* Constant columns are dropped. Identifier-like columns are never features (see ``features_rich``).
* ``cic_corrections=True`` applies ONLY the data-only part of the published CIC-IDS2017 corrections
  (Engelen et al., 2021, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study"):
  dropping the duplicated ``Fwd Header Length`` column. The label / TCP-appendix corrections need the authors'
  re-processed files and are NOT implemented here.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LABEL_COLS = ("label", "attack_cat")
_COUNT_LIKE = re.compile(r"^(flow_duration|dur|total_fwd_packets?|total_backward_packets|total_bwd_packets?|spkts|dpkts|sbytes|dbytes|"
                         r"total_length_of_(fwd|bwd)_packets?)$")
_WINDOW_LIKE = re.compile(r"^(init_win_bytes_(forward|backward)|swin|dwin)$")


def norm_name(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


def clean_label_text(s) -> str:
    """Resolve spelling variants: strip, collapse whitespace, replace mojibake / en-dashes by '-'."""
    t = re.sub(r"[^\x00-\x7f]+", "-", str(s))
    t = re.sub(r"\s+", " ", t).strip()
    return re.sub(r"\s*-\s*", " - ", t) if t.lower().startswith("web attack") else t


@dataclass
class CleaningLog:
    dataset: str = ""
    rows_in: int = 0
    rows_out: int = 0
    steps: list[dict] = field(default_factory=list)
    class_before: dict = field(default_factory=dict)
    class_after: dict = field(default_factory=dict)
    columns_dropped: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)

    def add(self, step: str, rows: int, why: str) -> None:
        self.steps.append({"step": step, "rows_removed": int(rows), "why": why})

    def merge(self, other: "CleaningLog") -> None:
        self.rows_in += other.rows_in
        self.rows_out += other.rows_out
        for s in other.steps:
            for mine in self.steps:
                if mine["step"] == s["step"]:
                    mine["rows_removed"] += s["rows_removed"]
                    break
            else:
                self.steps.append(dict(s))
        for k in ("class_before", "class_after"):
            c = Counter(getattr(self, k)); c.update(getattr(other, k)); setattr(self, k, dict(c))
        self.columns_dropped.update(other.columns_dropped)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("dataset", "rows_in", "rows_out", "steps", "class_before", "class_after", "columns_dropped", "options")}


def normalise_columns(df: pd.DataFrame, log: CleaningLog | None = None) -> pd.DataFrame:
    df = df.copy()
    df.columns = [norm_name(c) for c in df.columns]
    dup = df.columns[df.columns.duplicated()].tolist()
    if dup:
        df = df.loc[:, ~df.columns.duplicated()]
        if log:
            log.columns_dropped["duplicate column names"] = sorted(set(dup))
    return df


def clean_frame(df: pd.DataFrame, label_mapper, *, dataset: str = "", label_col: str = "label", impute: bool = False,
                cic_corrections: bool = False, drop_constant: bool = True, protect=()) -> tuple[pd.DataFrame, CleaningLog]:
    """Clean one raw frame. ``label_mapper(raw_label) -> family | None`` (None = drop the row).

    Returns a frame with normalised numeric columns, ``label`` (family) and ``label_raw`` columns, in the original row order.
    """
    log = CleaningLog(dataset=dataset, rows_in=len(df), options={"impute": impute, "cic_corrections": cic_corrections})
    df = normalise_columns(df, log)
    if cic_corrections:
        extra = [c for c in df.columns if re.fullmatch(r"fwd_header_length_1", c)]
        if extra:
            df = df.drop(columns=extra)
            log.columns_dropped["duplicated Fwd Header Length (Engelen et al. 2021)"] = extra
    if label_col not in df.columns:
        raise ValueError(f"no '{label_col}' column found")
    raw = df[label_col].map(clean_label_text)
    fam = raw.map(label_mapper)
    log.class_before = {str(k): int(v) for k, v in fam.fillna("(dropped label)").value_counts().items()}
    keep = fam.notna().to_numpy()
    log.add("unmapped labels", (~keep).sum(), "labels with no clean counterpart in the 7 families (e.g. Heartbleed, Infiltration, Generic)")
    df, raw, fam = df[keep], raw[keep], fam[keep]
    num = df.drop(columns=[c for c in LABEL_COLS if c in df.columns]).select_dtypes(include=[np.number]).copy()
    num = num.replace([np.inf, -np.inf], np.nan)
    wcols = [c for c in num.columns if _WINDOW_LIKE.match(c)]
    for c in wcols:
        num[c] = num[c].where(num[c] != -1, 0)
    nan_rows = num.isna().any(axis=1).to_numpy()
    if impute:
        num = num.fillna(num.median(numeric_only=True))
        log.add("NaN/inf imputed", 0, f"{int(nan_rows.sum())} rows had NaN/inf; filled with the column median")
    else:
        log.add("NaN / inf", nan_rows.sum(), "rows with NaN or ±inf (e.g. Flow Bytes/s on zero-duration flows); dropped, not imputed")
        num, raw, fam = num[~nan_rows], raw[~nan_rows], fam[~nan_rows]
    bad = np.zeros(len(num), dtype=bool)
    for c in num.columns:
        if _COUNT_LIKE.match(c):
            bad |= (num[c] < 0).to_numpy()
    log.add("impossible negatives", bad.sum(), "negative duration / packet / byte counts")
    num, raw, fam = num[~bad], raw[~bad], fam[~bad]
    out = num.copy()
    out["label"], out["label_raw"] = fam.to_numpy(), raw.to_numpy()
    dup = out.duplicated(keep="first").to_numpy()
    log.add("exact duplicates", dup.sum(), "identical rows (all features and label); first occurrence kept")
    out = out[~dup]
    if drop_constant:
        const = [c for c in out.columns if c not in ("label", "label_raw") and c not in protect and out[c].nunique(dropna=True) <= 1]
        if const:
            out = out.drop(columns=const)
            log.columns_dropped["constant columns"] = const
    log.rows_out = len(out)
    log.class_after = {str(k): int(v) for k, v in out["label"].value_counts().items()}
    return out.reset_index(drop=True), log
