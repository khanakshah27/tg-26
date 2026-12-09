"""``LabStream``: lab flows with the same ``sample(n, s, rng)`` interface as SyntheticStream / RealStream.

Phases are capture sessions (sorted by the ``session`` column, else by file name); the drift knob ``s`` moves
from the earliest to the latest session, i.e. from one lab condition to another.  Uses imported captures from
``data/redteam_captures/`` when present, otherwise the labelled mock fixtures in ``data/redteam_samples/``.
"""
from __future__ import annotations

import pandas as pd

from ..config import DATA_DIR
from ..data.loaders import RealStream
from .flows import flows_from_csv, to_matrix
from .mock import SAMPLES_DIR, write_samples

CAPTURES_DIR = DATA_DIR / "redteam_captures"


class LabStream(RealStream):
    def __init__(self, phases, name: str, mock: bool) -> None:
        super().__init__(phases, name)
        self.mock = mock


def load_lab_stream(captures_dir=None, samples_dir=None) -> LabStream:
    cap, smp = captures_dir or CAPTURES_DIR, samples_dir or SAMPLES_DIR
    files = sorted(cap.glob("*.csv")) if cap.exists() else []
    mock = not files
    if mock:
        if not sorted(smp.glob("*.csv")):
            write_samples()
        files = sorted(smp.glob("*.csv"))
    frames = [flows_from_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    if "session" in df.columns and df["session"].nunique() > 1:
        phases = [to_matrix(g) for _, g in sorted(df.groupby("session"))]
    else:
        phases = [to_matrix(f) for f in frames]
    if len(phases) == 1:
        X, y = phases[0]
        h = len(y) // 2
        phases = [(X[:h], y[:h]), (X[h:], y[h:])]
    return LabStream(phases, "lab-mock" if mock else "lab-capture", mock)
