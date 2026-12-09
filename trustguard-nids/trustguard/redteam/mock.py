"""Mock lab: labelled flows from the synthetic generator, tagged ``source=mock-metasploit``.

It exists so tests and the UI work end to end with no lab. It is NOT real Metasploit output and every
consumer must show it as mock.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CLASSES, FEATURES, DATA_DIR
from ..data.synthetic import SyntheticStream
from .campaigns import BY_ID

SAMPLES_DIR = DATA_DIR / "redteam_samples"
MOCK_SOURCE = "mock-metasploit"


class MockLab:
    mock = True
    name = "mock lab"

    def __init__(self, seed: int = 0) -> None:
        self.stream = SyntheticStream()
        self.rng = np.random.default_rng(seed)

    def run(self, campaign_id: str, n: int = 200, session: int = 0) -> pd.DataFrame:
        c = BY_ID[campaign_id]
        s = min(1.0, 0.25 * session)             # later sessions drift a little (different lab conditions)
        X = self.stream.sample_class(c.family, n, s, self.rng)
        df = pd.DataFrame(X, columns=FEATURES)
        df["label"] = c.family
        df["campaign"] = c.id
        df["session"] = session
        df["source"] = MOCK_SOURCE
        return df

    def status(self) -> dict:
        return {"mock": True, "reachable": True, "note": "Mock mode: synthetic flows tagged mock-metasploit. No attack tool is involved."}


def write_samples(per_class: int = 150, sessions: int = 3, seed: int = 0) -> None:
    lab = MockLab(seed)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for s in range(sessions):
        parts = [lab.run(cid, per_class, s) for cid in BY_ID]
        pd.concat(parts, ignore_index=True).round(6).to_csv(SAMPLES_DIR / f"session_{s + 1}.csv", index=False)
