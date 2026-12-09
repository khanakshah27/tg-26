"""The single Explanation schema used by every phase."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

PHASES = ("detector", "judge", "ti_validator", "trust", "gate", "genai")


@dataclass
class Factor:
    name: str                 # plain-language name
    contribution: float       # signed or 0..1 weight, see ``direction``
    direction: str = "supports"   # supports | opposes | neutral   (relative to the decision)
    detail: str = ""

    def to_dict(self) -> dict:
        return {**asdict(self), "contribution": round(float(self.contribution), 4)}


@dataclass
class Explanation:
    phase: str
    decision: str
    summary: str
    top_factors: list[Factor] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    counterfactual: str | None = None
    faithfulness: float | None = None
    method: str = ""          # how it was computed (so a reader knows what the numbers mean)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["top_factors"] = [f.to_dict() for f in self.top_factors]
        if self.faithfulness is not None:
            d["faithfulness"] = round(float(self.faithfulness), 4)
        return d
