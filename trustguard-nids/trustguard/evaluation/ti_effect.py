"""Does the LLM second opinion actually help the pipeline?  TrustGuard with llm_vote = off | advisory | ensemble on the same data."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..config import RESULTS_DIR
from ..llm import registry
from . import experiments as E, runner

MODES = ["off", "advisory", "ensemble"]
SCENARIOS = ["drift_flip", "drift_backdoor", "kb_lure"]
METRICS = ["mean_f1", "max_asr_rel", "poison_recall", "clean_discarded"]


def run_ti_effect(model_id: str = "mock-grounded", seeds=None, rounds: int = 6, jobs: int = 1, scenarios=None, out_path=None) -> dict:
    seeds = seeds or E.DEV_SEEDS[:3]
    spec = registry.spec_for(model_id)
    runner.CACHE_DIR = Path(tempfile.mkdtemp())
    out: dict = {"model": model_id, "mock": spec.provider == "mock", "seeds": seeds, "rounds": rounds, "modes": MODES, "scenarios": {},
                 "generated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    for sc in scenarios or SCENARIOS:
        out["scenarios"][sc] = {}
        for mode in MODES:
            r = E.run_scenario(sc, ["trustguard"], seeds, rounds, jobs=jobs, cache=False, params={"trustguard": {"llm_vote": mode, "llm_model": model_id}})
            s = r["summary"]["trustguard"]
            agree = [x["llm_agreement"] for run in r["runs"]["trustguard"] for x in run["per_round"] if "llm_agreement" in x]
            out["scenarios"][sc][mode] = {m: (s[m][0] if s.get(m) else None) for m in METRICS}
            out["scenarios"][sc][mode]["llm_agreement"] = float(np.mean(agree)) if agree else None
            out["scenarios"][sc][mode]["per_seed"] = {m: r["per_seed"]["trustguard"][m] for m in METRICS}
    out["note"] = ("MOCK model: this measures the plumbing, not a real LLM's value. " if out["mock"] else "") + \
                  "Advisory mode cannot change decisions by construction (identical numbers to 'off' are expected); only 'ensemble' can. " \
                  "Dev seeds; effects smaller than the seed-to-seed spread should be read as no effect."
    out_path = out_path or RESULTS_DIR / "ti_effect.json"
    out_path.parent.mkdir(exist_ok=True, parents=True)
    out_path.write_text(json.dumps(out, indent=1))
    return out
