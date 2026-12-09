#!/usr/bin/env python3
"""Effect of the LLM second opinion on the pipeline (off / advisory / ensemble):  python scripts/run_ti_effect.py --model mock-grounded --jobs 4
Use a real model id from llm_models.yaml for a real result (see docs/RUN_REAL_LLM_EVAL.md); the mock only tests the plumbing."""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from trustguard.evaluation.ti_effect import run_ti_effect  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mock-grounded")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=6)
    a = ap.parse_args()
    r = run_ti_effect(a.model, rounds=a.rounds, jobs=a.jobs)
    for sc, modes in r["scenarios"].items():
        print(sc, {m: {k: (round(v, 3) if v is not None else None) for k, v in d.items() if k != "per_seed"} for m, d in modes.items()})
