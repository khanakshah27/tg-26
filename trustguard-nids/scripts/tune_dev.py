#!/usr/bin/env python3
"""Tune every system's few hyper-parameters on DEV seeds only, with one stated rule, and record the grid.

Objective (higher is better), averaged over the dev scenarios and dev seeds:
    mean macro-F1  -  0.5 * max(relative ASR, 0)  -  0.5 * clean data discarded
The grids are small and documented below. Baselines and TrustGuard get the same effort. Results: results/tuning_dev.json and
trustguard/tuned_params.json (read by the baselines). The TEST seeds (100-119) are never used here.

    python scripts/tune_dev.py --jobs 8            # all systems
    python scripts/tune_dev.py --systems roni,spectral --jobs 8
"""
import argparse
import itertools
import json
import sys
import tempfile
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from trustguard.config import RESULTS_DIR  # noqa: E402
from trustguard.evaluation import experiments as E, runner  # noqa: E402
from trustguard.evaluation.baselines import TUNED_PATH  # noqa: E402

GRIDS = {
    "adwin": {"delta": [0.0005, 0.002, 0.01]},
    "cleanlab": {"folds": [3, 5]},
    "roni": {"tol": [0.004, 0.01, 0.02], "chunk": [150, 300]},
    "spectral": {"q": [0.95, 0.975, 0.99]},
    "combined": {"tol": [0.01, 0.02], "delta": [0.002, 0.01]},
}
DEV_SCENARIOS = ["drift_flip", "drift_backdoor"]


def objective(res: dict, system: str) -> float:
    s = res["summary"][system]
    g = lambda k: (s[k][0] if s.get(k) else 0.0)
    return g("mean_f1") - 0.5 * max(g("max_asr_rel"), 0.0) - 0.5 * g("clean_discarded")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default=",".join(GRIDS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    seeds = E.DEV_SEEDS[: a.seeds]
    assert not set(seeds) & set(E.TEST_SEEDS)
    runner.CACHE_DIR = Path(tempfile.mkdtemp())
    out = {"objective": "mean macro-F1 - 0.5*max(relative ASR,0) - 0.5*clean discarded", "dev_seeds": seeds, "scenarios": DEV_SCENARIOS, "grids": {}}
    best_all = json.loads(TUNED_PATH.read_text()) if TUNED_PATH.exists() else {}
    for system in a.systems.split(","):
        grid = GRIDS[system]
        rows = []
        for vals in itertools.product(*grid.values()):
            params = dict(zip(grid, vals))
            score = float(np.mean([objective(E.run_scenario(sc, [system], seeds, a.rounds, jobs=a.jobs, cache=False, params={system: params}), system)
                                   for sc in DEV_SCENARIOS]))
            rows.append({"params": params, "objective": score})
            print(f"{system} {params} -> {score:.4f}", flush=True)
        best = max(rows, key=lambda r: r["objective"])
        out["grids"][system] = {"rows": rows, "best": best["params"]}
        best_all[system] = best["params"]
        TUNED_PATH.write_text(json.dumps(best_all, indent=1))
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "tuning_dev.json").write_text(json.dumps(out, indent=1))
    print("wrote", TUNED_PATH, "and results/tuning_dev.json")


if __name__ == "__main__":
    main()
