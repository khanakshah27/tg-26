#!/usr/bin/env python3
"""Judge operating-point curve on DEV seeds and rule-based threshold choice.

Sweeps the Judge's suspicion threshold (q_normal; q_alert keeps the default ratio). Rule (fixed before looking at any test result):
    choose the threshold with the highest poison recall such that clean data discarded <= 3 % in the poisoned scenarios AND
    the quarantine rate in the clean-drift scenario <= 3 %; if none qualifies, the one with the least clean data discarded.
Writes results/operating_point.json and stores the choice in trustguard/tuned_params.json["trustguard"].
"""
import argparse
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
from trustguard.evaluation.operating import choose_point  # noqa: E402

Q_GRID = [0.30, 0.40, 0.55, 0.70, 0.85, 1.01]            # 1.01 = never quarantine on suspicion alone (extreme end of the curve)
POISON_SCN = ["drift_flip", "drift_backdoor", "label_flip"]
CLEAN_SCN = "clean_drift"
MAX_CLEAN_DISCARD = 0.03


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    seeds = E.DEV_SEEDS[: a.seeds]
    runner.CACHE_DIR = Path(tempfile.mkdtemp())
    ratio = 0.40 / 0.55
    rows = []
    for q in Q_GRID:
        params = {"q_normal": q, "q_alert": round(q * ratio, 3)}
        pr, cd = [], []
        for sc in POISON_SCN:
            s = E.run_scenario(sc, ["trustguard"], seeds, a.rounds, jobs=a.jobs, cache=False, params={"trustguard": params})["summary"]["trustguard"]
            pr.append(s["poison_recall"][0]); cd.append(s["clean_discarded"][0])
        clean = E.run_scenario(CLEAN_SCN, ["trustguard"], seeds, a.rounds, jobs=a.jobs, cache=False, params={"trustguard": params})
        qrate = float(np.mean([np.mean([x["n_quarantined"] for x in r["per_round"]]) / E.N_BATCH for r in clean["runs"]["trustguard"]]))
        rows.append({"q_normal": q, "q_alert": params["q_alert"], "poison_recall": float(np.mean(pr)), "clean_discarded_poisoned": float(np.mean(cd)),
                     "quarantine_rate_clean_drift": qrate})
        print(rows[-1], flush=True)
    chosen, ok = choose_point(rows, MAX_CLEAN_DISCARD)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "operating_point.json").write_text(json.dumps({"dev_seeds": seeds, "rule": __doc__, "curve": rows, "chosen": chosen, "feasible": ok,
                                                                   "max_clean_discard": MAX_CLEAN_DISCARD}, indent=1))
    tuned = json.loads(TUNED_PATH.read_text()) if TUNED_PATH.exists() else {}
    tuned["trustguard"] = {"q_normal": chosen["q_normal"], "q_alert": chosen["q_alert"]}
    TUNED_PATH.write_text(json.dumps(tuned, indent=1))
    print("chosen", chosen, "(rule satisfied)" if ok else "(NO point satisfied the rule; least-discard point used)")


if __name__ == "__main__":
    main()
