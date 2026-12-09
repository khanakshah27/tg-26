#!/usr/bin/env python3
"""Sensitivity curves on DEV seeds (analysis, not tuning): one knob at a time, others at their tuned values.

Knobs: Judge threshold, trust threshold (0.35-0.60), gate tolerance, replay-buffer size, batch size.
Writes results/sensitivity.json (read by the Results page and RESULTS.md).
"""
import argparse
import json
import sys
import tempfile
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from trustguard.config import RESULTS_DIR  # noqa: E402
from trustguard.evaluation import experiments as E, runner  # noqa: E402

KNOBS = {
    "q_normal": ("Judge suspicion threshold", [0.30, 0.40, 0.55, 0.70, 0.85]),
    "trust_threshold": ("Trust threshold", [0.35, 0.45, 0.50, 0.60]),
    "max_val_drop": ("Gate tolerance (max accuracy drop)", [0.005, 0.015, 0.025, 0.05]),
    "buffer_cap": ("Replay-buffer size", [3000, 6000, 9000, 15000]),
    "n_batch": ("Batch size", [500, 1000, 1500, 2500]),
}
SCENARIOS = ["drift_backdoor", "drift_both_kb"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    seeds = E.DEV_SEEDS[: a.seeds]
    runner.CACHE_DIR = Path(tempfile.mkdtemp())
    out = {"dev_seeds": seeds, "scenarios": SCENARIOS, "knobs": {}}
    for k, (title, vals) in KNOBS.items():
        pts = []
        for v in vals:
            row = {"value": v}
            for sc in SCENARIOS:
                r = E.run_scenario(sc, ["trustguard"], seeds, a.rounds, jobs=a.jobs, cache=False, params={"trustguard": {k: v}})["summary"]["trustguard"]
                row[sc] = {m: (r[m][0] if r.get(m) else None) for m in ("mean_f1", "max_asr_rel", "poison_recall", "clean_discarded", "batch_seconds")}
            pts.append(row)
            print(k, v, {sc: round(row[sc]["mean_f1"], 3) for sc in SCENARIOS}, flush=True)
        out["knobs"][k] = {"title": title, "points": pts}
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "sensitivity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
