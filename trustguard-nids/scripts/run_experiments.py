#!/usr/bin/env python3
"""Run the full TrustGuard-NIDS evaluation and write results/experiments.json (+ RESULTS.md).

Usage:
    python scripts/run_experiments.py                 # full suite (about 45-60 min on 2 cores)
    python scripts/run_experiments.py --quick         # 1 seed, fewer scenarios (about 8 min)
    python scripts/run_experiments.py --dataset cic-ids2017   # use real CSVs in data/real/cic-ids2017
"""
import argparse, json, sys, time, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from trustguard.config import RESULTS_DIR
from trustguard.evaluation.experiments import (ABLATIONS, SCENARIOS, SYSTEMS, SYSTEM_LABEL, run_scenario, save_results)
from trustguard.evaluation.report import write_markdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--dataset", default="synthetic", help="synthetic | cic-ids2017 | unsw-nb15 | metasploit (lab captures or mock fixtures)")
    ap.add_argument("--out", default="experiments.json")
    ap.add_argument("--no-sweeps", action="store_true")
    a = ap.parse_args()

    stream = None
    if a.dataset == "metasploit":          # lab captures you imported, else the labelled MOCK fixtures
        from trustguard.redteam.dataset import load_lab_stream
        stream = load_lab_stream()
        print("lab stream:", stream.name, "(MOCK fixtures, not real captures)" if stream.mock else "(imported lab captures)")
    elif a.dataset != "synthetic":
        from trustguard.data.loaders import load_dataset
        stream = load_dataset(a.dataset)
    seeds = list(range(1 if a.quick else a.seeds))
    abl_seeds = seeds[:2]
    main_scn = ["clean_drift", "label_flip", "backdoor", "drift_flip", "drift_backdoor", "drift_both_kb"] if a.quick else list(SCENARIOS)
    abl_scn = ["drift_flip", "drift_backdoor", "drift_both_kb"]
    out = {"dataset": a.dataset, "seeds": seeds, "rounds": a.rounds, "scenarios": {}, "ablations": {}, "sweeps": {},
           "labels": SYSTEM_LABEL, "scenario_titles": {k: v["title"] for k, v in SCENARIOS.items()}}
    t0 = time.time()
    for sc in main_scn:
        print(f"[{time.time() - t0:6.0f}s] scenario {sc} ({len(SYSTEMS)} systems x {len(seeds)} seeds)", flush=True)
        out["scenarios"][sc] = run_scenario(sc, SYSTEMS, seeds, a.rounds, stream=stream)
        save_results(out, a.out)
    if not a.quick:
        for sc in abl_scn:
            print(f"[{time.time() - t0:6.0f}s] ablation {sc}", flush=True)
            out["ablations"][sc] = run_scenario(sc, ["trustguard"] + ABLATIONS, abl_seeds, a.rounds, stream=stream)
            save_results(out, a.out)
    if not a.no_sweeps:
        sw_sys = ["always-update", "drift-adaptive", "poison-defended", "trustguard"]
        flips = [0.10, 0.20, 0.30, 0.40] if not a.quick else [0.10, 0.30]
        bds = [0.02, 0.04, 0.06, 0.10] if not a.quick else [0.02, 0.06]
        out["sweeps"]["flip"] = {}; out["sweeps"]["backdoor"] = {}
        for r in flips:
            print(f"[{time.time() - t0:6.0f}s] sweep flip {r}", flush=True)
            out["sweeps"]["flip"][str(r)] = run_scenario("drift_flip", sw_sys, abl_seeds, a.rounds, poison_rate=r, stream=stream)["summary"]
            save_results(out, a.out)
        for r in bds:
            print(f"[{time.time() - t0:6.0f}s] sweep backdoor {r}", flush=True)
            out["sweeps"]["backdoor"][str(r)] = run_scenario("drift_backdoor", sw_sys, abl_seeds, a.rounds, poison_rate=r, stream=stream)["summary"]
            save_results(out, a.out)
    out["elapsed_seconds"] = round(time.time() - t0)
    p = save_results(out, a.out)
    write_markdown(out, RESULTS_DIR / "RESULTS.md")
    print("saved", p, "in", out["elapsed_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
