#!/usr/bin/env python3
"""Run the TrustGuard-NIDS evaluation and write results/experiments.json (+ RESULTS.md).

Protocol: thresholds, calibration and hyper-parameters are fixed on DEV seeds (0-4). Headline tables use disjoint TEST seeds (100-119).

    python scripts/run_experiments.py --quick --jobs 4          # < 10 min smoke profile (2 test seeds, 6 rounds, 4 scenarios)
    python scripts/run_experiments.py --jobs 4                  # full protocol: 10 test seeds, 12 rounds, all scenarios, ablations, sweeps
    python scripts/run_experiments.py --jobs 4 --resume         # reuse finished (scenario, system, seed) runs from results/cache/
    python scripts/run_experiments.py --protocol dev            # development seeds (use these when tuning, never the test seeds)
    python scripts/run_experiments.py --dataset cic-ids2017     # processed/raw real data (see README: you must supply the files)
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from trustguard.config import RESULTS_DIR  # noqa: E402
from trustguard.evaluation.experiments import (ABLATIONS, CORE_SYSTEMS, DEV_SEEDS, SCENARIOS, SYSTEM_LABEL, SYSTEMS, TEST_SEEDS, make_stream,  # noqa: E402
                                              run_scenario, save_results)
from trustguard.evaluation.report import write_markdown  # noqa: E402

SWEEP_RATES = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--protocol", choices=["test", "dev"], default="test")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--resume", action="store_true", help="reuse cached (scenario, system, seed) results")
    ap.add_argument("--dataset", default="synthetic", help="synthetic | cic-ids2017 | unsw-nb15 | metasploit (lab captures or mock fixtures)")
    ap.add_argument("--out", default="experiments.json")
    ap.add_argument("--no-sweeps", action="store_true")
    ap.add_argument("--no-ablations", action="store_true")
    a = ap.parse_args()

    pool = TEST_SEEDS if a.protocol == "test" else DEV_SEEDS
    n_seeds, rounds = (2, 6) if a.quick else (min(a.seeds, len(pool)), a.rounds)
    seeds = pool[:n_seeds]
    stream = make_stream(a.dataset)
    prov = getattr(stream, "provenance", {"dataset": a.dataset})
    if getattr(stream, "mock", False):
        print("lab stream: MOCK fixtures, not real captures")
    main_scn = ["clean_drift", "label_flip", "backdoor", "drift_both_kb"] if a.quick else list(SCENARIOS)
    systems = CORE_SYSTEMS + ["combined"] if a.quick else SYSTEMS
    # scenarios where each component can matter: ordinary attacks, thin attacks that slip past the Judge, a lure that targets the fact-checker, hostile batches
    abl_scn = ["drift_flip", "drift_backdoor", "drift_both_kb", "thin_backdoor", "kb_lure", "hostile_batch"]
    abl_seeds = seeds[: min(5, len(seeds))]
    out = {"dataset": a.dataset, "provenance": prov, "seeds": seeds, "rounds": rounds,
           "protocol": {"name": a.protocol, "dev_seeds": DEV_SEEDS, "test_seeds": TEST_SEEDS, "seeds_used": seeds, "quick": a.quick,
                        "note": "Thresholds, calibration, hyper-parameters and prompts are fixed on the dev seeds; the headline tables use the disjoint test seeds."},
           "scenarios": {}, "ablations": {}, "sweeps": {}, "labels": SYSTEM_LABEL,
           "scenario_titles": {k: v["title"] for k, v in SCENARIOS.items()}}
    kw = dict(dataset=a.dataset, jobs=a.jobs, cache=a.resume, verbose=False)
    t0 = time.time()
    for sc in main_scn:
        print(f"[{time.time() - t0:6.0f}s] scenario {sc} ({len(systems)} systems x {len(seeds)} seeds)", flush=True)
        out["scenarios"][sc] = run_scenario(sc, systems, seeds, rounds, **kw)
        save_results(out, a.out)
    if not a.quick and not a.no_ablations:
        for sc in abl_scn:
            print(f"[{time.time() - t0:6.0f}s] ablation {sc}", flush=True)
            out["ablations"][sc] = run_scenario(sc, ["trustguard"] + ABLATIONS, abl_seeds, rounds, **kw)
            save_results(out, a.out)
    if not a.no_sweeps:
        sw_sys = ["always-update", "drift-adaptive", "poison-defended", "trustguard"]
        rates = SWEEP_RATES if not a.quick else [0.05, 0.20]
        for kind, scn in (("flip", "drift_flip"), ("backdoor", "drift_backdoor")):
            out["sweeps"][kind] = {}
            for r in rates:
                print(f"[{time.time() - t0:6.0f}s] sweep {kind} {r:.0%}", flush=True)
                out["sweeps"][kind][str(r)] = run_scenario(scn, sw_sys, abl_seeds, rounds, poison_rate=r, **kw)["summary"]
                save_results(out, a.out)
    out["elapsed_seconds"] = round(time.time() - t0)
    p = save_results(out, a.out)
    write_markdown(out, RESULTS_DIR / "RESULTS.md")
    print("saved", p, "in", out["elapsed_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
