#!/usr/bin/env python3
"""Detector study:  python scripts/run_detector_eval.py            (synthetic, test seeds)
                   python scripts/run_detector_eval.py --processed data/processed/cic-ids2017   (universal vs richer features on real data you prepared)"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from trustguard.evaluation.detector_eval import run_detector_eval, run_feature_set_eval  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", help="processed dataset directory (adds the universal-vs-rich feature comparison)")
    a = ap.parse_args()
    r = run_detector_eval()
    print({k: round(v["macro_f1"], 4) for k, v in r["variants"].items()}, {k: round(v["ece"], 4) for k, v in r["calibration"].items()})
    if a.processed:
        f = run_feature_set_eval(a.processed)
        print({k: round(v["macro_f1"], 4) for k, v in f["feature_sets"].items()})
