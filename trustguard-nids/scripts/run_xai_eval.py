#!/usr/bin/env python3
"""Measure explanation quality:  python scripts/run_xai_eval.py [--quick]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trustguard.evaluation.xai_eval import run_xai_eval  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    run_xai_eval(a.seed, quick=a.quick)
    print("wrote results/xai_eval.json and results/XAI_EVAL.md")
