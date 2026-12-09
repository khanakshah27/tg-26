#!/usr/bin/env python3
"""Export a blind, stratified sample (>= 60 items) of model outputs for human rating, or score the ratings.

    python scripts/export_human_review.py                 # writes results/llm_human_review.csv (+ _key.csv with model names)
    python scripts/export_human_review.py --score         # after two raters filled rater1_* / rater2_* (1-5): kappa, means, validity of the automatic checks
Mock-model items are marked in the key file only; do not rate mock output as if it were a real model's."""
import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from trustguard.evaluation import human_review as H  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--models", help="comma-separated model ids (default: every available model)")
    ap.add_argument("--min-items", type=int, default=60)
    ap.add_argument("--mock-only", action="store_true")
    a = ap.parse_args()
    if a.score:
        print(json.dumps(H.score_ratings(), indent=1))
    else:
        rows, key = H.collect(a.models.split(",") if a.models else None, a.min_items, mock_only=a.mock_only)
        p, k = H.export_csv(rows, key)
        print(f"wrote {len(rows)} items to {p} (model key in {k})")
