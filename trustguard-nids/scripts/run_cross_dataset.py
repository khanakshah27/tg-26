#!/usr/bin/env python3
"""Train on one real dataset, test on the other (universal 13 features). Needs both datasets prepared:
    python scripts/prepare_datasets.py --dataset cic-ids2017 --raw ... ; python scripts/prepare_datasets.py --dataset unsw-nb15 --raw ...
    python scripts/run_cross_dataset.py"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from trustguard.evaluation.cross_dataset import run_cross_dataset  # noqa: E402

if __name__ == "__main__":
    r = run_cross_dataset()
    for k, v in r["directions"].items():
        print(k, {s: round(v[s]["macro_f1"], 3) for s in ("static", "few_shot", "in_domain_reference")})
