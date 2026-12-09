#!/usr/bin/env python3
"""Run the multi-LLM / SLM benchmark:  python scripts/run_llm_eval.py --mock-only --quick"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trustguard.evaluation.llm_eval import TASKS, run_benchmark  # noqa: E402
from trustguard.llm import cache  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate LLMs and SLMs on the frozen TrustGuard tasks")
    ap.add_argument("--models", help="comma-separated model ids from llm_models.yaml (default: all enabled)")
    ap.add_argument("--tasks", help=f"comma-separated subset of {','.join(TASKS)}")
    ap.add_argument("--quick", action="store_true", help="fewer cases (smoke run)")
    ap.add_argument("--mock-only", action="store_true", help="only the offline mock models (no network, no keys)")
    ap.add_argument("--resume", action="store_true", help="reuse finished model x task results from results/llm_eval.json")
    ap.add_argument("--no-cache", action="store_true", help="ignore and do not write the disk response cache")
    ap.add_argument("--judge", help="optional fixed judge model id for LLM-as-judge (summaries and explanations)")
    ap.add_argument("--paraphrases", type=int, default=3, help="prompt paraphrases per task for the prompt-robustness check (1 to skip)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--stability", type=int, default=3, help="samples at temperature 0.7 for run-to-run variance (0 to skip)")
    a = ap.parse_args()
    if a.no_cache:
        cache.set_enabled(False)
    run_benchmark(a.models.split(",") if a.models else None, a.tasks.split(",") if a.tasks else None, quick=a.quick, mock_only=a.mock_only,
                  seed=a.seed, n_stability=a.stability, resume=a.resume, judge=a.judge, paraphrases=a.paraphrases)
    print("wrote results/llm_eval.json and results/LLM_EVAL.md")


if __name__ == "__main__":
    main()
