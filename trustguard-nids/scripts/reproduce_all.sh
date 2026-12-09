#!/usr/bin/env bash
# Regenerate every table and figure. Dev-seed steps (tuning, operating point, sensitivity) run first; the headline
# experiments then use the disjoint TEST seeds. Usage:  JOBS=8 scripts/reproduce_all.sh        (add QUICK=1 for the < 10 min smoke profile)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
JOBS=${JOBS:-4}
Q=${QUICK:+--quick}
echo "== 1/9 detector hyper-parameters (dev seeds)";  $PY scripts/tune_detector.py
echo "== 2/9 baseline hyper-parameters (dev seeds)";  $PY scripts/tune_dev.py --jobs "$JOBS"
echo "== 3/9 Judge operating point (dev seeds)";      $PY scripts/operating_point.py --jobs "$JOBS"
echo "== 4/9 sensitivity (dev seeds)";                $PY scripts/run_sensitivity.py --jobs "$JOBS"
echo "== 5/9 headline experiments (TEST seeds)";      $PY scripts/run_experiments.py $Q --jobs "$JOBS" --resume
echo "== 6/9 detector, retrieval and XAI studies";    $PY scripts/run_detector_eval.py; $PY scripts/run_retrieval_eval.py; $PY scripts/run_xai_eval.py
echo "== 7/9 LLM second opinion effect";              $PY scripts/run_ti_effect.py --jobs "$JOBS"
echo "== 8/9 LLM / SLM evaluation (mock-only here; real models: docs/RUN_REAL_LLM_EVAL.md)"; $PY scripts/run_llm_eval.py --mock-only
echo "== 9/9 human-review sheet";                     $PY scripts/export_human_review.py
echo "done: results/RESULTS.md, results/*.json"
