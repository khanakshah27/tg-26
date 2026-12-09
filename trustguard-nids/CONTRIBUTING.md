# Contributing

Run `python -m pytest -q` before every change (about 5 minutes on 8 cores). Keep code typed and small; new public functions get docstrings and tests.

## Evaluation rules (the part that protects the results)
* **Tune on dev seeds only** (`DEV_SEEDS = 0-4`); headline tables use `TEST_SEEDS = 100-119`. Never choose a threshold, hyper-parameter or prompt after looking at test results.
* Report weak results. A change that makes numbers worse but more honest stays.
* Label provenance: synthetic / CIC-IDS2017 / UNSW-NB15 / lab (mock or real) and mock-LLM vs real-LLM must be visible in JSON, markdown and UI.

## Add a dataset
1. Add a label mapper (`map_<name>_label`) and a converter to the 13 universal features in `trustguard/data/loaders.py`; list the raw columns it needs (`<NAME>_REQUIRED`) so cleaning never drops them.
2. Extend `scripts/prepare_datasets.py` (blocks, split plan) and the card text; add a fabricated fixture to `tests/fixtures.py` and tests in `tests/test_cleaning_splits.py`.
3. Never add identifiers (IPs, ports, ids, timestamps) as features (`features_rich.IDENTIFIER`).

## Add a baseline
Subclass `BaseNIDS` in `trustguard/evaluation/baselines.py` (same detector, buffer and one retrain per round; report `extra_fits` if you fit extra models), register it in `experiments.make_system`, `STRONG_BASELINES`, `SYSTEM_LABEL`, add a small grid to `scripts/tune_dev.py`, and a test in `tests/test_baselines_scenarios.py`.

## Add a scenario or attack
Add the poison kind to `data/poisoning.apply_poison` (return `X, y, mask`), a `SCENARIOS` entry in `evaluation/experiments.py` (and a stamper in `scenario_trigger` if it is a backdoor), and a test. Include adaptive variants: they show where the defence fails.

## Add a metric
Put it in `evaluation/metrics.py` with a test on hand-made inputs; per-round values go in `run_one`, per-seed aggregates in `per_seed_metrics`, and `HIGHER_BETTER` if it should be tested for significance.
