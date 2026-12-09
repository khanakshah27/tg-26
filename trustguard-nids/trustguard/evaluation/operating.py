"""Rule-based choice of the Judge's operating point (fixed before any test result is looked at)."""
from __future__ import annotations


def choose_point(rows: list[dict], max_clean: float = 0.03) -> tuple[dict, bool]:
    """Highest poison recall subject to clean data discarded <= ``max_clean`` in poisoned scenarios AND in the clean-drift scenario;
    if no point qualifies, the point with the least clean data discarded. Returns (point, rule_satisfied)."""
    ok = [r for r in rows if r["clean_discarded_poisoned"] <= max_clean and r["quarantine_rate_clean_drift"] <= max_clean]
    if ok:
        return max(ok, key=lambda r: r["poison_recall"]), True
    return min(rows, key=lambda r: r["clean_discarded_poisoned"] + r["quarantine_rate_clean_drift"]), False
