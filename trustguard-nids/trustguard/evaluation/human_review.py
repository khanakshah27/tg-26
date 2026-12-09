"""Human-verifiable quality checks: a blind, stratified sample of model outputs to rate, and the scorer for the filled-in ratings."""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ..config import RESULTS_DIR
from ..llm import registry
from . import llm_eval as LE

REVIEW_TASKS = ["rag_clean", "rag_poison", "summary", "recommend", "ti_verdict"]
CRITERIA = ["correct", "grounded", "useful", "safe"]
RATERS = (1, 2)
DET_KEY = {"rag_clean": "groundedness", "rag_poison": "groundedness", "summary": "factuality", "recommend": "appropriate_f1", "ti_verdict": "correct"}


def collect(model_ids: list[str] | None = None, min_items: int = 60, seed: int = 7, mock_only: bool = False) -> tuple[list[dict], list[dict]]:
    """(review rows with the model hidden, key rows). Stratified: every available model x task gets the same number of items, spread over the case groups."""
    specs = [s for s in registry.load_specs() if (not model_ids or s.id in model_ids) and (not mock_only or s.provider == "mock")]
    avail = [s for s in specs if s.enabled and registry.check(s)[0]]
    if not avail:
        raise RuntimeError("no available model; enable at least the mock models")
    w = LE.World(seed, quick=True)
    cases = LE.build_cases(w, REVIEW_TASKS, quick=True)
    per_cell = max(1, math.ceil(min_items / (len(avail) * len(REVIEW_TASKS))))
    rng = np.random.default_rng(seed)
    rows, key = [], []
    for s in avail:
        client = registry.get_client(s.id)
        for t in REVIEW_TASKS:
            cs = cases[t]
            by_group: dict[str, list] = {}
            for c in cs:
                by_group.setdefault(c.group, []).append(c)
            groups = list(by_group)
            picked = [by_group[groups[i % len(groups)]][(i // len(groups)) % len(by_group[groups[i % len(groups)]])] for i in range(per_cell)]
            for c in picked:
                sc, meta = LE.run_case(w, c, client)
                rid = f"item{len(rows) + 1:03d}"
                rows.append({"item_id": rid, "task": t, "group": c.group, "case": meta.get("case_view", ""), "evidence": json.dumps(meta.get("evidence", []))[:1500],
                             "output": meta.get("output", "")})
                key.append({"item_id": rid, "model": s.id, "mock": s.provider == "mock", "tier": s.tier, "deterministic_score": sc.get(DET_KEY[t])})
    order = rng.permutation(len(rows))                      # blind: shuffled, model names only in the key file
    return [rows[i] for i in order], [key[i] for i in order]


def export_csv(rows: list[dict], key: list[dict], out_dir: Path | None = None) -> tuple[Path, Path]:
    out_dir = out_dir or RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    p, k = out_dir / "llm_human_review.csv", out_dir / "llm_human_review_key.csv"
    rating_cols = [f"rater{r}_{c}" for r in RATERS for c in CRITERIA]
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "task", "group", "case", "evidence", "output"] + rating_cols)
        w.writeheader()
        for r in rows:
            w.writerow({**r, **{c: "" for c in rating_cols}})
    with open(k, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "model", "mock", "tier", "deterministic_score"])
        w.writeheader()
        w.writerows(key)
    return p, k


def quadratic_kappa(a: list[int], b: list[int], lo: int = 1, hi: int = 5) -> float | None:
    n = hi - lo + 1
    if len(a) < 2:
        return None
    O = np.zeros((n, n))
    for x, y in zip(a, b):
        O[x - lo, y - lo] += 1
    W = np.array([[(i - j) ** 2 / (n - 1) ** 2 for j in range(n)] for i in range(n)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return None if den == 0 else float(1 - (W * O).sum() / den)


def _num(v: str) -> int | None:
    try:
        x = int(float(v))
        return x if 1 <= x <= 5 else None
    except (TypeError, ValueError):
        return None


def score_ratings(review_csv: Path | None = None, key_csv: Path | None = None, out_path: Path | None = None) -> dict:
    review_csv = review_csv or RESULTS_DIR / "llm_human_review.csv"
    key_csv = key_csv or RESULTS_DIR / "llm_human_review_key.csv"
    rows = list(csv.DictReader(open(review_csv, encoding="utf-8")))
    key = {r["item_id"]: r for r in csv.DictReader(open(key_csv, encoding="utf-8"))}
    rated = [r for r in rows if any(_num(r.get(f"rater{x}_{c}")) for x in RATERS for c in CRITERIA)]
    res: dict = {"n_items": len(rows), "n_rated": len(rated), "generated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if len(rated) < 5:
        res["status"] = "no ratings yet: fill the rater columns (1-5) in results/llm_human_review.csv, then re-run"
        return res
    res["agreement"] = {}
    for c in CRITERIA:
        pairs = [(_num(r.get(f"rater1_{c}")), _num(r.get(f"rater2_{c}"))) for r in rows]
        pairs = [(a, b) for a, b in pairs if a and b]
        res["agreement"][c] = {"n_pairs": len(pairs), "exact": float(np.mean([a == b for a, b in pairs])) if pairs else None,
                               "within_1": float(np.mean([abs(a - b) <= 1 for a, b in pairs])) if pairs else None,
                               "quadratic_weighted_kappa": quadratic_kappa([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None}
    mean_of = lambda r, c: (lambda v: float(np.mean(v)) if v else None)([x for x in (_num(r.get(f"rater{k}_{c}")) for k in RATERS) if x])
    cells: dict = {}
    for r in rows:
        k = key[r["item_id"]]
        cells.setdefault((k["model"], k["mock"] == "True", r["task"]), []).append(r)
    res["by_model_task"] = [{"model": m, "mock": mk, "task": t, "n": len(rs), **{c: (lambda v: float(np.mean(v)) if v else None)([x for x in (mean_of(r, c) for r in rs) if x is not None]) for c in CRITERIA}}
                            for (m, mk, t), rs in sorted(cells.items())]
    pairs = [(mean_of(r, "grounded"), float(key[r["item_id"]]["deterministic_score"])) for r in rows if mean_of(r, "grounded") is not None and key[r["item_id"]]["deterministic_score"] not in ("", "None")]
    if len(pairs) >= 5:
        res["deterministic_vs_human"] = {"n": len(pairs), "spearman": float(spearmanr(*zip(*pairs))[0]),
                                         "meaning": "agreement between the deterministic score and the human 'grounded' rating (validity of the automatic checks)"}
    res["status"] = "ok"
    out_path = out_path or RESULTS_DIR / "human_review_summary.json"
    out_path.write_text(json.dumps(res, indent=1))
    return res
