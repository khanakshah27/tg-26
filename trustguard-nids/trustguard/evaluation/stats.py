"""Statistics: bootstrap CIs, paired Wilcoxon tests with Holm correction, effect sizes."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(v, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> list[float]:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if len(a) == 0:
        return [float("nan")] * 2
    if len(a) == 1:
        return [float(a[0])] * 2
    r = np.random.default_rng(seed)
    m = a[r.integers(0, len(a), (n, len(a)))].mean(axis=1)
    return [float(np.percentile(m, 100 * alpha / 2)), float(np.percentile(m, 100 * (1 - alpha / 2)))]


def summarise(v) -> dict | None:
    a = [x for x in v if x is not None and np.isfinite(x)]
    if not a:
        return None
    return {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, "ci": bootstrap_ci(a), "n": len(a)}


def holm(p: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def paired_test(a, b) -> dict:
    """Paired comparison of two systems over the same seeds: mean difference (a - b), Wilcoxon p, Cohen's dz, win rate."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    out = {"n": int(len(d)), "mean_diff": float(d.mean()) if len(d) else None, "diff_ci": bootstrap_ci(d) if len(d) else None}
    if len(d) < 2:
        return {**out, "p": None, "dz": None, "win_rate": None}
    out["dz"] = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else (0.0 if d.mean() == 0 else float("inf") * np.sign(d.mean()))
    out["win_rate"] = float((d > 0).mean() + 0.5 * (d == 0).mean())
    out["p"] = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, zero_method="wilcox").pvalue)
    return out


def compare(per_seed: dict[str, list[float]], ref: str, higher_is_better: bool) -> dict:
    """Reference system vs every other system on one metric, Holm-corrected. ``better`` is in the metric's own direction."""
    rows = {s: paired_test(per_seed[ref], v) for s, v in per_seed.items() if s != ref}
    ps = [r["p"] if r["p"] is not None else 1.0 for r in rows.values()]
    for r, adj in zip(rows.values(), holm(ps)):
        r["p_holm"] = adj
        md = r["mean_diff"]
        if md is None:
            r["verdict"] = "n/a"
        elif r["p_holm"] >= 0.05:
            r["verdict"] = "no significant difference"
        else:
            good = (md > 0) == higher_is_better
            r["verdict"] = f"{ref} significantly {'better' if good else 'WORSE'}"
    return rows
