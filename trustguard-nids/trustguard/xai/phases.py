"""Explanations for the Judge, TI validator, trust scoring, adaptation gate and GenAI output."""
from __future__ import annotations

import numpy as np

from ..config import CLASSES, FEATURE_PLAIN
from .schema import Explanation, Factor

SIGNAL_PLAIN = {
    "label_flip": "Labels disagree with nearly identical flows",
    "conflict": "Flows labelled 'normal' are confidently recognised as attacks",
    "influence": "Some samples would harm the trusted validation results",
    "backdoor": "A hidden trigger pattern was found",
}
COMPONENT_PLAIN = {
    "conflict": "Label contradicts the trusted model", "knn": "Label disagrees with similar flows",
    "influence": "Sample would hurt validation accuracy", "trigger": "Carries a hidden trigger",
}


def explain_judge(summary: dict) -> Explanation:
    """Batch-level: how much each signal contributed to the poisoning score and verdict."""
    ev = summary.get("evidence", {})
    factors = [Factor(SIGNAL_PLAIN[k], float(v), "supports" if v > 0.2 else "neutral",
                      {"label_flip": f"{summary['signals'].get('knn_inconsistency_rate', 0):.1%} of labels inconsistent",
                       "conflict": f"{summary['signals'].get('conflict_benign_rate', 0):.1%} confident conflicts",
                       "influence": f"{summary['signals'].get('harmful_influence_rate', 0):.1%} harmful-influence samples",
                       "backdoor": "trigger inspection"}[k]) for k, v in ev.items()]
    factors.append(Factor("Overall change in traffic shape (drift)", float(summary.get("shift_strength", 0)),
                          "supports" if summary.get("shift_strength", 0) >= 0.25 else "neutral",
                          f"domain-classifier AUC {summary['signals'].get('domain_auc', 0.5):.2f}"))
    factors.sort(key=lambda f: -f.contribution)
    shifted = [f"{s['label']} (KS {s['ks']})" for s in summary.get("shifted_features", [])]
    trig = summary.get("trigger") or {}
    return Explanation(
        phase="judge", decision=summary["verdict"], summary=summary["meaning"], top_factors=factors,
        method="signals are z-scored against a null measured on clean held-out batches; poison score = noisy-OR of the evidence",
        extra={"shifted_features": shifted, "poison_score": summary.get("poison_score"),
               "trigger": {"features": {FEATURE_PLAIN.get(k, k): v for k, v in trig.get("features", {}).items()},
                           "n_match": trig.get("n_match")} if trig.get("found") else None,
               "threshold": summary.get("threshold")})


def why_held(components: dict, suspicion: np.ndarray, i: int, reason: str = "") -> Explanation:
    """Per-sample: the top signal and its score for one held sample."""
    comp = {k: float(v[i]) for k, v in components.items()} if components else {}
    factors = sorted((Factor(COMPONENT_PLAIN[k], v, "supports" if v > 0.3 else "neutral") for k, v in comp.items()),
                     key=lambda f: -f.contribution)
    top = factors[0] if factors else None
    return Explanation(phase="judge", decision="held",
                       summary=reason or (f"Held mainly because: {top.name.lower()} ({top.contribution:.2f})." if top else "Held."),
                       top_factors=factors, method="per-sample suspicion = noisy-OR of conflict, k-NN, influence and trigger scores",
                       extra={"suspicion": float(suspicion[i])})


def explain_ti(validation: dict, kb_entries: dict | None = None) -> Explanation:
    """Which indicators matched which entries and why the verdict came out as it did."""
    top = validation.get("top_evidence", [])
    factors = []
    for t in top:
        title = kb_entries[t["id"]].title if kb_entries and t["id"] in kb_entries else t["id"]
        sign = "supports" if t["stance"] == "malicious" else "opposes"
        factors.append(Factor(title, float(t["relevance"] * t["trust"]), sign,
                              f"relevance {t['relevance']} × trust {t['trust']} · stance {t['stance']}"))
    ind = [i["label"] for i in validation.get("indicators", [])]
    v = validation["verdict"]
    why = {"supported": "the trusted evidence agrees with the label",
           "contradicted": "trusted evidence mostly says the opposite of the label",
           "inconclusive": "there is not enough clear evidence either way"}[v]
    return Explanation(phase="ti_validator", decision=v.upper(),
                       summary=f"{v.capitalize()}: {why}. Evidence share pointing to an attack: {validation['evidence_malicious_share']:.0%}; "
                               f"evidence strength: {validation['evidence_strength']:.0%}.",
                       top_factors=factors, evidence_ids=[t["id"] for t in top],
                       method="indicator phrases → trust-scored BM25 retrieval; weight = relevance × trust",
                       extra={"indicators": ind})


def explain_trust(report: dict) -> Explanation:
    """Component contributions to one entry's trust score (weighted geometric mean)."""
    from ..intel.trust import WEIGHTS
    comp = {"Source authority & signature": ("provenance", report["provenance"]),
            "Agreement with authoritative sources": ("consistency", report["consistency"]),
            "Freshness / not revoked": ("temporal", report["temporal"]),
            "Free of poisoning indicators": ("integrity", report["integrity"])}
    factors = [Factor(n, float(v), "supports" if v >= 0.6 else "opposes", f"weight {WEIGHTS[k]:.2f}")
               for n, (k, v) in comp.items()]
    factors.sort(key=lambda f: f.contribution)
    return Explanation(phase="trust", decision="eligible" if report["eligible"] else "excluded",
                       summary=f"Trust {report['trust']:.2f}: " + ("; ".join(report["reasons"][:3]) or "no concerns"),
                       top_factors=factors, evidence_ids=[report["id"]],
                       method="weighted geometric mean of four components (weakest first); below 0.45 the entry is never retrieved")


def explain_gate(update: dict, n_quarantined: int, n_total: int, cfg, counterfactual: dict | None = None) -> Explanation:
    """Why a batch was accepted / held / rolled back, plus a counterfactual."""
    d_f1 = update["val_f1_after"] - update["val_f1_before"]
    factors = [Factor("Change in trusted-validation accuracy (macro-F1)", d_f1, "supports" if d_f1 >= -cfg.max_val_drop else "opposes",
                      f"allowed drop {cfg.max_val_drop:.1%}"),
               Factor("Increase in back-door evasion", update["asr_delta"], "opposes" if update["asr_delta"] > cfg.max_asr_increase else "supports",
                      f"allowed increase {cfg.max_asr_increase:.0%}"),
               Factor("Share of batch held back", n_quarantined / max(n_total, 1), "opposes" if n_quarantined / max(n_total, 1) > cfg.hold_fraction else "neutral",
                      f"batch held if above {cfg.hold_fraction:.0%}")]
    cf = None
    if counterfactual:
        cf = (f"Had the {counterfactual['n_held']} held samples been used, the proxy model would have scored "
              f"macro-F1 {counterfactual['val_f1_with']:.3f} vs {counterfactual['val_f1_without']:.3f} without them, "
              f"and evasion under known triggers would have changed by {counterfactual['asr_delta_with']:+.0%}. "
              f"({counterfactual['method']})")
    return Explanation(phase="gate", decision=update["status"], summary=update["reason"], top_factors=factors, counterfactual=cf,
                       method="deterministic validation gate (the LLM is never part of this decision)")


def counterfactual_gate(updater, Xb, yb, quarantine: np.ndarray, known_triggers: list[dict]) -> dict | None:
    """Cheap proxy counterfactual: fit a small, fast model with vs without the quarantined samples
    (a depth-limited random forest on the replay buffer, not the full ensemble)."""
    if not quarantine.any():
        return None
    from sklearn.ensemble import RandomForestClassifier
    from ..features import to_log
    from ..data.poisoning import stamp_trigger
    from ..models.detector import macro_f1
    acc = ~quarantine
    base_X = np.vstack([updater.Xbuf, Xb[acc]]); base_y = np.r_[updater.ybuf, yb[acc]]
    all_X = np.vstack([base_X, Xb[quarantine]]); all_y = np.r_[base_y, yb[quarantine]]
    fit = lambda X, y: RandomForestClassifier(30, max_depth=10, n_jobs=2, random_state=0).fit(to_log(X), y)
    m0, m1 = fit(base_X, base_y), fit(all_X, all_y)
    f0 = macro_f1(updater.yv, m0.predict(to_log(updater.Xv))); f1 = macro_f1(updater.yv, m1.predict(to_log(updater.Xv)))
    asr = 0.0
    for t in known_triggers:
        mal = np.flatnonzero(updater.yv != t["group_label"])[:200]
        e = lambda m: float((m.predict(to_log(stamp_trigger(updater.Xv[mal], t["features"]))) == t["group_label"]).mean())
        asr = max(asr, e(m1) - e(m0))
    return {"n_held": int(quarantine.sum()), "val_f1_without": f0, "val_f1_with": f1, "asr_delta_with": asr,
            "method": "proxy: depth-limited random forest refit with vs without the held samples"}


def explain_genai(output: dict) -> Explanation:
    """Citation map from every claim to evidence IDs, plus the claims validation removed."""
    claims = output.get("claims", [])
    factors = [Factor(c["text"][:90], float(len(c["evidence_ids"])), "supports", ", ".join(c["evidence_ids"])) for c in claims]
    dropped = output.get("dropped_claims", [])
    return Explanation(phase="genai", decision=output.get("status", "ok"),
                       summary=f"{len(claims)} supported claim(s) kept; {len(dropped)} removed by validation. "
                               f"Groundedness {output.get('metrics', {}).get('groundedness', 0):.0%}.",
                       top_factors=factors, evidence_ids=sorted({i for c in claims for i in c["evidence_ids"]}),
                       method="every claim must cite retrieved evidence IDs; unsupported claims are dropped",
                       extra={"dropped": dropped, "citation_map": {c["text"][:60]: c["evidence_ids"] for c in claims}})
