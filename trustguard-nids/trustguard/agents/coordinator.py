"""Agent coordinator: the meta-cognitive control layer.

Eight named roles exchange typed messages; every message carries an ``explanation`` (the shared
XAI schema).  The coordinator wraps :class:`TrustGuardNIDS` (``process_batch`` is unchanged) and
adds the GenAI roles *around* the deterministic core: the LLM explains, summarises and suggests, and
the deterministic checks (Judge, TI validator, trust scoring, validation gate) remain authoritative.
The system therefore monitors and governs its own learning.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from ..config import BENIGN, CLASSES
from ..genai.recommend import build_state, recommend
from ..genai.summarise import batch_record, summarise
from ..intel.vocab import INDICATOR_KEYS
from ..xai.attribution import FeatureAttributor
from ..xai.phases import counterfactual_gate, explain_gate, explain_genai, explain_judge, explain_ti, explain_trust, why_held
from ..xai.schema import Explanation, Factor
from .orchestrator import TrustGuardNIDS

ROLES = ["Detector", "Drift–Poison Judge", "Threat-Intel Validator", "Trust Auditor", "Safe Updater",
         "Explainer", "Summariser", "Recommender"]


@dataclass
class AgentMessage:
    seq: int
    round: int
    sender: str
    receiver: str
    kind: str
    content: dict
    explanation: dict | None = None
    t: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


def _plain(o):
    """numpy -> JSON-safe python."""
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


class Coordinator:
    def __init__(self, nids: TrustGuardNIDS, *, client_factory=None, counterfactual: bool = True, explain_sample: int = 60) -> None:
        self.nids = nids
        self.client_factory = client_factory or self._default_client
        self.counterfactual = counterfactual
        self.explain_sample = explain_sample
        self.trace: list[AgentMessage] = []
        self._seq = 0

    @staticmethod
    def _default_client():
        from ..llm import get_client
        return get_client()

    # ------------------------------------------------------------------
    def _send(self, rnd: int, sender: str, receiver: str, kind: str, content: dict, expl: Explanation | None) -> AgentMessage:
        self._seq += 1
        m = AgentMessage(self._seq, rnd, sender, receiver, kind, _plain(content), _plain(expl.to_dict()) if expl else None)
        self.trace.append(m)
        self.trace = self.trace[-600:]
        self.nids.log(sender, f"→ {receiver}: {kind}", expl.summary if expl else "", "info")
        return m

    # ------------------------------------------------------------------
    def process_batch(self, Xb: np.ndarray, yb: np.ndarray, truth_poison: np.ndarray | None = None) -> dict:
        nids = self.nids
        info = nids.process_batch(Xb, yb, truth_poison)
        rnd, lb = info["round"], nids.last_batch
        msgs: list[AgentMessage] = []
        client = self.client_factory()

        # 1 Detector -> Judge : how the current model sees the batch + global feature importance
        det = nids.detector
        att = FeatureAttributor(det, nids.updater.Xbuf, nids.updater.ybuf)
        pred = det.predict(Xb)
        sample = Xb[: self.explain_sample]
        imp = att.global_importance(sample)
        fam_counts = Counter(CLASSES[p] for p in pred if p != BENIGN)
        e = Explanation("detector", "scored", f"The model sees {np.mean(pred != BENIGN):.0%} of this batch as attacks; "
                        f"it relied most on: {', '.join(r['label'].lower() for r in imp[:3])}.",
                        [Factor(r["label"], r["importance"], "supports") for r in imp[:5]], method=f"global {att.method} importance")
        msgs.append(self._send(rnd, "Detector", "Drift–Poison Judge", "batch_scored",
                               {"attack_share": float(np.mean(pred != BENIGN)), "families": dict(fam_counts)}, e))

        # 2 Judge -> TI Validator : verdict, signal contributions, per-sample 'why held'
        ej = explain_judge(info["judge"])
        rep = lb["report"]
        held_idx = list(np.flatnonzero(lb["quarantine"])[:3])
        ej.extra["held_examples"] = [why_held(rep.components, rep.suspicion, int(i), lb["reasons"][int(i)]).to_dict() for i in held_idx]
        msgs.append(self._send(rnd, "Drift–Poison Judge", "Threat-Intel Validator", "verdict",
                               {"verdict": info["verdict"], "shift": info["shift_strength"], "poison": info["poison_score"],
                                "n_suspicious": int(lb["quarantine"].sum())}, ej))

        # 3 TI Validator -> Safe Updater : label checks (+ LLM second opinion if enabled)
        probe = int(np.flatnonzero(lb["ti_verdict"] == 2)[0]) if (lb["ti_verdict"] == 2).any() else 0
        et = explain_ti(nids.ti.describe_sample(Xb[probe], int(yb[probe])), nids.retriever.kb.entries)
        content = {**info["ti"], "rescued": info["n_rescued"]}
        if lb["ti"] and "llm" in lb["ti"]:
            o = lb["ti"]["llm"]
            content["llm_second_opinion"] = {k: o[k] for k in ("mode", "model", "agreement", "disagreements", "calls")}
        msgs.append(self._send(rnd, "Threat-Intel Validator", "Trust Auditor", "label_checks", content, et))

        # 4 Trust Auditor -> Safe Updater : knowledge-base integrity
        flagged = sorted((r for r in nids.retriever.reports.values() if not r.eligible), key=lambda r: r.trust)
        etr = explain_trust(flagged[0].to_dict()) if flagged else Explanation("trust", "clean", "Every knowledge-base entry passed trust checks.")
        msgs.append(self._send(rnd, "Trust Auditor", "Safe Updater", "kb_integrity",
                               {**nids.retriever.integrity_summary(), "flagged_ids": [r.id for r in flagged[:10]]}, etr))

        # 5 Safe Updater -> Explainer : gate decision with counterfactual
        cf = counterfactual_gate(nids.updater, Xb, yb, lb["quarantine"], nids.judge.known_triggers) if self.counterfactual else None
        eg = explain_gate(info["update"], info["n_quarantined"], info["n"], nids.updater.cfg, cf)
        msgs.append(self._send(rnd, "Safe Updater", "Explainer", "update_decision",
                               {"status": info["update"]["status"], "model_version": info["model_version"]}, eg))

        # 6 Explainer -> Summariser : one grounded, cited alert explanation
        fam = fam_counts.most_common(1)[0][0] if fam_counts else None
        alert = None
        if fam:
            i = int(np.flatnonzero(pred == CLASSES.index(fam))[0])
            dets = nids.detection.detect(det, Xb[i:i + 1])
            alert = nids.detection.alert({**dets[0], "index": i})
            ex = alert["explanation"]
            llm = ex.get("llm", {})
            eg2 = explain_genai({"claims": [{"text": s["text"], "evidence_ids": s["evidence"]} for s in ex["sentences"] if s["kind"] == "claim" and s["evidence"]],
                                 "dropped_claims": llm.get("dropped_claims", []), "status": llm.get("status", "template"),
                                 "metrics": llm.get("metrics", {"groundedness": 1.0})})
            msgs.append(self._send(rnd, "Explainer", "Summariser", "alert_explained",
                                   {"family": fam, "backend": ex["backend"], "text": ex["text"], "llm_status": llm.get("status", "template")}, eg2))

        # 7 Summariser -> Recommender : plain-language report from the structured record only
        record = batch_record(info, nids.audit)
        summ = summarise(record, client)
        es = Explanation("genai", summ["source"], f"Summary source: {summ['source']}; fact-check score {summ['factuality']:.0%}.",
                         [Factor(f"{f['field']} = {f['value']}", 1.0, "supports", "checked against the batch record") for f in summ.get("key_facts", [])],
                         method="every number and key fact is checked against the structured batch record", extra={"problems": summ["problems"]})
        msgs.append(self._send(rnd, "Summariser", "Recommender", "summary", {k: summ[k] for k in ("summary", "review_items", "source", "factuality")}, es))

        # 8 Recommender -> analyst : prioritised actions chosen from the fixed catalogue
        U = nids.updater
        state = build_state(record, [v["id"] for v in U.version_list()], [r.id for r in flagged[:10]],
                            sum(1 for q in U.quarantine if q["status"] == "held"))
        recs = recommend(state, client)
        er = Explanation("genai", recs["source"], "Suggested actions (never executed automatically).",
                         [Factor(a["action"], 1.0 / a["priority"], "supports", a["justification"]) for a in recs["actions"]],
                         method="LLM picks from a fixed catalogue; code validates against live state")
        msgs.append(self._send(rnd, "Recommender", "Analyst", "recommendations", {"actions": recs["actions"], "source": recs["source"]}, er))

        return {**info, "agent_messages": [m.to_dict() for m in msgs], "summary": summ, "recommendations": recs,
                "alert_example": alert, "state": state}
