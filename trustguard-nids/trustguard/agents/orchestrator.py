"""TrustGuard-NIDS orchestrator: wires the four agents together.

Pipeline per candidate training batch
-------------------------------------
1. Drift–Poison Judge      -> batch verdict + per-sample suspicion
2. Threat-Intel Validator  -> independent evidence check for each label
3. Decision fusion         -> accept / quarantine / rescue
4. Safe Updater (gate)     -> train candidate, test on trusted data, commit or roll back
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from ..config import BENIGN, CLASSES
from ..features import FeatureSpace
from ..intel.explain import Explainer
from ..intel.kb import KnowledgeBase
from ..intel.retriever import TrustScoredRetriever
from ..models.detector import Detector, attack_metrics, macro_f1
from .adaptation import AdaptationConfig, GatedAdaptationAgent
from .behaviour import BehaviourExtractor
from .detection import DetectionAgent
from .disambiguator import DisambiguationConfig, DisambiguationReport, DriftPoisonDisambiguationAgent, VERDICTS
from .ti_validator import CONTRADICTED, INCONCLUSIVE, SUPPORTED, ThreatIntelValidationAgent


@dataclass
class TrustGuardConfig:
    use_disambiguation: bool = True
    use_ti: bool = True
    use_trust: bool = True
    use_gate: bool = True
    tau_low: float = 0.25
    trust_threshold: float = 0.45       # entries below this trust score are never retrieved
    explainer_backend: str = "llm"      # "llm" (validated RAG, template fallback) | "template"
    llm_vote: str = "off"               # TI second opinion: "off" | "advisory" | "ensemble"
    disamb: DisambiguationConfig = field(default_factory=DisambiguationConfig)
    adapt: AdaptationConfig = field(default_factory=AdaptationConfig)


class TrustGuardNIDS:
    name = "TrustGuard-NIDS"

    def __init__(self, fs: FeatureSpace, kb: KnowledgeBase, cfg: TrustGuardConfig | None = None, seed: int = 0,
                 as_of: date | None = None, tag: str = "tg") -> None:
        self.cfg = cfg or TrustGuardConfig()
        self.fs = fs
        self.seed = seed
        self.as_of = as_of
        self.retriever = TrustScoredRetriever(kb, trust_on=self.cfg.use_trust, threshold=self.cfg.trust_threshold, as_of=as_of)
        self.behaviour = BehaviourExtractor()
        self.judge = DriftPoisonDisambiguationAgent(fs, self.cfg.disamb, seed)
        llm_client = None
        if self.cfg.llm_vote != "off":
            from ..llm import get_client
            llm_client = get_client()
        self.ti = ThreatIntelValidationAgent(self.retriever, self.behaviour, self.cfg.llm_vote, llm_client)
        self.explainer = Explainer(self.retriever, backend=self.cfg.explainer_backend)
        self.detection = DetectionAgent(self.behaviour, self.explainer)
        self.updater = GatedAdaptationAgent(self.cfg.adapt, seed, tag)
        self.audit: list[dict] = []
        self.history: list[dict] = []
        self.round = 0
        self.last_batch: dict = {}      # internals of the most recent batch (read by the coordinator / XAI)

    # -- convenience --------------------------------------------------
    @property
    def detector(self) -> Detector:
        return self.updater.detector

    def log(self, agent: str, event: str, detail: str = "", level: str = "info") -> None:
        self.audit.append({"t": time.time(), "round": self.round, "agent": agent, "event": event, "detail": detail, "level": level})

    # -- lifecycle ----------------------------------------------------
    def bootstrap(self, X0, y0, Xv, yv, batch_size: int = 1500) -> None:
        v = self.updater.bootstrap(X0, y0, Xv, yv)
        self.behaviour.fit(X0, y0)
        self.ti.set_retriever(self.retriever)
        if self.cfg.use_disambiguation:
            self.judge.calibrate(self.detector, self.updater.Xbuf, self.updater.ybuf, Xv, yv, batch_size)
        self.log("Safe Updater", "Model v1 trained", f"Validation macro-F1 {v.val_f1:.3f}")
        self.log("Drift–Poison Judge", "Calibrated", "Measured what 'normal variation' looks like on clean held-out data.")

    def set_knowledge_base(self, kb: KnowledgeBase) -> None:
        self.retriever = TrustScoredRetriever(kb, trust_on=self.cfg.use_trust, threshold=self.cfg.trust_threshold, as_of=self.as_of)
        self.ti.set_retriever(self.retriever)
        self.explainer.retriever = self.retriever

    # -- the main loop ------------------------------------------------
    def process_batch(self, Xb: np.ndarray, yb: np.ndarray, truth_poison: np.ndarray | None = None) -> dict:
        self.round += 1
        cfg = self.cfg; n = len(yb)
        t0 = time.time()
        U = self.updater
        det = self.detector

        t_stage = {}
        tt = time.time()
        # 1 -- Drift–Poison Judge
        if cfg.use_disambiguation:
            rep = self.judge.analyse(det, U.Xbuf, U.ybuf, Xb, yb, U.Xv, U.yv)
        else:
            rep = DisambiguationReport(suspicion=np.zeros(n), threshold=0.55, notes=["Judge disabled (ablation)."])
        self.log("Drift–Poison Judge", f"Verdict: {rep.verdict}", " ".join(rep.notes),
                 "warn" if "POISON" in rep.verdict or rep.verdict == "MIXED" else "info")

        t_stage["judge"] = time.time() - tt; tt = time.time()
        # 2 -- Threat-Intel Validator
        if cfg.use_ti:
            ti = self.ti.validate(Xb, yb)
            tv = ti["verdict"]
        else:
            tv = np.full(n, INCONCLUSIVE)
        s = rep.suspicion
        supported, contra = tv == SUPPORTED, tv == CONTRADICTED
        llm_agreement = None
        if cfg.use_ti and "llm" in ti:
            o = ti["llm"]
            llm_agreement = float(o["agreement"])
            self.log("Threat-Intel Validator", f"LLM second opinion ({o['mode']}, {o['model']})",
                     f"agreed on {o['agreement']:.0%} of samples; {o['disagreements']} disagreement(s) logged. "
                     + ("The deterministic verdict stays authoritative." if o["mode"] == "advisory" else "Disagreements were downgraded to inconclusive."),
                     "info")

        t_stage["ti"] = time.time() - tt
        # 3 -- decision fusion
        if cfg.use_disambiguation:
            quarantine = ((s >= rep.threshold) & ~supported) | (contra & (s >= cfg.tau_low)) if cfg.use_ti else (s >= rep.threshold)
            rescued = (s >= rep.threshold) & supported & ~(contra & (s >= cfg.tau_low))
            if rep.components:
                trig_hit = rep.components["trigger"] > 0.5
                quarantine = quarantine | trig_hit        # a trigger match can never be rescued
                rescued = rescued & ~trig_hit
        else:
            quarantine = contra if cfg.use_ti else np.zeros(n, dtype=bool)
            rescued = np.zeros(n, dtype=bool)
        accepted = ~quarantine
        reasons = []
        for i in range(n):
            if not quarantine[i]:
                reasons.append("")
            elif rep.components and rep.components["trigger"][i] > 0.5:
                reasons.append("Carries a hidden trigger pattern")
            elif contra[i]:
                reasons.append("Label contradicted by trusted threat intelligence" + (" and by the trusted model" if s[i] >= cfg.tau_low else ""))
            elif rep.components and rep.components["knn"][i] > 0.5:
                reasons.append("Label disagrees with nearly identical flows")
            else:
                reasons.append("Label conflicts with the trusted model and no independent evidence supports it")
        U.store_quarantine(Xb, yb, quarantine, s, tv, reasons)
        self.log("Threat-Intel Validator", "Checked labels against threat intelligence",
                 f"{int(supported.sum())} supported, {int(contra.sum())} contradicted, {int((tv == INCONCLUSIVE).sum())} inconclusive; rescued {int(rescued.sum())} unusual-but-genuine flows.")

        tt = time.time()
        # 4 -- Safe Updater
        held = cfg.use_gate and quarantine.mean() > U.cfg.hold_fraction
        if held:
            upd = {"status": "held", "reason": "more than 60% of the batch was untrustworthy — the whole batch is held for review",
                   "version": U.versions[U.current].id, "val_f1_before": U.versions[U.current].val_f1,
                   "val_f1_after": U.versions[U.current].val_f1, "n_accepted": 0, "asr_delta": 0.0}
            U.round += 1
        else:
            upd = U.attempt_update(Xb, yb, accepted, self.judge.known_triggers, gate=cfg.use_gate)
        t_stage["update"] = time.time() - tt
        lvl = "ok" if upd["status"] == "committed" else "warn"
        self.log("Safe Updater", f"Update {upd['status']}", upd["reason"], lvl)

        # bookkeeping & truth-based metrics (only when ground truth is supplied)
        out = {
            "round": self.round, "n": n, "verdict": rep.verdict, "meaning": VERDICTS[rep.verdict],
            "shift_strength": rep.shift_strength, "poison_score": rep.poison_score,
            "n_quarantined": int(quarantine.sum()), "n_accepted": int(accepted.sum()), "n_rescued": int(rescued.sum()),
            "ti": {"supported": int(supported.sum()), "contradicted": int(contra.sum()), "inconclusive": int((tv == INCONCLUSIVE).sum())},
            "update": upd, "notes": rep.notes, "judge": rep.summary(), "seconds": round(time.time() - t0, 2), "stage_seconds": {k: round(v, 3) for k, v in t_stage.items()},
            "quarantine_mask": quarantine, "model_version": U.versions[U.current].id,
            "llm_agreement": llm_agreement,
        }
        if truth_poison is not None:
            tp = int((quarantine & truth_poison).sum()); fp = int((quarantine & ~truth_poison).sum())
            fn = int((~quarantine & truth_poison).sum())
            out["poison_precision"] = tp / max(tp + fp, 1); out["poison_recall"] = tp / max(tp + fn, 1)
            out["clean_discarded"] = fp / max(int((~truth_poison).sum()), 1)
        self.last_batch = {"report": rep, "ti_verdict": tv, "ti": ti if cfg.use_ti else None, "quarantine": quarantine,
                           "reasons": reasons, "X": Xb, "y": yb, "rescued": rescued}
        self.history.append({k: v for k, v in out.items() if k != "quarantine_mask"})
        return out

    # -- inference -------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.detector.predict(X)

    def rollback(self, version_id: int) -> dict:
        r = self.updater.rollback(version_id)
        self.log("Safe Updater", f"Rolled back to v{version_id}", "Manual rollback requested.", "warn")
        return r
