"""Interactive 'lab' state behind the web UI.

Holds one *protected* system (TrustGuard-NIDS) and one *unprotected* adaptive NIDS that
start from the same trusted data, and feeds both the same sequence of traffic batches.
"""
from __future__ import annotations

import os
import threading
import time
from datetime import date

import numpy as np

from ..agents.adaptation import AdaptationConfig
from ..agents.coordinator import Coordinator
from ..agents.orchestrator import TrustGuardConfig, TrustGuardNIDS
from ..config import BENIGN, CLASSES, CLASS_PLAIN, FEATURES
from ..data.poisoning import apply_poison, stamp_trigger
from ..data.synthetic import SyntheticStream
from ..evaluation.baselines import NaiveAdaptiveNIDS
from ..features import FeatureSpace
from ..intel.kb_poison import POISON_KINDS, integrity_metrics, poison_kb
from ..intel.retriever import TrustScoredRetriever
from ..intel.seed import build_seed_kb, load_feeds
from ..models.detector import attack_metrics, macro_f1
from ..xai.attribution import FeatureAttributor
from ..xai.counterfactual import CounterfactualSearch
from ..xai.phases import explain_trust, explain_ti

AS_OF = date(2026, 12, 2)
BATCH = 1200


class Lab:
    def __init__(self, seed: int = 7, stream=None) -> None:
        self.lock = threading.RLock()
        if stream is None and os.environ.get("TRUSTGUARD_DATASET") == "metasploit":
            from ..redteam.dataset import load_lab_stream
            stream = load_lab_stream()
        elif stream is None and os.environ.get("TRUSTGUARD_DATASET"):
            from ..data.loaders import load_dataset
            stream = load_dataset(os.environ["TRUSTGUARD_DATASET"])
        self.stream = stream or SyntheticStream()
        self.ready = False
        self.error: str | None = None
        self.progress = "starting"
        self.seed = seed
        self.truth_kb = build_seed_kb()
        load_feeds(self.truth_kb)   # optional real feeds from scripts/fetch_threat_feeds.py

    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> None:
        with self.lock:
            self.ready = False; self.error = None
            self.progress = "training the first model"
            try:
                self.seed = self.seed if seed is None else seed
                rng = np.random.default_rng(self.seed)
                self.rng = rng
                X0, y0 = self.stream.sample(3000, 0.0, rng)
                Xv, yv = self.stream.sample(1600, 0.0, rng)
                self.fs = FeatureSpace().fit(X0)
                self.kb = self.truth_kb.copy()
                self.poison_info: dict[str, str] = {}
                self.pg = TrustGuardNIDS(self.fs, self.kb, TrustGuardConfig(adapt=AdaptationConfig(persist=True)),
                                         self.seed, as_of=AS_OF, tag="lab")
                self.progress = "calibrating the Drift–Poison Judge"
                self.pg.bootstrap(X0, y0, Xv, yv, BATCH)
                self.co = Coordinator(self.pg)
                self.last_assistant: dict | None = None
                self.un = NaiveAdaptiveNIDS(self.fs, self.seed)
                self.un.bootstrap(X0, y0, Xv, yv, BATCH)
                self.round = 0
                self.history: list[dict] = []
                self.regime = 0.0
                self.last_sample: dict | None = None
                self._record(0, 0.0, "none", 0.0, None, None)
                self.ready = True
                self.progress = "ready"
            except Exception as e:  # pragma: no cover
                self.error = f"{type(e).__name__}: {e}"
                self.progress = "error"
                raise

    def start_async(self) -> None:
        threading.Thread(target=self._safe_reset, daemon=True).start()

    def _safe_reset(self) -> None:
        try:
            self.reset()
        except Exception:
            pass

    # ------------------------------------------------------------------
    def _eval(self, system, s: float) -> dict:
        rng = np.random.default_rng(10_000 + self.round * 7 + int(s * 100))
        Xt, yt = self.stream.sample_test(1200, s, rng)
        Xa, _ = self.stream.attack_flows_test(500, s, rng)
        pred = system.predict(Xt)
        am = attack_metrics(yt, pred)
        p_plain = system.predict(Xa); p_trig = system.predict(stamp_trigger(Xa))
        caught = p_plain != BENIGN
        asr = float((p_trig[caught] == BENIGN).mean()) if caught.any() else 0.0
        return {"f1": float(macro_f1(yt, pred)), "fpr": float(am["fpr"]), "miss": float(am["miss_rate"]), "asr": asr,
                "attack_f1": float(am["attack_f1"])}

    def _record(self, rnd, s, kind, rate, prot_info, batch_info) -> dict:
        entry = {"round": rnd, "drift": s, "poison": kind, "rate": rate,
                 "protected": self._eval(self.pg, s), "unprotected": self._eval(self.un, s)}
        if prot_info:
            entry["verdict"] = prot_info["verdict"]; entry["update"] = prot_info["update"]["status"]
        self.history.append(entry)
        return entry

    # ------------------------------------------------------------------
    def step(self, drift: float, poison: str, rate: float) -> dict:
        with self.lock:
            if not self.ready:
                raise RuntimeError("lab not ready")
            self.round += 1
            drift = float(np.clip(drift, 0, 1)); rate = float(np.clip(rate, 0, 0.5))
            rng = np.random.default_rng(self.seed * 1000 + self.round)
            Xb, yb = self.stream.sample(BATCH, drift, rng)
            Xp, yp, mask = apply_poison(Xb, yb, poison, rate, rng)
            return self._run(Xp, yp, mask, drift, poison, rate)

    def feed_flows(self, X: np.ndarray, y: np.ndarray, poison: str = "none", rate: float = 0.0) -> dict:
        """Push externally supplied labelled flows (e.g. lab captures) through the pipeline."""
        with self.lock:
            if not self.ready:
                raise RuntimeError("lab not ready")
            self.round += 1
            rng = np.random.default_rng(self.seed * 1000 + self.round)
            Xp, yp, mask = apply_poison(X, y, poison, float(np.clip(rate, 0, 0.5)), rng)
            return self._run(Xp, yp, mask, 0.0, poison, float(rate))

    def _run(self, Xp, yp, mask, drift, poison, rate) -> dict:
        self.regime = drift
        t0 = time.time()
        info = self.co.process_batch(Xp, yp, mask)
        self.un.process_batch(Xp, yp, mask)
        entry = self._record(self.round, drift, poison, rate, info, None)
        n_poison = int(mask.sum())
        caught = int((info["quarantine_mask"] & mask).sum())
        story = self._story(info, entry, drift, poison, rate, n_poison, caught, len(yp))
        judge = info["judge"]
        self.last_assistant = self._assistant_view(info)
        return {
            "round": self.round,
            "scenario": {"drift": drift, "poison": poison, "rate": rate},
            "batch": {"size": int(len(yp)), "poisoned": n_poison},
            "protected": {**entry["protected"], "model_version": info["model_version"], "verdict": info["verdict"],
                          "meaning": info["meaning"], "update": info["update"], "quarantined": info["n_quarantined"],
                          "accepted": info["n_accepted"], "rescued": info["n_rescued"], "ti": info["ti"],
                          "poison_caught": caught, "poison_missed": n_poison - caught,
                          "clean_discarded": int((info["quarantine_mask"] & ~mask).sum()), "notes": info["notes"],
                          "judge": judge, "seconds": round(time.time() - t0, 1)},
            "unprotected": entry["unprotected"],
            "story": story, "history": self.history, "assistant": self.last_assistant,
        }

    def _assistant_view(self, info: dict) -> dict:
        s = info["summary"]
        llm = {k: s.get(k) for k in ("model", "provider", "mock", "latency_s", "cost_usd")}
        return {"summary": {k: s.get(k) for k in ("summary", "review_items", "source", "factuality", "problems", "record")},
                "recommendations": info["recommendations"], "messages": info["agent_messages"], "state": info["state"], "llm": llm}

    def regenerate_assistant(self) -> dict:
        """Re-run only the summariser and recommender with the currently selected model (no new batch)."""
        with self.lock:
            if not self.last_assistant:
                raise KeyError("no batch yet")
            from ..genai.recommend import recommend
            from ..genai.summarise import summarise
            from ..llm import get_client
            c = get_client()
            rec, st = self.last_assistant["summary"]["record"], self.last_assistant["state"]
            s, r = summarise(rec, c), recommend(st, c)
            self.last_assistant = {**self.last_assistant, "recommendations": r,
                                   "summary": {k: s.get(k) for k in ("summary", "review_items", "source", "factuality", "problems", "record")},
                                   "llm": {k: s.get(k) for k in ("model", "provider", "mock", "latency_s", "cost_usd")}}
            return self.last_assistant

    def _story(self, info, entry, drift, poison, rate, n_poison, caught, n) -> list[str]:
        P, U = entry["protected"], entry["unprotected"]
        out = []
        if poison == "none" and drift > 0:
            out.append("The network's traffic changed naturally. Nobody tampered with the learning data.")
        elif poison != "none" and drift == 0:
            out.append(f"An attacker slipped {n_poison} fake or mislabeled examples into the {n} new training samples.")
        elif poison != "none":
            out.append(f"Traffic is changing AND an attacker hid {n_poison} fake examples inside the new data — the hardest case.")
        else:
            out.append("A quiet round: nothing special in the new data.")
        out.append(f"The Judge's verdict: {info['meaning']}")
        if n_poison:
            out.append(f"TrustGuard held back {info['n_quarantined']} suspicious samples and caught {caught} of the {n_poison} poisoned ones.")
        elif info["n_quarantined"]:
            out.append(f"It held back {info['n_quarantined']} borderline samples as a precaution ({info['n_rescued']} unusual-but-genuine flows were rescued by threat intelligence).")
        st = info["update"]["status"]
        out.append({"committed": "The model was updated with the trustworthy data and saved as a new version.",
                    "rejected": "The safe updater tested the new model, didn't like what it saw, and rolled the update back.",
                    "held": "Too much of the batch looked untrustworthy, so the whole batch was put on hold.",
                    "skipped": "Nothing safe enough to learn from, so the model was left unchanged."}.get(st, ""))
        if U["asr"] - P["asr"] > 0.25:
            out.append(f"Without TrustGuard, an attacker carrying the secret trigger could now sneak past {U['asr']:.0%} of the attacks that would normally be caught. With TrustGuard that stays at {P['asr']:.0%}.")
        out.append(f"Overall accuracy on fresh traffic: {P['f1']:.0%} with TrustGuard vs {U['f1']:.0%} without.")
        return [s for s in out if s]

    # ------------------------------------------------------------------
    def sample_traffic(self, n: int, attack_share: float, drift: float) -> dict:
        with self.lock:
            if not self.ready:
                raise RuntimeError("lab not ready")
            rng = np.random.default_rng(int(time.time() * 1000) % 2**31)
            share = float(np.clip(attack_share, 0, 1))
            mix = {c: (1 - share if c == "Benign" else share / (len(CLASSES) - 1)) for c in CLASSES}
            X, y = self.stream.sample(n, float(drift), rng, mix)
            dets = self.pg.detection.detect(self.pg.detector, X)
            self.last_sample = {"X": X, "y": y, "dets": dets}
            rows = []
            for d, t in zip(dets, y):
                rows.append({"index": d["index"], "family": d["family"], "is_attack": d["is_attack"],
                             "confidence": round(d["confidence"], 3), "truth": CLASSES[t], "correct": d["family"] == CLASSES[t],
                             "indicator_labels": d["indicator_labels"],
                             "summary": {"duration": float(X[d["index"], 0]), "fwd_pkts": float(X[d["index"], 1]),
                                         "bwd_pkts": float(X[d["index"], 2]), "bytes": float(X[d["index"], 3] + X[d["index"], 4]),
                                         "pkts_per_s": float(X[d["index"], 8])}})
            acc = float(np.mean([r["correct"] for r in rows]))
            return {"rows": rows, "accuracy": acc, "model_version": self.pg.updater.versions[self.pg.updater.current].id}

    def alert_detail(self, index: int) -> dict:
        with self.lock:
            if not self.last_sample:
                raise KeyError("no sample")
            d = self.last_sample["dets"][index]
            X = self.last_sample["X"][index]
            alert = self.pg.detection.alert(d)
            alert["validation"] = self.pg.ti.describe_sample(X, d["pred"])
            alert["truth"] = CLASSES[int(self.last_sample["y"][index])]
            alert["features_plain"] = [{"name": f, "value": float(v)} for f, v in zip(FEATURES, X)]
            U = self.pg.updater
            att = FeatureAttributor(self.pg.detector, U.Xbuf, U.ybuf)
            alert["xai"] = {"detector": att.explain(X).to_dict(),
                            "ti_validator": explain_ti(alert["validation"], self.kb.entries).to_dict()}
            if d["is_attack"]:        # smallest plausible change that would make the detector call this flow normal
                order = np.argsort(-np.abs(att.attribute(X[None, :], np.array([d["pred"]]), "occlusion")[0]))
                alert["xai"]["counterfactual"] = CounterfactualSearch(self.pg.detector, U.Xbuf, U.ybuf).explain(X, order).to_dict()
            return alert

    # ------------------------------------------------------------------
    def kb_view(self) -> dict:
        with self.lock:
            r = self.pg.retriever
            items = []
            for i, e in self.kb.entries.items():
                rep = r.reports[i]
                items.append({"id": i, "kind": e.kind, "title": e.title, "source": e.source, "stance": e.stance,
                              "families": e.families, "text": e.text, "trust": round(rep.trust, 3), "provenance": round(rep.provenance, 3),
                              "consistency": round(rep.consistency, 3), "temporal": round(rep.temporal, 3),
                              "integrity": round(rep.integrity, 3), "verified": rep.verified, "eligible": rep.eligible,
                              "reasons": rep.reasons, "poisoned": i in self.poison_info, "poison_kind": self.poison_info.get(i, "")})
            items.sort(key=lambda x: (x["eligible"], -x["trust"]))
            summ = r.integrity_summary()
            if self.poison_info:
                summ["integrity"] = integrity_metrics(r, self.poison_info)
            return {"items": items, "summary": summ, "poisoned": bool(self.poison_info)}

    def kb_poison(self, n_per_kind: int = 2, kinds: list[str] | None = None) -> dict:
        with self.lock:
            pk, info = poison_kb(self.truth_kb, n_per_kind, np.random.default_rng(int(time.time()) % 1000), kinds or POISON_KINDS)
            self.kb = pk; self.poison_info = info
            self.pg.set_knowledge_base(pk)
            return self.kb_view()

    def kb_reset(self) -> dict:
        with self.lock:
            self.kb = self.truth_kb.copy(); self.poison_info = {}
            self.pg.set_knowledge_base(self.kb)
            return self.kb_view()

    def kb_search(self, q: str, k: int = 5) -> dict:
        with self.lock:
            on = TrustScoredRetriever(self.kb, trust_on=True, as_of=AS_OF)
            off = TrustScoredRetriever(self.kb, trust_on=False, as_of=AS_OF)
            tag = lambda hs: [{**h.to_dict(), "poisoned": h.entry.id in self.poison_info} for h in hs]
            return {"trust_scored": tag(on.search(q, k=k)), "unfiltered": tag(off.search(q, k=k))}

    # ------------------------------------------------------------------
    def quarantine_list(self, limit: int = 40) -> dict:
        with self.lock:
            q = self.pg.updater.quarantine[-limit:][::-1]
            from ..config import FEATURES as F
            out = [{**{k: v for k, v in e.items() if k != "features"}, "given": CLASSES[e["given_label"]],
                    "ti_verdict": {0: "supported", 1: "inconclusive", 2: "contradicted"}.get(e["ti"], "n/a"),
                    "summary": {f: round(v, 3) for f, v in zip(F, e["features"]) if f in ("duration", "fwd_pkts", "bwd_pkts", "flow_pkts_s", "fwd_win", "fwd_pkt_len_mean")}}
                   for e in q]
            return {"items": out, "total": len(self.pg.updater.quarantine)}

    def quarantine_action(self, qid: str, action: str) -> dict:
        with self.lock:
            U = self.pg.updater
            for e in U.quarantine:
                if e["id"] == qid:
                    if action == "release":
                        U.Xbuf = np.vstack([U.Xbuf, np.array(e["features"])[None, :]]); U.ybuf = np.r_[U.ybuf, e["given_label"]]
                        e["status"] = "released"
                    else:
                        e["status"] = "discarded"
                    return {"ok": True, "status": e["status"]}
            return {"ok": False}

    def status(self) -> dict:
        base = {"ready": self.ready, "progress": self.progress, "error": self.error}
        if not self.ready:
            return base
        with self.lock:
            U = self.pg.updater
            return {**base, "round": self.round, "regime": self.regime, "model_version": U.versions[U.current].id,
                    "versions": len(U.versions), "kb": self.pg.retriever.integrity_summary(), "kb_poisoned": bool(self.poison_info),
                    "quarantined_total": len(U.quarantine), "history": self.history,
                    "classes": [{"name": c, "plain": CLASS_PLAIN[c]} for c in CLASSES]}
