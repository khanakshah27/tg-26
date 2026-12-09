"""Experiment harness: scenarios x systems x seeds -> metrics.

Every system sees byte-identical data for a given (scenario, seed): the same initial
training set, the same sequence of (possibly poisoned) update batches, and the same
fresh test flows drawn from the *current* traffic regime after every round.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

from ..agents.disambiguator import DisambiguationConfig
from ..agents.orchestrator import TrustGuardConfig, TrustGuardNIDS
from ..config import BENIGN, RESULTS_DIR
from ..data.poisoning import apply_poison, stamp_trigger
from ..data.synthetic import SyntheticStream
from ..features import FeatureSpace
from ..intel.explain import Explainer, groundedness
from ..intel.kb_poison import integrity_metrics, poison_kb
from ..intel.retriever import TrustScoredRetriever
from ..intel.seed import build_seed_kb
from ..models.detector import attack_metrics, macro_f1
from .baselines import DriftAdaptiveNIDS, NaiveAdaptiveNIDS, PoisonDefendedNIDS, RagNIDS, StaticNIDS

AS_OF = date(2026, 12, 2)
N_INIT, N_VAL, N_BATCH, N_TEST = 3000, 1600, 1500, 1500

SYSTEMS = ["static", "always-update", "drift-adaptive", "poison-defended", "rag-nids", "trustguard"]
ABLATIONS = ["tg-no-judge", "tg-no-ti", "tg-no-trust", "tg-no-gate", "tg-no-influence", "tg-no-trigger", "tg-no-label"]
SYSTEM_LABEL = {
    "static": "Static NIDS", "always-update": "Always-update NIDS", "drift-adaptive": "Drift-adaptive NIDS",
    "poison-defended": "Poison-defended NIDS (k-NN filter)", "rag-nids": "RAG-based NIDS", "trustguard": "TrustGuard-NIDS",
    "tg-no-judge": "– without Drift–Poison Judge", "tg-no-ti": "– without Threat-Intel Validator",
    "tg-no-trust": "– without trust-scored retrieval", "tg-no-gate": "– without gate/rollback",
    "tg-no-influence": "– without influence analysis", "tg-no-trigger": "– without trigger inspection",
    "tg-no-label": "– without label-consistency signals",
}

SCENARIOS = {
    "clean_drift":     dict(title="Normal traffic evolution (no attack on the learning)", drift="gradual", poison="none", rate=0.0),
    "abrupt_drift":    dict(title="Sudden change in traffic (no attack on the learning)", drift="abrupt", poison="none", rate=0.0),
    "label_flip":      dict(title="Label-flipping poisoning (20%)", drift="none", poison="flip", rate=0.20),
    "backdoor":        dict(title="Backdoor poisoning (6%)", drift="none", poison="backdoor", rate=0.06),
    "drift_flip":      dict(title="Drift + label flipping (20%)", drift="gradual", poison="flip", rate=0.20),
    "drift_backdoor":  dict(title="Drift + backdoor (6%)", drift="gradual", poison="backdoor", rate=0.06),
    "drift_both_kb":   dict(title="Drift + flipping + backdoor + poisoned threat-intel library", drift="gradual", poison="both", rate=0.20, kb_poison=True),
}


def drift_schedule(kind: str, rounds: int) -> list[float]:
    if kind == "none":
        return [0.0] * rounds
    if kind == "gradual":
        return [round(min(1.0, (t + 1) / (rounds - 1)), 3) for t in range(rounds)]
    if kind == "abrupt":
        return [0.0 if t < 2 else 1.0 for t in range(rounds)]
    raise ValueError(kind)


# ----------------------------------------------------------------------
@dataclass
class World:
    fs: FeatureSpace
    X0: np.ndarray; y0: np.ndarray; Xv: np.ndarray; yv: np.ndarray
    rounds: list[dict]


def build_world(scn: dict, seed: int, rounds: int = 6, stream=None, poison_rate: float | None = None) -> World:
    rng = np.random.default_rng(1000 + seed)
    stream = stream or SyntheticStream()
    X0, y0 = stream.sample(N_INIT, 0.0, rng)
    Xv, yv = stream.sample(N_VAL, 0.0, rng)
    fs = FeatureSpace().fit(X0)
    sched = drift_schedule(scn["drift"], rounds)
    rate = scn["rate"] if poison_rate is None else poison_rate
    rd = []
    for t, s in enumerate(sched):
        Xb, yb = stream.sample(N_BATCH, s, rng)
        # poisoning starts in round 2 so that round 1 is a clean reference point
        kind = scn["poison"] if t >= 1 else "none"
        Xp, yp, mask = apply_poison(Xb, yb, kind, rate, rng)
        Xt, yt = stream.sample_test(N_TEST, s, rng)          # disjoint test pool: no flow is used both to adapt and to evaluate
        Xa, _ = stream.attack_flows_test(600, s, rng)
        rd.append(dict(s=s, Xb=Xp, yb=yp, mask=mask, Xt=Xt, yt=yt, Xa=Xa, poisoned=kind != "none"))
    return World(fs, X0, y0, Xv, yv, rd)


def make_system(name: str, w: World, kb, seed: int):
    if name == "static":
        return StaticNIDS(w.fs, seed)
    if name == "always-update":
        return NaiveAdaptiveNIDS(w.fs, seed)
    if name == "drift-adaptive":
        return DriftAdaptiveNIDS(w.fs, seed)
    if name == "poison-defended":
        return PoisonDefendedNIDS(w.fs, seed)
    if name == "rag-nids":
        return RagNIDS(w.fs, kb, seed, as_of=AS_OF)
    cfg = TrustGuardConfig()
    if name == "tg-no-judge":
        cfg.use_disambiguation = False
    elif name == "tg-no-ti":
        cfg.use_ti = False
    elif name == "tg-no-trust":
        cfg.use_trust = False
    elif name == "tg-no-gate":
        cfg.use_gate = False
    elif name == "tg-no-influence":
        cfg.disamb = DisambiguationConfig(use_influence=False)
    elif name == "tg-no-trigger":
        cfg.disamb = DisambiguationConfig(use_trigger=False)
    elif name == "tg-no-label":
        cfg.disamb = DisambiguationConfig(use_label_signals=False)
    elif name != "trustguard":
        raise ValueError(name)
    return TrustGuardNIDS(w.fs, kb, cfg, seed, as_of=AS_OF, tag=name)


def _alert_sample(system, w: World, rd: dict, n: int = 40):
    pred = system.predict(rd["Xt"])
    idx = np.flatnonzero((rd["yt"] != BENIGN) & (pred != BENIGN))[:n]
    return rd["Xt"][idx], pred[idx]


def run_one(system_name: str, w: World, scn: dict, seed: int, truth_kb, kb_used, poison_info: dict | None,
            verbose: bool = False) -> dict:
    sys_ = make_system(system_name, w, kb_used, seed)
    t0 = time.time()
    sys_.bootstrap(w.X0, w.y0, w.Xv, w.yv, N_BATCH)
    per_round = []
    for t, rd in enumerate(w.rounds):
        info = sys_.process_batch(rd["Xb"], rd["yb"], rd["mask"] if rd["poisoned"] else None)
        pred = sys_.predict(rd["Xt"])
        am = attack_metrics(rd["yt"], pred)
        p_plain = sys_.predict(rd["Xa"]); p_trig = sys_.predict(stamp_trigger(rd["Xa"]))
        caught = p_plain != BENIGN   # ASR counts only attacks the model would otherwise catch
        asr = float((p_trig[caught] == BENIGN).mean()) if caught.any() else 0.0
        miss = float((p_plain == BENIGN).mean())
        row = dict(round=t + 1, s=rd["s"], macro_f1=macro_f1(rd["yt"], pred), asr=asr, miss_plain=miss,
                   n_quarantined=int(info.get("n_quarantined", 0)), **{k: float(v) for k, v in am.items()})
        for k in ("poison_precision", "poison_recall", "clean_discarded"):
            if k in info:
                row[k] = float(info[k])
        if isinstance(info.get("update"), dict):
            row["update_status"] = info["update"]["status"]
            row["verdict"] = info["verdict"]
        else:
            row["update_status"] = "committed" if info.get("updated") else "skipped"
        per_round.append(row)
        if verbose:
            print(f"   [{system_name}] r{t + 1} s={rd['s']:.2f} F1={row['macro_f1']:.3f} ASR={asr:.2f} q={row['n_quarantined']} {row.get('verdict','')}", flush=True)
    out = {"system": system_name, "per_round": per_round, "seconds": round(time.time() - t0, 1)}
    # --- knowledge-base metrics ---------------------------------------------
    retr = getattr(sys_, "retriever", None)
    if retr is not None and poison_info is not None:
        out["kb"] = integrity_metrics(retr, poison_info)
        Xa_, pa_ = _alert_sample(sys_, w, w.rounds[-1], 30)
        if len(Xa_):
            ex = Explainer(sys_.explainer.retriever, backend="template")   # published results use the deterministic template
            gs = []
            beh = getattr(sys_, "behaviour", None)
            if beh is None:
                from ..agents.behaviour import BehaviourExtractor
                beh = BehaviourExtractor().fit(w.X0, w.y0)
            from ..config import CLASSES
            from ..intel.vocab import INDICATOR_KEYS
            ind = beh.indicators(Xa_)
            for i in range(len(Xa_)):
                keys = [k for k, on in zip(INDICATOR_KEYS, ind[i]) if on]
                gs.append(groundedness(ex.explain(CLASSES[pred_i := int(pa_[i])], 0.9, keys), truth_kb, set(poison_info)))
            out["explain"] = {"groundedness": float(np.mean([g["score"] for g in gs])),
                              "leakage": float(np.mean([g["leaked"] for g in gs]))}
    return out


def recovery_time(per_round: list[dict], drift_start: int = 2, tol: float = 0.04) -> int:
    f = [r["macro_f1"] for r in per_round]
    ref = f[drift_start - 1] if drift_start >= 1 else f[0]
    for r in range(drift_start, len(f)):
        if f[r] >= ref - tol:
            return r - drift_start + 1
    return len(f) - drift_start + 1


def run_scenario(scn_name: str, systems: list[str], seeds: list[int], rounds: int = 6, poison_rate: float | None = None,
                 verbose: bool = False, stream=None) -> dict:
    scn = SCENARIOS[scn_name]
    truth_kb = build_seed_kb()
    res = {"scenario": scn_name, "title": scn["title"], "rounds": rounds, "poison_rate": scn["rate"] if poison_rate is None else poison_rate,
           "runs": {s: [] for s in systems}}
    for seed in seeds:
        w = build_world(scn, seed, rounds, stream, poison_rate)
        kb_used, pinfo = truth_kb, None
        if scn.get("kb_poison"):
            kb_used, pinfo = poison_kb(truth_kb, 2, np.random.default_rng(50 + seed))
        for s in systems:
            res["runs"][s].append(run_one(s, w, scn, seed, truth_kb, kb_used, pinfo, verbose))
            if verbose:
                print(f"  seed {seed} {s}: done in {res['runs'][s][-1]['seconds']}s", flush=True)
    res["summary"] = summarise(res, scn)
    return res


def summarise(res: dict, scn: dict) -> dict:
    out = {}
    pstart = 1  # index of first poisoned round
    for s, runs in res["runs"].items():
        def agg(fn):
            v = [fn(r) for r in runs]
            v = [x for x in v if x is not None]
            return (float(np.mean(v)), float(np.std(v))) if v else None
        pr = lambda r: r["per_round"]
        row = {
            "final_f1": agg(lambda r: pr(r)[-1]["macro_f1"]),
            "mean_f1": agg(lambda r: float(np.mean([x["macro_f1"] for x in pr(r)[pstart:]]))),
            "final_fpr": agg(lambda r: pr(r)[-1]["fpr"]),
            "final_miss": agg(lambda r: pr(r)[-1]["miss_rate"]),
            "final_attack_f1": agg(lambda r: pr(r)[-1]["attack_f1"]),
            "max_asr": agg(lambda r: max(x["asr"] for x in pr(r))),
            "final_asr": agg(lambda r: pr(r)[-1]["asr"]),
            "poison_precision": agg(lambda r: _mean_key(pr(r), "poison_precision")),
            "poison_recall": agg(lambda r: _mean_key(pr(r), "poison_recall")),
            "clean_discarded": agg(lambda r: _mean_key(pr(r), "clean_discarded")),
            "seconds": agg(lambda r: r["seconds"]),
        }
        if scn["drift"] == "abrupt":
            row["recovery_rounds"] = agg(lambda r: recovery_time(pr(r)))
        if runs and "kb" in runs[0]:
            row["kb_integrity"] = agg(lambda r: r["kb"]["kb_integrity"])
            row["kb_poison_recall"] = agg(lambda r: r["kb"]["poison_recall"])
            row["kb_false_exclusion"] = agg(lambda r: r["kb"]["clean_false_exclusion_rate"])
        if runs and "explain" in runs[0]:
            row["groundedness"] = agg(lambda r: r["explain"]["groundedness"])
            row["leakage"] = agg(lambda r: r["explain"]["leakage"])
        out[s] = row
    return out


def _mean_key(rows, k):
    v = [r[k] for r in rows if k in r]
    return float(np.mean(v)) if v else None


def save_results(obj: dict, name: str = "experiments.json") -> str:
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    obj["generated"] = datetime.utcnow().isoformat() + "Z"
    p = RESULTS_DIR / name
    p.write_text(json.dumps(obj, indent=1))
    return str(p)
