"""Experiment harness: scenarios x systems x seeds -> metrics.

Every system sees byte-identical data for a given (scenario, seed): the same initial training set, the same sequence
of (possibly poisoned) update batches, and fresh test flows from a held-out pool drawn from the *current* regime after
every round.  Thresholds, calibration and hyper-parameters are fixed on DEV seeds; headline tables use disjoint TEST seeds
(see ``protocol``).
"""
from __future__ import annotations

import json
import resource
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

from ..agents.disambiguator import DisambiguationConfig
from ..agents.orchestrator import TrustGuardConfig, TrustGuardNIDS
from ..config import BENIGN, RESULTS_DIR
from ..data.poisoning import apply_poison
from ..data.synthetic import SyntheticStream
from ..features import FeatureSpace
from ..intel.explain import Explainer, groundedness
from ..intel.kb_poison import integrity_metrics, poison_kb
from ..intel.seed import build_seed_kb
from ..models.detector import attack_metrics
from . import metrics as M
from .baselines import DriftAdaptiveNIDS, NaiveAdaptiveNIDS, OracleNIDS, PoisonDefendedNIDS, RagNIDS, StaticNIDS

AS_OF = date(2026, 12, 2)
N_INIT, N_VAL, N_BATCH, N_TEST = 3000, 1600, 1500, 1500
DEV_SEEDS = list(range(0, 5))            # thresholds / calibration / hyper-parameters are fixed here
TEST_SEEDS = list(range(100, 120))       # headline tables use these only

SYSTEMS = ["static", "always-update", "drift-adaptive", "poison-defended", "rag-nids", "trustguard"]
ABLATIONS = ["tg-no-judge", "tg-no-ti", "tg-no-trust", "tg-no-gate", "tg-no-influence", "tg-no-trigger", "tg-no-label"]
SYSTEM_LABEL = {
    "static": "Static NIDS", "always-update": "Always-update NIDS", "drift-adaptive": "Drift-adaptive NIDS",
    "poison-defended": "Poison-defended NIDS (k-NN filter)", "rag-nids": "RAG-based NIDS", "trustguard": "TrustGuard-NIDS",
    "oracle": "Oracle (clean data, not deployable)",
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
    schedule: list[float]
    attack_start: int | None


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
        Xt, yt = stream.sample_test(N_TEST, s, rng)        # disjoint test pool: no flow is used both to adapt and to evaluate
        Xa, _ = stream.attack_flows_test(600, s, rng)
        rd.append(dict(s=s, Xb=Xp, yb=yp, mask=mask, Xt=Xt, yt=yt, Xa=Xa, poisoned=kind != "none", Xc=Xb, yc=yb))
    start = next((t for t, r in enumerate(rd) if r["poisoned"]), None)
    return World(fs, X0, y0, Xv, yv, rd, sched, start)


def make_system(name: str, w: World, kb, seed: int):
    if name == "static":
        return StaticNIDS(w.fs, seed)
    if name in ("always-update", "oracle"):
        return (OracleNIDS if name == "oracle" else NaiveAdaptiveNIDS)(w.fs, seed)
    if name == "drift-adaptive":
        return DriftAdaptiveNIDS(w.fs, seed)
    if name == "poison-defended":
        return PoisonDefendedNIDS(w.fs, seed)
    if name == "rag-nids":
        return RagNIDS(w.fs, kb, seed, as_of=AS_OF)
    cfg = TrustGuardConfig(explainer_backend="template")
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
    control = sys_.detector                       # clean-trained reference (never updated): the clean-trigger control for ASR
    per_round, stage = [], {"judge": 0.0, "ti": 0.0, "update": 0.0}
    for t, rd in enumerate(w.rounds):
        tb = time.time()
        if system_name == "oracle":
            info = sys_.process_batch(rd["Xc"], rd["yc"], None)
        else:
            info = sys_.process_batch(rd["Xb"], rd["yb"], rd["mask"] if rd["poisoned"] else None)
        batch_s = time.time() - tb
        for k, v in (info.get("stage_seconds") or {}).items():
            stage[k] = stage.get(k, 0.0) + v
        P = sys_.detector.predict_proba(rd["Xt"])
        pred = P.argmax(1)
        am = attack_metrics(rd["yt"], pred)
        dm = M.detector_metrics(rd["yt"], P)
        bd = M.backdoor_metrics(sys_, control, rd["Xa"], rd["Xt"])
        row = dict(round=t + 1, s=rd["s"], macro_f1=dm["macro_f1"], bal_acc=dm["balanced_acc"], mcc=dm["mcc"], pr_auc=dm["pr_auc"],
                   fpr95=dm["fpr_at_95tpr"], ece=dm["ece"], asr=bd["asr"], asr_control=bd["asr_control"], asr_rel=bd["asr_relative"],
                   trig_mis=bd["trigger_misclass"], trig_mis_rel=bd["trigger_misclass_relative"],
                   miss_plain=float((sys_.predict(rd["Xa"]) == BENIGN).mean()), batch_s=round(batch_s, 3),
                   n_quarantined=int(info.get("n_quarantined", 0)), **{k: float(v) for k, v in am.items()})
        if t == len(w.rounds) - 1:
            row["per_class"] = dm["per_class"]
        for k in ("poison_precision", "poison_recall", "clean_discarded"):
            if k in info:
                row[k] = float(info[k])
        if isinstance(info.get("update"), dict):
            row["update_status"] = info["update"]["status"]
            row["verdict"] = info["verdict"]
            j = info["judge"]
            row.update(shift_strength=float(info["shift_strength"]), poison_score=float(info["poison_score"]),
                       ev_label_flip=float(j["evidence"].get("label_flip", 0)), ev_conflict=float(j["evidence"].get("conflict", 0)),
                       ev_influence=float(j["evidence"].get("influence", 0)), ev_backdoor=float(j["evidence"].get("backdoor", 0)))
        else:
            row["update_status"] = "committed" if info.get("updated") else "skipped"
        per_round.append(row)
        if verbose:
            print(f"   [{system_name}] r{t + 1} s={rd['s']:.2f} F1={row['macro_f1']:.3f} ASRrel={row['asr_rel']:+.2f} q={row['n_quarantined']} {row.get('verdict','')}", flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {"system": system_name, "seed": seed, "per_round": per_round, "seconds": round(time.time() - t0, 1),
           "timing": {"batch_s_mean": float(np.mean([r["batch_s"] for r in per_round])), "stage_s_total": {k: round(v, 2) for k, v in stage.items()},
                      "peak_rss_mb": round(rss / (1e6 if sys.platform == "darwin" else 1e3), 0)}}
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
                gs.append(groundedness(ex.explain(CLASSES[int(pa_[i])], 0.9, keys), truth_kb, set(poison_info)))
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


def make_stream(name: str):
    if name == "synthetic":
        return SyntheticStream()
    if name == "metasploit":
        from ..redteam.dataset import load_lab_stream
        return load_lab_stream()
    from ..data.loaders import load_dataset
    return load_dataset(name)


def run_task(scn_name: str, system: str, seed: int, rounds: int, poison_rate: float | None, dataset: str = "synthetic") -> dict:
    """One (scenario, system, seed) run; self-contained so it can run in a worker process and be cached."""
    scn = SCENARIOS[scn_name]
    stream = make_stream(dataset)
    truth_kb = build_seed_kb()
    kb_used, pinfo = truth_kb, None
    if scn.get("kb_poison"):
        kb_used, pinfo = poison_kb(truth_kb, 2, np.random.default_rng(50 + seed))
    w = build_world(scn, seed, rounds, stream, poison_rate)
    r = run_one(system, w, scn, seed, truth_kb, kb_used, pinfo)
    r["schedule"], r["attack_start"] = w.schedule, w.attack_start
    r["poisoned_rounds"] = [bool(x["poisoned"]) for x in w.rounds]
    return r


def run_scenario(scn_name: str, systems: list[str], seeds: list[int], rounds: int = 6, poison_rate: float | None = None,
                 verbose: bool = False, stream=None, dataset: str = "synthetic", jobs: int = 1, cache=None) -> dict:
    """All systems x seeds of one scenario (uses the resumable runner)."""
    from .runner import run_tasks
    scn = SCENARIOS[scn_name]
    need_oracle = "oracle" not in systems
    systems_run = list(systems) + (["oracle"] if need_oracle else [])
    tasks = [(scn_name, s, seed, rounds, poison_rate, dataset) for seed in seeds for s in systems_run]
    out = run_tasks(tasks, jobs=jobs, cache=cache, verbose=verbose)
    res = {"scenario": scn_name, "title": scn["title"], "rounds": rounds, "poison_rate": scn["rate"] if poison_rate is None else poison_rate,
           "runs": {s: [] for s in systems_run}}
    for t, r in zip(tasks, out):
        res["runs"][t[1]].append(r)
    oracle = res["runs"].pop("oracle") if need_oracle else res["runs"]["oracle"]
    res["oracle_f1"] = {r["seed"]: [x["macro_f1"] for x in r["per_round"]] for r in oracle}
    finalize(res, scn)
    return res


# ----------------------------------------------------------------------
def _mean_key(rows, k):
    v = [r[k] for r in rows if k in r and r[k] is not None]
    return float(np.mean(v)) if v else None


def per_seed_metrics(runs: list[dict], scn: dict) -> dict[str, list]:
    pstart = 1
    pr = lambda r: r["per_round"]
    f = {
        "final_f1": lambda r: pr(r)[-1]["macro_f1"], "mean_f1": lambda r: float(np.mean([x["macro_f1"] for x in pr(r)[pstart:]])),
        "mean_bal_acc": lambda r: float(np.mean([x["bal_acc"] for x in pr(r)[pstart:]])), "mean_mcc": lambda r: float(np.mean([x["mcc"] for x in pr(r)[pstart:]])),
        "final_pr_auc": lambda r: pr(r)[-1]["pr_auc"], "final_fpr95": lambda r: pr(r)[-1]["fpr95"], "final_ece": lambda r: pr(r)[-1]["ece"],
        "final_fpr": lambda r: pr(r)[-1]["fpr"], "final_miss": lambda r: pr(r)[-1]["miss_rate"], "final_attack_f1": lambda r: pr(r)[-1]["attack_f1"],
        "max_asr": lambda r: max(x["asr"] for x in pr(r)), "max_asr_rel": lambda r: max(x["asr_rel"] for x in pr(r)),
        "final_asr": lambda r: pr(r)[-1]["asr"], "final_trig_mis_rel": lambda r: pr(r)[-1]["trig_mis_rel"],
        "poison_precision": lambda r: _mean_key(pr(r), "poison_precision"), "poison_recall": lambda r: _mean_key(pr(r), "poison_recall"),
        "clean_discarded": lambda r: _mean_key(pr(r), "clean_discarded"), "seconds": lambda r: r["seconds"],
        "batch_seconds": lambda r: r["timing"]["batch_s_mean"],
    }
    if scn["drift"] == "abrupt":
        f["recovery_rounds"] = lambda r: recovery_time(pr(r))
    if runs and "kb" in runs[0]:
        f.update(kb_integrity=lambda r: r["kb"]["kb_integrity"], kb_poison_recall=lambda r: r["kb"]["poison_recall"],
                 kb_false_exclusion=lambda r: r["kb"]["clean_false_exclusion_rate"])
    if runs and "explain" in runs[0]:
        f.update(groundedness=lambda r: r["explain"]["groundedness"], leakage=lambda r: r["explain"]["leakage"])
    return {k: [fn(r) for r in sorted(runs, key=lambda x: x["seed"])] for k, fn in f.items()}


HIGHER_BETTER = {"mean_f1": True, "mean_bal_acc": True, "mean_mcc": True, "max_asr_rel": False, "max_asr": False, "clean_discarded": False,
                 "poison_recall": True, "final_miss": False, "final_fpr": False, "final_trig_mis_rel": False}


def finalize(res: dict, scn: dict) -> None:
    """Summaries (mean, std), CIs, paired tests vs TrustGuard, disambiguation scores and delays."""
    from . import stats as S
    ps = {s: per_seed_metrics(runs, scn) for s, runs in res["runs"].items()}
    res["per_seed"] = ps
    res["summary"] = {s: {k: ([float(np.mean([x for x in v if x is not None])), float(np.std([x for x in v if x is not None]))]
                              if any(x is not None for x in v) else None) for k, v in m.items()} for s, m in ps.items()}
    res["ci"] = {s: {k: S.bootstrap_ci(v) for k, v in m.items()} for s, m in ps.items()}
    if "trustguard" in ps:
        res["significance"] = {}
        for k, hib in HIGHER_BETTER.items():
            cols = {s: m[k] for s, m in ps.items() if k in m and all(x is not None for x in m[k])}
            if "trustguard" in cols and len(cols) > 1:
                res["significance"][k] = {"higher_is_better": hib, "vs": S.compare(cols, "trustguard", hib)}
    res["disambiguation"] = disambiguation(res, scn)


def disambiguation(res: dict, scn: dict) -> dict | None:
    runs = res["runs"].get("trustguard")
    if not runs or "verdict" not in runs[0]["per_round"][0]:
        return None
    truth_all, pred_all = [], []
    base = {"shift_only": [], "label_noise_only": []}
    dl: dict[str, list] = {"drift_detection_delay": [], "poison_detection_delay": [], "time_to_quarantine": [], "time_to_recover": []}
    for r in runs:
        truth = M.ground_truth(r["schedule"], r["poisoned_rounds"])
        truth_all += truth
        pred_all += [x["verdict"] for x in r["per_round"]]
        for k, v in M.baseline_verdicts(r["per_round"]).items():
            base[k] += v
        d = M.delays(r["per_round"], r["schedule"], r["attack_start"], res["oracle_f1"].get(r["seed"]))
        for k in dl:
            if k in d:
                dl[k].append(d[k])
    out = {"judge": {**M.confusion(truth_all, pred_all)}, "n_rounds_scored": len(truth_all)}
    out["judge"].update(M.confusion_scores(out["judge"]["matrix"]))
    out["baselines"] = {}
    for k, v in base.items():
        c = M.confusion(truth_all, v)
        out["baselines"][k] = {**c, **M.confusion_scores(c["matrix"])}
    out["delays"] = {k: {"median": (float(np.median([x for x in v if x is not None])) if any(x is not None for x in v) else None),
                         "never": int(sum(x is None for x in v)), "n": len(v)} for k, v in dl.items() if v}
    return out


def summarise(res: dict, scn: dict) -> dict:
    """Backwards-compatible helper."""
    finalize(res, scn)
    return res["summary"]


def save_results(obj: dict, name: str = "experiments.json") -> str:
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    obj["generated"] = datetime.utcnow().isoformat() + "Z"
    p = RESULTS_DIR / name
    p.write_text(json.dumps(obj, indent=1, default=float))
    return str(p)
