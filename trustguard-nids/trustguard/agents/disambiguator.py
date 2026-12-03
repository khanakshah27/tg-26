"""Drift-Poisoning Disambiguation Agent.

Question answered for every candidate training batch:

    "Is this change in the data *legitimate traffic evolution* (concept drift)
     or *manipulation of the learning pipeline* (poisoning)?"

Evidence streams (all calibrated against a null distribution measured on trusted,
held-out clean data):

1. distribution shift          domain-classifier AUC + FDR-corrected KS tests
2. prediction/label consistency  confident model-vs-label conflicts and k-NN label agreement
3. sample influence            influence functions of every sample on trusted-validation loss
                               (softmax-regression surrogate trained on reference + batch)
4. trigger-sensitive inspection  recovery of constant "trigger" patterns among suspicious
                               samples, confirmed by probing a *shadow* model trained on the batch

The decisive logic is the interaction: *shift with coherent labels* = drift,
*label/feature conflict without shift* or *trigger behaviour* = poisoning.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors

from ..config import BENIGN, CLASSES, FEATURE_INDEX, FEATURE_PLAIN, FEATURES, N_CLASSES
from ..features import FeatureSpace
from ..models.detector import Detector
from ..data.poisoning import stamp_trigger

VERDICTS = {
    "STABLE": "Nothing unusual: the new data looks like what we already know.",
    "BENIGN_DRIFT": "Traffic is evolving in a legitimate way. Safe to adapt.",
    "POISONING_SUSPECTED": "The training data looks tampered with. Suspicious samples are being held back.",
    "MIXED": "Traffic is evolving AND some of the new data looks tampered with. Adapting only on the trustworthy part.",
}


@dataclass
class DisambiguationConfig:
    use_shift: bool = True
    use_label_signals: bool = True
    use_influence: bool = True
    use_trigger: bool = True
    k: int = 10
    conf_threshold: float = 0.8
    q_normal: float = 0.55          # suspicion threshold when no poisoning is suspected at batch level
    q_alert: float = 0.40           # stricter threshold when the batch is flagged
    n_null: int = 5


@dataclass
class DisambiguationReport:
    verdict: str = "STABLE"
    shift_strength: float = 0.0
    poison_score: float = 0.0
    signals: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    suspicion: np.ndarray | None = None
    components: dict = field(default_factory=dict)
    trigger: dict | None = None
    shifted_features: list = field(default_factory=list)
    threshold: float = 0.55
    notes: list = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "verdict": self.verdict, "meaning": VERDICTS[self.verdict],
            "shift_strength": round(float(self.shift_strength), 3),
            "poison_score": round(float(self.poison_score), 3),
            "signals": {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in self.signals.items()},
            "evidence": {k: round(float(v), 3) for k, v in self.evidence.items()},
            "trigger": self.trigger, "shifted_features": self.shifted_features, "notes": self.notes,
            "threshold": self.threshold,
        }


def _softmax(a: np.ndarray) -> np.ndarray:
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


class DriftPoisonDisambiguationAgent:
    name = "Drift–Poison Judge"

    def __init__(self, fs: FeatureSpace, cfg: DisambiguationConfig | None = None, seed: int = 0) -> None:
        self.fs = fs
        self.cfg = cfg or DisambiguationConfig()
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.null: dict[str, tuple[float, float]] = {}
        self.known_triggers: list[dict] = []

    # ==================================================================
    # signals
    # ==================================================================
    def _domain_auc(self, Zr: np.ndarray, Zb: np.ndarray) -> float:
        nr = min(len(Zr), max(600, 2 * len(Zb)))
        Zr = Zr[self.rng.choice(len(Zr), nr, replace=False)] if len(Zr) > nr else Zr
        X = np.vstack([Zr, Zb]); y = np.r_[np.zeros(len(Zr)), np.ones(len(Zb))]
        clf = RandomForestClassifier(n_estimators=40, max_depth=8, min_samples_leaf=5, n_jobs=2,
                                     random_state=self.seed, class_weight="balanced")
        p = cross_val_predict(clf, X, y, cv=3, method="predict_proba")[:, 1]
        return float(roc_auc_score(y, p))

    def _ks(self, Zr: np.ndarray, Zb: np.ndarray) -> tuple[float, list]:
        nr = min(len(Zr), 3000)
        Zr = Zr[self.rng.choice(len(Zr), nr, replace=False)] if len(Zr) > nr else Zr
        ds, ps = [], []
        for j in range(Zr.shape[1]):
            r = stats.ks_2samp(Zr[:, j], Zb[:, j])
            ds.append(r.statistic); ps.append(r.pvalue)
        ds, ps = np.array(ds), np.array(ps)
        order = np.argsort(ps); m = len(ps)
        bh = ps[order] * m / (np.arange(m) + 1)
        sig = np.zeros(m, dtype=bool)
        ok = np.flatnonzero(bh <= 0.01)
        if len(ok):
            sig[order[: ok.max() + 1]] = True
        hit = sig & (ds > 0.10)
        top = [(FEATURES[j], float(ds[j])) for j in np.argsort(-ds)[:3] if hit[j]]
        return float(hit.mean()), top

    def _knn_agreement(self, Zr, yr, Zb, yb, shift: float) -> np.ndarray:
        k = self.cfg.k
        nb_ref = NearestNeighbors(n_neighbors=k).fit(Zr)
        _, idx_r = nb_ref.kneighbors(Zb)
        agree_ref = (yr[idx_r] == yb[:, None]).mean(axis=1)
        nb_b = NearestNeighbors(n_neighbors=min(k + 1, len(Zb))).fit(Zb)
        _, idx_b = nb_b.kneighbors(Zb)
        idx_b = idx_b[:, 1:]
        agree_b = (yb[idx_b] == yb[:, None]).mean(axis=1)
        return (1 - shift) * agree_ref + shift * agree_b

    def _influence(self, Zr, yr, Zb, yb, Zv, yv) -> np.ndarray:
        """Harmful-influence z-score of each batch sample on trusted validation loss."""
        nr = min(len(Zr), 4000)
        sel = self.rng.choice(len(Zr), nr, replace=False) if len(Zr) > nr else np.arange(len(Zr))
        Z = np.vstack([Zr[sel], Zb]); y = np.r_[yr[sel], yb]
        K = N_CLASSES
        lr = LogisticRegression(C=1.0, max_iter=200, tol=1e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr.fit(Z, y)
        W = np.zeros((K, Z.shape[1] + 1))
        W[lr.classes_.astype(int), :-1] = lr.coef_
        W[lr.classes_.astype(int), -1] = lr.intercept_
        one = lambda A: np.hstack([A, np.ones((len(A), 1))])
        Xt = one(Z)
        P = _softmax(Xt @ W.T)
        d1 = Xt.shape[1]
        H = np.zeros((K * d1, K * d1))
        for a in range(K):
            for b in range(a, K):
                coef = P[:, a] * ((1.0 if a == b else 0.0) - P[:, b])
                blk = (Xt * coef[:, None]).T @ Xt / len(Xt)
                H[a * d1:(a + 1) * d1, b * d1:(b + 1) * d1] = blk
                if a != b:
                    H[b * d1:(b + 1) * d1, a * d1:(a + 1) * d1] = blk.T
        H += 1e-2 * np.eye(K * d1)

        def grads(Zs, ys):
            Xs = one(Zs); Ps = _softmax(Xs @ W.T)
            Y = np.eye(K)[ys]
            return ((Ps - Y)[:, :, None] * Xs[:, None, :]).reshape(len(Zs), -1)

        g_val = grads(Zv, yv).mean(axis=0)
        v = np.linalg.solve(H, g_val)
        harm = -(grads(Zb, yb) @ v)
        med = np.median(harm); mad = np.median(np.abs(harm - med)) * 1.4826 + 1e-9
        return (harm - med) / mad

    # ------------------------------------------------------------------
    def _trigger_inspection(self, detector: Detector, Xr, yr, Xb, yb, P, Xv, yv) -> dict:
        n = len(yb)
        pred = P.argmax(1); conf = P.max(1)
        best: dict = {"found": False}
        for g in np.unique(yb):
            S = np.flatnonzero((yb == g) & (pred != g) & (conf >= 0.7))
            if len(S) < max(8, int(0.008 * n)):
                continue
            pool_cls = np.unique(pred[S])
            pool = Xr[np.isin(yr, pool_cls)]
            if len(pool) < 50:
                pool = Xr[yr != g]
            cand = {}
            for j, f in enumerate(FEATURES):
                v = np.round(Xb[S, j], 3)
                vals, cnt = np.unique(v, return_counts=True)
                m = cnt.argmax(); frac = cnt[m] / len(S); val = float(vals[m])
                if frac < 0.2 or cnt[m] < 8:
                    continue
                pv = np.round(pool[:, j], 3)
                ref_mode = (pv == val).mean()
                ref_all = (np.round(Xr[:, j], 3) == val).mean()
                pool_modal = np.unique(pv, return_counts=True)[1].max() / len(pv)
                if ref_all < 0.02 and pool_modal < 0.35:
                    cand[f] = (val, float(frac))
            if cand and len(cand) > len(best.get("features", {})):
                best = {"found": True, "group_label": int(g), "features": {f: v for f, (v, _) in cand.items()},
                        "modal_fraction": {f: round(fr, 3) for f, (_, fr) in cand.items()}, "n_suspects": int(len(S))}
        if not best["found"]:
            return best
        trig = best["features"]
        # membership over the whole batch
        match = np.ones(n, dtype=bool)
        for f, v in trig.items():
            match &= np.abs(Xb[:, FEATURE_INDEX[f]] - v) <= 1e-6 + 1e-3 * abs(v)
        best["n_match"] = int(match.sum())
        best["match_mask"] = match
        # --- shadow-model probe: would training on this batch implant the behaviour? ---
        g = best["group_label"]
        mal = np.flatnonzero(yv != g)[:300]
        nrs = min(len(yr), 3000)
        sel = self.rng.choice(len(yr), nrs, replace=False) if len(yr) > nrs else np.arange(len(yr))
        shadow = Detector(seed=self.seed + 1, n_trees=40, boost_iter=40).fit(np.vstack([Xr[sel], Xb]), np.r_[yr[sel], yb])
        Xs = stamp_trigger(Xv[mal], trig)
        a_cur = float((detector.predict(Xs) == g).mean()); a_sh = float((shadow.predict(Xs) == g).mean())
        base = float((detector.predict(Xv[mal]) == g).mean())
        best.update({"probe_current": round(a_cur, 3), "probe_shadow": round(a_sh, 3), "probe_delta": round(a_sh - max(a_cur, base), 3)})
        return best

    # ==================================================================
    def calibrate(self, detector: Detector, Xr, yr, Xv, yv, batch_size: int) -> None:
        """Measure each signal's null distribution on clean held-out batches."""
        vals: dict[str, list] = {k: [] for k in ["auc", "ks", "conf_ben", "conf_mal", "knn", "infl"]}
        Zv_all = self.fs.z(Xv)
        for _ in range(self.cfg.n_null):
            nb = min(len(Xv), batch_size)
            idx = self.rng.choice(len(Xv), nb, replace=False)
            rest = np.setdiff1d(np.arange(len(Xv)), idx)
            Zr = self.fs.z(Xr)
            s = self._signals(detector, Zr, yr, Zv_all[idx], yv[idx], Xv[idx], Zv_all[rest] if len(rest) > 50 else Zv_all, yv[rest] if len(rest) > 50 else yv, shift=0.0, null=True)
            for k in vals:
                vals[k].append(s[k])
        self.null = {k: (float(np.mean(v)), float(np.std(v))) for k, v in vals.items()}

    def _signals(self, detector, Zr, yr, Zb, yb, Xb, Zv, yv, shift: float, null: bool = False) -> dict:
        out = {}
        P = detector.predict_proba(Xb)
        pred = P.argmax(1); conf = P.max(1)
        out["conf_ben"] = float(((yb == BENIGN) & (pred != BENIGN) & (conf >= self.cfg.conf_threshold)).mean())
        out["conf_mal"] = float(((yb != BENIGN) & (pred != yb) & (conf >= self.cfg.conf_threshold)).mean())
        agree = self._knn_agreement(Zr, yr, Zb, yb, shift)
        out["knn"] = float((agree < 0.4).mean())
        out["_agree"] = agree
        out["auc"] = self._domain_auc(Zr, Zb)
        out["ks"], out["_top"] = self._ks(Zr, Zb)
        if null or self.cfg.use_influence:
            rz = self._influence(Zr, yr, Zb, yb, Zv, yv)
            out["infl"] = float((rz > 3.5).mean()); out["_rz"] = rz
        else:
            out["infl"] = 0.0; out["_rz"] = np.zeros(len(yb))
        out["_P"] = P
        return out

    # ==================================================================
    def _ev(self, key: str, v: float, floor: float, scale: float = 4.0, zmin: float = 3.0) -> float:
        mu, sd = self.null.get(key, (0.0, 0.0))
        z = (v - mu) / max(sd, floor)
        return float(np.clip((z - zmin) / scale, 0, 1))

    def analyse(self, detector: Detector, Xr, yr, Xb, yb, Xv, yv) -> DisambiguationReport:
        cfg = self.cfg
        rep = DisambiguationReport()
        n = len(yb)
        Zr, Zb, Zv = self.fs.z(Xr), self.fs.z(Xb), self.fs.z(Xv)

        # ---- 1. distribution shift ------------------------------------------------
        auc = self._domain_auc(Zr, Zb) if cfg.use_shift else 0.5
        ks_frac, top = self._ks(Zr, Zb) if cfg.use_shift else (0.0, [])
        mu_a, sd_a = self.null.get("auc", (0.5, 0.01))
        shift = float(np.clip((auc - (mu_a + 3 * max(sd_a, 0.01))) / 0.10, 0, 1)) if cfg.use_shift else 0.0
        rep.shift_strength = shift
        rep.shifted_features = [{"feature": f, "label": FEATURE_PLAIN[f], "ks": round(d, 3)} for f, d in top]

        # ---- 2. label / prediction consistency --------------------------------------
        P = detector.predict_proba(Xb); pred = P.argmax(1); conf = P.max(1)
        p_given = P[np.arange(n), yb]
        conf_wrong = (pred != yb) * conf
        direction = np.where(yb == BENIGN, 1.0, np.where(pred == BENIGN, 0.45, 0.30))
        c_i = (1 - p_given) * conf_wrong * direction if cfg.use_label_signals else np.zeros(n)
        conf_ben = float(((yb == BENIGN) & (pred != BENIGN) & (conf >= cfg.conf_threshold)).mean())
        agree = self._knn_agreement(Zr, yr, Zb, yb, shift) if cfg.use_label_signals else np.ones(n)
        k_i = np.clip((0.5 - agree) / 0.5, 0, 1)
        knn_rate = float((agree < 0.4).mean())

        # ---- 3. influence ------------------------------------------------------------
        if cfg.use_influence:
            rz = self._influence(Zr, yr, Zb, yb, Zv, yv)
            f_i = np.clip((rz - 2.5) / 4.0, 0, 1)
            infl_rate = float((rz > 3.5).mean())
        else:
            f_i = np.zeros(n); infl_rate = 0.0

        # ---- 4. trigger-sensitive inspection -------------------------------------------
        trig = {"found": False}
        t_i = np.zeros(n); bd_ev = 0.0
        if cfg.use_trigger:
            trig = self._trigger_inspection(detector, Xr, yr, Xb, yb, P, Xv, yv)
            if trig["found"]:
                delta = trig.get("probe_delta", 0.0)
                n_feat = len(trig["features"])
                bd_ev = 1.0 if delta >= 0.25 else (0.6 if n_feat >= 2 else 0.3)
                if bd_ev >= 0.6:
                    t_i = trig["match_mask"].astype(float)
                    if not any(kt["features"] == trig["features"] for kt in self.known_triggers):
                        self.known_triggers.append({"features": trig["features"], "group_label": trig["group_label"]})
        # known triggers (discovered in earlier rounds) are matched on every batch
        known_hit = np.zeros(n, dtype=bool)
        if cfg.use_trigger:
            for kt in self.known_triggers:
                m = np.ones(n, dtype=bool)
                for f, v in kt["features"].items():
                    m &= np.abs(Xb[:, FEATURE_INDEX[f]] - v) <= 1e-6 + 1e-3 * abs(v)
                known_hit |= m
            if known_hit.any():
                t_i = np.maximum(t_i, known_hit.astype(float))
                bd_ev = max(bd_ev, 0.6)
        rep.trigger = None if not trig["found"] else {k: v for k, v in trig.items() if k != "match_mask"}
        if rep.trigger is None and known_hit.any():
            rep.trigger = {"found": True, "features": self.known_triggers[-1]["features"], "n_match": int(known_hit.sum()), "probe_delta": None, "known": True}

        # ---- fuse batch-level evidence ----------------------------------------------------
        ev = {
            "label_flip": self._ev("knn", knn_rate, 0.01) if cfg.use_label_signals else 0.0,
            "conflict": (self._ev("conf_ben", conf_ben, 0.005) * (1 - shift)) if cfg.use_label_signals else 0.0,
            "influence": self._ev("infl", infl_rate, 0.005) if cfg.use_influence else 0.0,
            "backdoor": bd_ev,
        }
        poison = 1 - (1 - ev["label_flip"]) * (1 - ev["conflict"]) * (1 - ev["backdoor"]) * (1 - 0.7 * ev["influence"])
        rep.poison_score = float(poison); rep.evidence = ev
        shift_flag = shift >= 0.25; poison_flag = poison >= 0.40
        rep.verdict = ("MIXED" if shift_flag and poison_flag else "POISONING_SUSPECTED" if poison_flag
                       else "BENIGN_DRIFT" if shift_flag else "STABLE")
        rep.signals = {"domain_auc": auc, "ks_fraction": ks_frac, "conflict_benign_rate": conf_ben,
                       "knn_inconsistency_rate": knn_rate, "harmful_influence_rate": infl_rate,
                       "null_auc": mu_a}

        # ---- per-sample suspicion --------------------------------------------------------------
        s = 1 - (1 - 0.65 * c_i) * (1 - 0.75 * k_i) * (1 - 0.35 * f_i) * (1 - 0.95 * t_i)
        rep.suspicion = s
        rep.components = {"conflict": c_i, "knn": k_i, "influence": f_i, "trigger": t_i}
        rep.threshold = cfg.q_alert if poison_flag else cfg.q_normal

        # ---- plain-language notes --------------------------------------------------------------
        N = rep.notes
        if shift_flag:
            names = ", ".join(f["label"].lower() for f in rep.shifted_features) or "several traffic properties"
            N.append(f"The overall shape of the traffic has changed (shift score {shift:.2f}); mostly: {names}.")
        else:
            N.append("The overall shape of the traffic is similar to what we already know.")
        if ev["label_flip"] > 0.2:
            N.append(f"{knn_rate:.0%} of the labels disagree with what almost identical flows are labelled — a sign of label tampering.")
        if ev["conflict"] > 0.2:
            N.append(f"{conf_ben:.1%} of flows labelled 'normal' are confidently recognised as attacks by the trusted model.")
        if trig["found"]:
            fs = ", ".join(f"{FEATURE_PLAIN[f].lower()} = {v:g}" for f, v in trig["features"].items())
            N.append(f"A hidden 'trigger' pattern was found ({fs}) in {trig.get('n_match', 0)} flows; training on it would "
                     f"{'teach the model to ignore attacks carrying it' if bd_ev >= 0.6 else 'possibly create a back door'} (probe score {trig.get('probe_delta', 0):+.2f}).")
        if not (ev["label_flip"] > 0.2 or ev["conflict"] > 0.2 or trig["found"]) and shift_flag:
            N.append("Labels agree with neighbouring flows, so this looks like genuine evolution rather than tampering.")
        return rep
