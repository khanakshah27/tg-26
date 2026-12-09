"""Gated Adaptation and Recovery Agent.

Owns the model lifecycle:

* **gate**       a candidate update is trained on (replay buffer + validated samples) and only
                 committed if it does not hurt the trusted validation set and shows no
                 back-door behaviour for any trigger discovered so far;
* **checkpoint** every committed model is a numbered, restorable version;
* **rollback**   restore any earlier version (manually, or automatically if a post-commit
                 check fails);
* **quarantine** samples that were held back are stored with the reason, for analyst review.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from ..config import BENIGN, CHECKPOINT_DIR
from ..data.poisoning import stamp_trigger
from ..models.detector import Detector, macro_f1


@dataclass
class AdaptationConfig:
    buffer_cap: int = 9000
    max_val_drop: float = 0.025
    max_asr_increase: float = 0.15
    hold_fraction: float = 0.60       # quarantining more than this share holds the entire batch
    persist: bool = False             # write checkpoints to disk (UI mode)
    min_accept: int = 30


@dataclass
class ModelVersion:
    id: int
    detector: Detector
    created: float
    note: str
    val_f1: float
    n_train: int
    round: int


class GatedAdaptationAgent:
    name = "Safe Updater"

    def __init__(self, cfg: AdaptationConfig | None = None, seed: int = 0, tag: str = "tg") -> None:
        self.cfg = cfg or AdaptationConfig()
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.tag = tag
        self.versions: list[ModelVersion] = []
        self.current: int = -1
        self.Xbuf = np.zeros((0, 13)); self.ybuf = np.zeros(0, dtype=int)
        self.Xv = None; self.yv = None
        self.quarantine: list[dict] = []
        self.round = 0

    # ------------------------------------------------------------------
    @property
    def detector(self) -> Detector:
        return self.versions[self.current].detector

    def _commit(self, det: Detector, note: str, f1: float, n_train: int) -> ModelVersion:
        v = ModelVersion(id=len(self.versions) + 1, detector=det, created=time.time(), note=note, val_f1=f1,
                         n_train=n_train, round=self.round)
        self.versions.append(v)
        self.current = len(self.versions) - 1
        if self.cfg.persist:
            d = CHECKPOINT_DIR / self.tag
            d.mkdir(parents=True, exist_ok=True)
            joblib.dump(det, d / f"model_v{v.id}.joblib")
        return v

    def bootstrap(self, X0, y0, Xv, yv) -> ModelVersion:
        self.Xbuf, self.ybuf = X0.copy(), y0.copy()
        self.Xv, self.yv = Xv, yv
        det = Detector(seed=self.seed).fit(X0, y0)
        det.fit_temperature(Xv, yv)
        f1 = macro_f1(yv, det.predict(Xv))
        return self._commit(det, "initial model trained on trusted data", f1, len(y0))

    # ------------------------------------------------------------------
    def _asr(self, det: Detector, trigger: dict, target: int) -> float:
        mal = np.flatnonzero(self.yv != target)[:300]
        if len(mal) == 0:
            return 0.0
        return float((det.predict(stamp_trigger(self.Xv[mal], trigger)) == target).mean())

    def attempt_update(self, Xb, yb, accepted: np.ndarray, known_triggers: list[dict], gate: bool = True) -> dict:
        """Try to adapt on the accepted samples; returns a status dict."""
        self.round += 1
        cur = self.versions[self.current]
        n_acc = int(accepted.sum())
        res = {"status": "skipped", "reason": "", "version": cur.id, "val_f1_before": cur.val_f1,
               "val_f1_after": cur.val_f1, "n_accepted": n_acc, "asr_delta": 0.0}
        if n_acc < self.cfg.min_accept:
            res["reason"] = "too few trustworthy samples to learn from"
            return res
        Xa, ya = Xb[accepted], yb[accepted]
        Xtr = np.vstack([self.Xbuf, Xa]); ytr = np.r_[self.ybuf, ya]
        cand = Detector(seed=self.seed + self.round).fit(Xtr, ytr)
        cand.fit_temperature(self.Xv, self.yv)
        f1c = macro_f1(self.yv, cand.predict(self.Xv))
        res["val_f1_after"] = f1c
        if gate:
            if cur.val_f1 - f1c > self.cfg.max_val_drop:
                res.update(status="rejected", reason=f"candidate model would lose {cur.val_f1 - f1c:.1%} accuracy on trusted validation data — update rolled back")
                return res
            worst = 0.0
            for t in known_triggers:
                worst = max(worst, self._asr(cand, t["features"], t["group_label"]) - self._asr(cur.detector, t["features"], t["group_label"]))
            res["asr_delta"] = worst
            if worst > self.cfg.max_asr_increase:
                res.update(status="rejected", reason=f"candidate model reacts to a discovered trigger (+{worst:.0%} evasion) — update rolled back")
                return res
        v = self._commit(cand, f"adapted on {n_acc} validated samples", f1c, len(ytr))
        # replay buffer: keep a uniform sample of old + newly accepted data
        X2 = np.vstack([self.Xbuf, Xa]); y2 = np.r_[self.ybuf, ya]
        if len(y2) > self.cfg.buffer_cap:
            keep = self.rng.choice(len(y2), self.cfg.buffer_cap, replace=False)
            X2, y2 = X2[keep], y2[keep]
        self.Xbuf, self.ybuf = X2, y2
        res.update(status="committed", reason="update passed all checks", version=v.id)
        return res

    # ------------------------------------------------------------------
    def rollback(self, version_id: int) -> dict:
        for i, v in enumerate(self.versions):
            if v.id == version_id:
                self.current = i
                return {"ok": True, "version": version_id, "val_f1": v.val_f1}
        return {"ok": False, "error": f"unknown version {version_id}"}

    def store_quarantine(self, Xb, yb, mask, suspicion, ti_verdict, reasons, truth=None) -> None:
        for i in np.flatnonzero(mask):
            if len(self.quarantine) >= 5000:
                self.quarantine.pop(0)
            self.quarantine.append({"id": f"q{self.round}-{i}", "round": self.round, "given_label": int(yb[i]),
                                    "suspicion": float(suspicion[i]), "ti": int(ti_verdict[i]) if ti_verdict is not None else -1,
                                    "reason": reasons[i], "features": Xb[i].tolist(), "status": "held"})

    def version_list(self) -> list[dict]:
        return [{"id": v.id, "note": v.note, "val_f1": round(v.val_f1, 4), "n_train": v.n_train, "round": v.round,
                 "created": v.created, "current": i == self.current} for i, v in enumerate(self.versions)]
