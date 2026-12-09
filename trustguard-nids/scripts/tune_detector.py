#!/usr/bin/env python3
"""Detector hyper-parameter search on DEV data only (time-aware, forward-chaining folds).

Dev data = synthetic regimes s = 0, .25, .5, .75, 1 drawn with DEV seeds; fold k trains on regimes < k and validates on regime k.
Coordinate descent over a small documented grid; ties keep the earlier (simpler / cheaper) value. The MLP member is kept only if it
improves the dev score by >= 0.003. Output: trustguard/detector_params.json and results/detector_tuning_dev.json.
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from trustguard.config import RESULTS_DIR  # noqa: E402
from trustguard.data.synthetic import SyntheticStream  # noqa: E402
from trustguard.models.detector import DEFAULTS, PARAMS_PATH, Detector, macro_f1  # noqa: E402

GRID = {"balance": ["none", "sqrt", "balanced"], "n_trees": [60, 120], "max_depth": [10, 14, 20], "boost_iter": [60, 120],
        "lr": [0.08, 0.12], "hgb_depth": [4, 6], "use_mlp": [False, True]}
DEV_SEEDS = [0, 1, 2]


def dev_folds():
    st = SyntheticStream()
    regimes = [0.0, 0.25, 0.5, 0.75, 1.0]
    data = {r: [st.sample(1800, r, np.random.default_rng(1000 + sd * 10 + i)) for sd in DEV_SEEDS] for i, r in enumerate(regimes)}
    return data, regimes


def score(params: dict, data, regimes) -> float:
    vals = []
    for si in range(len(DEV_SEEDS)):
        for k in (2, 3, 4):
            X = np.vstack([data[regimes[j]][si][0] for j in range(k)]); y = np.concatenate([data[regimes[j]][si][1] for j in range(k)])
            Xv, yv = data[regimes[k]][si]
            vals.append(macro_f1(yv, Detector(seed=si, **params).fit(X, y).predict(Xv)))
    return float(np.mean(vals))


def main() -> None:
    data, regimes = dev_folds()
    cur = dict(DEFAULTS)
    log = []
    base = score(cur, data, regimes)
    log.append({"params": dict(cur), "score": base, "step": "defaults"})
    print("defaults", round(base, 4), flush=True)
    for name, values in GRID.items():
        best_v, best_s = cur[name], score(cur, data, regimes)
        for v in values:
            if v == cur[name]:
                continue
            s = score({**cur, name: v}, data, regimes)
            log.append({"params": {**cur, name: v}, "score": s, "step": f"{name}={v}"})
            print(f"{name}={v}: {s:.4f} (current best {best_s:.4f})", flush=True)
            margin = 0.003 if name == "use_mlp" else 0.0
            if s > best_s + margin:
                best_v, best_s = v, s
        cur[name] = best_v
    final = score(cur, data, regimes)
    PARAMS_PATH.write_text(json.dumps(cur, indent=1))
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "detector_tuning_dev.json").write_text(json.dumps({"dev_seeds": DEV_SEEDS, "grid": GRID, "evaluations": log, "chosen": cur,
                                                                      "dev_score_defaults": base, "dev_score_chosen": final}, indent=1))
    print("chosen", cur, "dev macro-F1", round(final, 4), "vs defaults", round(base, 4))


if __name__ == "__main__":
    main()
