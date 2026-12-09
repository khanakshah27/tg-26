#!/usr/bin/env python3
"""Profile one TrustGuard batch:  python scripts/profile_batch.py   (prints stage times and the top hotspots; target <= 5 s per batch)."""
import cProfile
import io
import pstats
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from trustguard.agents.orchestrator import TrustGuardConfig, TrustGuardNIDS  # noqa: E402
from trustguard.data.poisoning import apply_poison  # noqa: E402
from trustguard.data.synthetic import SyntheticStream  # noqa: E402
from trustguard.features import FeatureSpace  # noqa: E402
from trustguard.intel.seed import build_seed_kb  # noqa: E402

rng = np.random.default_rng(0)
st = SyntheticStream()
X0, y0 = st.sample(3000, 0.0, rng)
Xv, yv = st.sample(1600, 0.0, rng)
tg = TrustGuardNIDS(FeatureSpace().fit(X0), build_seed_kb(), TrustGuardConfig(explainer_backend="template"), 0)
t = time.time()
tg.bootstrap(X0, y0, Xv, yv, 1500)
print(f"bootstrap (train + calibrate Judge): {time.time() - t:.1f}s")
Xb, yb = st.sample(1500, 0.3, rng)
Xp, yp, m = apply_poison(Xb, yb, "both", 0.2, rng)
tg.process_batch(*st.sample(1500, 0.0, rng))                      # warm-up round
pr = cProfile.Profile()
t = time.time()
pr.enable(); info = tg.process_batch(Xp, yp, m); pr.disable()
print(f"batch: {time.time() - t:.2f}s total; stages {info['stage_seconds']}")
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(14)
print(s.getvalue()[:3500])
