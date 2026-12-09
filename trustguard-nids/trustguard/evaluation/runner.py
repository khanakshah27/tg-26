"""Resumable, parallel task runner with a per-(scenario, system, seed) result cache in ``results/cache/``."""
from __future__ import annotations

import hashlib
import json

from ..config import RESULTS_DIR

CACHE_DIR = RESULTS_DIR / "cache"
PROTOCOL_VERSION = "2"      # bump when experiment code changes results, so stale cache entries are never reused


def task_key(task: tuple) -> str:
    return hashlib.sha256(json.dumps([PROTOCOL_VERSION, *task], default=str).encode()).hexdigest()[:24]


def _run(task: tuple) -> dict:
    from .experiments import run_task
    return run_task(*task)


def run_tasks(tasks: list[tuple], jobs: int = 1, cache: bool | None = None, verbose: bool = False, cache_dir=None) -> list[dict]:
    """Run ``tasks`` (scenario, system, seed, rounds, rate, dataset); cached results are reused when ``cache`` is true
    (``--resume``). Results are always written to the cache."""
    cdir = cache_dir or CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    out: list[dict | None] = [None] * len(tasks)
    todo = []
    for i, t in enumerate(tasks):
        p = cdir / f"{task_key(t)}.json"
        if cache and p.exists():
            out[i] = json.loads(p.read_text())
            if verbose:
                print(f"  [cache] {t[0]}/{t[1]}/seed{t[2]}", flush=True)
        else:
            todo.append(i)
    if todo:
        if jobs and jobs > 1:
            from joblib import Parallel, delayed
            res = Parallel(n_jobs=jobs, verbose=0)(delayed(_run)(tasks[i]) for i in todo)
        else:
            res = []
            for i in todo:
                res.append(_run(tasks[i]))
                if verbose:
                    print(f"  done {tasks[i][0]}/{tasks[i][1]}/seed{tasks[i][2]} in {res[-1]['seconds']}s", flush=True)
        for i, r in zip(todo, res):
            out[i] = r
            (cdir / f"{task_key(tasks[i])}.json").write_text(json.dumps(r, default=float))
    return out  # type: ignore[return-value]
