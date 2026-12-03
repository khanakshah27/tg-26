"""FastAPI server: JSON API + static single-page UI (no Streamlit, no Docker)."""
from __future__ import annotations

import json
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import RESULTS_DIR, WEB_DIR
from .lab import Lab

warnings.filterwarnings("ignore")

lab = Lab()


@asynccontextmanager
async def lifespan(_: FastAPI):
    lab.start_async()      # train + calibrate in a background thread so the UI loads instantly
    yield


app = FastAPI(title="TrustGuard-NIDS", version="1.0.0", lifespan=lifespan)


class StepIn(BaseModel):
    drift: float = Field(0.0, ge=0, le=1)
    poison: str = Field("none", pattern="^(none|flip|backdoor|both)$")
    rate: float = Field(0.0, ge=0, le=0.5)


class SampleIn(BaseModel):
    n: int = Field(24, ge=5, le=80)
    attack_share: float = Field(0.35, ge=0, le=1)
    drift: float = Field(0.0, ge=0, le=1)


class PoisonKBIn(BaseModel):
    n_per_kind: int = Field(2, ge=1, le=4)


class RollbackIn(BaseModel):
    version: int


class ActionIn(BaseModel):
    action: str = Field(pattern="^(release|discard)$")


def _need_ready() -> None:
    if not lab.ready:
        raise HTTPException(status_code=503, detail=lab.error or f"warming up: {lab.progress}")


@app.get("/api/status")
def status() -> dict:
    return lab.status()


@app.post("/api/lab/reset")
def reset() -> dict:
    lab.start_async()
    return {"ok": True}


@app.post("/api/lab/step")
def step(body: StepIn) -> dict:
    _need_ready()
    return lab.step(body.drift, body.poison, body.rate)


@app.post("/api/monitor/sample")
def sample(body: SampleIn) -> dict:
    _need_ready()
    return lab.sample_traffic(body.n, body.attack_share, body.drift)


@app.get("/api/monitor/alert/{index}")
def alert(index: int) -> dict:
    _need_ready()
    try:
        return lab.alert_detail(index)
    except (KeyError, IndexError):
        raise HTTPException(404, "no such flow in the latest sample")


@app.get("/api/kb")
def kb() -> dict:
    _need_ready()
    return lab.kb_view()


@app.post("/api/kb/poison")
def kb_poison(body: PoisonKBIn) -> dict:
    _need_ready()
    return lab.kb_poison(body.n_per_kind)


@app.post("/api/kb/reset")
def kb_reset() -> dict:
    _need_ready()
    return lab.kb_reset()


@app.get("/api/kb/search")
def kb_search(q: str, k: int = 5) -> dict:
    _need_ready()
    return lab.kb_search(q, min(max(k, 1), 10))


@app.get("/api/versions")
def versions() -> dict:
    _need_ready()
    return {"versions": lab.pg.updater.version_list()}


@app.post("/api/versions/rollback")
def rollback(body: RollbackIn) -> dict:
    _need_ready()
    with lab.lock:
        r = lab.pg.rollback(body.version)
    if not r.get("ok"):
        raise HTTPException(404, r.get("error", "unknown version"))
    return r


@app.get("/api/audit")
def audit(limit: int = 80) -> dict:
    _need_ready()
    with lab.lock:
        return {"events": lab.pg.audit[-limit:][::-1]}


@app.get("/api/quarantine")
def quarantine(limit: int = 40) -> dict:
    _need_ready()
    return lab.quarantine_list(limit)


@app.post("/api/quarantine/{qid}")
def quarantine_action(qid: str, body: ActionIn) -> dict:
    _need_ready()
    r = lab.quarantine_action(qid, body.action)
    if not r.get("ok"):
        raise HTTPException(404, "unknown item")
    return r


@app.get("/api/results")
def results() -> JSONResponse:
    p = RESULTS_DIR / "experiments.json"
    if not p.exists():
        raise HTTPException(404, "No experiment results yet. Run: python scripts/run_experiments.py")
    return JSONResponse(json.loads(p.read_text()))


# ---- static UI -----------------------------------------------------------
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
