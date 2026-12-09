"""FastAPI server: JSON API + static single-page UI (no Streamlit, no Docker)."""
from __future__ import annotations

import json
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import DATA_DIR, RESULTS_DIR, WEB_DIR
from ..llm import registry
from ..redteam import guardrails
from ..redteam.campaigns import BY_ID, listing
from ..redteam.flows import flows_from_csv, flows_from_pcap, to_matrix
from ..redteam.mock import MOCK_SOURCE, MockLab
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
    st = lab.status()
    spec = registry.spec_for(registry.active_id())
    return {**st, "llm": {"active": spec.id, "provider": spec.provider, "tier": spec.tier, "mock": spec.provider == "mock"},
            "lab_data": {"name": getattr(lab.stream, "name", "synthetic"), "mock": bool(getattr(lab.stream, "mock", False))}}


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


# ---- LLM / GenAI ------------------------------------------------------------
class ModelIn(BaseModel):
    id: str = Field(min_length=1, max_length=80)


@app.get("/api/llm/models")
def llm_models() -> dict:
    """Reachability only (no paid calls). API keys are never read into, or returned by, this route."""
    return {"active": registry.active_id(), "models": registry.available_models()}


@app.post("/api/llm/select")
def llm_select(body: ModelIn) -> dict:
    try:
        registry.set_active(body.id)
    except KeyError:
        raise HTTPException(404, "unknown model id")
    return {"active": registry.active_id()}


@app.get("/api/llm/assistant")
def llm_assistant() -> dict:
    _need_ready()
    return lab.last_assistant or {"empty": True}


@app.post("/api/llm/assistant/regenerate")
def llm_regenerate() -> dict:
    _need_ready()
    try:
        return lab.regenerate_assistant()
    except KeyError:
        raise HTTPException(409, "run a round in the Live demo first")


# ---- XAI -------------------------------------------------------------------
@app.get("/api/xai/global")
def xai_global() -> dict:
    _need_ready()
    from ..xai.attribution import FeatureAttributor
    with lab.lock:
        U = lab.pg.updater
        att = FeatureAttributor(lab.pg.detector, U.Xbuf, U.ybuf)
        X, _ = lab.stream.sample(150, 0.0, __import__("numpy").random.default_rng(1))
        return {"method": att.method, "importance": att.global_importance(X)}


@app.get("/api/xai/trust/{entry_id:path}")
def xai_trust(entry_id: str) -> dict:
    _need_ready()
    rep = lab.pg.retriever.reports.get(entry_id)
    if rep is None:
        raise HTTPException(404, "unknown entry")
    from ..xai.phases import explain_trust
    return explain_trust(rep.to_dict()).to_dict()


def _results_file(name: str) -> JSONResponse:
    p = RESULTS_DIR / name
    if not p.exists():
        raise HTTPException(404, f"No {name} yet.")
    return JSONResponse(json.loads(p.read_text()))


@app.get("/api/xai/quality")
def xai_quality() -> JSONResponse:
    return _results_file("xai_eval.json")


@app.get("/api/eval/llm")
def eval_llm() -> JSONResponse:
    return _results_file("llm_eval.json")


EXTRA_RESULTS = {"operating_point": "operating_point.json", "sensitivity": "sensitivity.json", "retrieval_eval": "retrieval_eval.json",
                 "detector_eval": "detector_eval.json", "ti_effect": "ti_effect.json", "tuning_dev": "tuning_dev.json",
                 "human_review_summary": "human_review_summary.json", "detector_tuning_dev": "detector_tuning_dev.json"}


@app.get("/api/eval/extra/{name}")
def eval_extra(name: str) -> JSONResponse:
    """Whitelisted result files only (no arbitrary paths)."""
    if name not in EXTRA_RESULTS:
        raise HTTPException(404, "unknown result set")
    return _results_file(EXTRA_RESULTS[name])


# ---- red-team lab (defensive, guarded) -------------------------------------------------
CAPTURES = DATA_DIR / "redteam_captures"
_rt: dict = {"df": None}


class CampaignIn(BaseModel):
    campaign_id: str = Field(pattern="^[a-z-]{3,30}$")
    n: int = Field(200, ge=50, le=400)


class ImportIn(BaseModel):
    file: str = Field(min_length=1, max_length=120)


class FeedIn(BaseModel):
    poison: str = Field("none", pattern="^(none|flip|backdoor|both)$")
    rate: float = Field(0.0, ge=0, le=0.5)


def _capture_files() -> list[str]:
    return sorted(f.name for f in CAPTURES.glob("*") if f.suffix in (".csv", ".pcap")) if CAPTURES.exists() else []


def _flows_view(df) -> dict:
    mock = bool((df["source"] == MOCK_SOURCE).all())
    rows = df.head(40).round(3).to_dict(orient="records")
    return {"mock": mock, "total": int(len(df)), "by_label": df["label"].value_counts().to_dict(), "rows": rows,
            "banner": "MOCK DATA: synthetic flows tagged mock-metasploit. Not real Metasploit output." if mock else "Imported lab capture."}


@app.get("/api/redteam/status")
def redteam_status() -> dict:
    return {"mode": "mock" if not _capture_files() else "imported-captures-available", "mock_lab": MockLab().status(),
            "guard": guardrails.status(), "captures": _capture_files(), "campaigns": listing(),
            "explain": "TrustGuard never launches attacks. You capture labelled traffic in an isolated lab you own (any tool), "
                       "drop the CSV or pcap into data/redteam_captures/, and import it here. A mock lab is used when there is nothing to import."}


@app.post("/api/redteam/run")
def redteam_run(body: CampaignIn) -> dict:
    """Mock mode only: labelled synthetic flows for a scenario, mixed with normal background traffic."""
    if body.campaign_id not in BY_ID:
        raise HTTPException(404, "unknown scenario")
    lab_ = MockLab(1)
    parts = [lab_.run(body.campaign_id, body.n)]
    if BY_ID[body.campaign_id].family != "Benign":
        parts.append(lab_.run("normal-browse", body.n))
    _rt["df"] = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
    return _flows_view(_rt["df"])


@app.post("/api/redteam/import")
def redteam_import(body: ImportIn) -> dict:
    if body.file not in _capture_files():          # only files that already sit in the captures folder
        raise HTTPException(404, "no such capture in data/redteam_captures/")
    path = CAPTURES / body.file
    try:
        _rt["df"] = flows_from_pcap(path) if path.suffix == ".pcap" else flows_from_csv(path)
    except guardrails.LabGuardError as e:
        raise HTTPException(403, f"Refused by lab guardrails: {e}")
    except (ValueError, OSError, KeyError) as e:
        raise HTTPException(422, f"Could not read the capture: {e}")
    return _flows_view(_rt["df"])


@app.post("/api/redteam/feed")
def redteam_feed(body: FeedIn) -> dict:
    _need_ready()
    if _rt["df"] is None:
        raise HTTPException(409, "pick a scenario or import a capture first")
    X, y = to_matrix(_rt["df"])
    r = lab.feed_flows(X, y, body.poison, body.rate)
    r["data_source"] = {"mock": bool((_rt["df"]["source"] == MOCK_SOURCE).all()), "flows": int(len(y))}
    return r


# ---- static UI -----------------------------------------------------------
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
