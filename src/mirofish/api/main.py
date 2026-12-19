"""FastAPI service exposing the pipeline.

Optional - the CLI is the primary interface. This exists so the report can be
served during a demo and so runs can be triggered from a browser.
"""

from __future__ import annotations

import logging
from datetime import date

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse

from mirofish import __version__
from mirofish.core.config import get_config
from mirofish.core.orchestrator import Orchestrator
from mirofish.core.registry import catalog
from mirofish.core.telemetry import setup_logging

log = logging.getLogger(__name__)

app = FastAPI(
    title="MiroFish",
    description=(
        "Layered multi-agent swarm for Indian equity market intelligence. "
        "Research tool. Not investment advice. Not SEBI-registered."
    ),
    version=__version__,
)


@app.on_event("startup")
async def _startup() -> None:
    setup_logging(get_config())


@app.get("/health")
async def health() -> dict:
    from mirofish.providers import health_report

    config = get_config()
    return {
        "status": "ok",
        "version": __version__,
        "offline": config.offline,
        "providers": health_report(config),
        "llm_configured": bool(config.secret("GEMINI_API_KEY")),
    }


@app.get("/agents")
async def list_agents() -> dict:
    rows = catalog()
    return {
        "count": len(rows),
        "deterministic": sum(1 for r in rows if r["kind"] == "deterministic"),
        "reasoning": sum(1 for r in rows if r["kind"] == "reasoning"),
        "agents": rows,
    }


@app.get("/graph")
async def graph() -> dict:
    from mirofish.core.dag import build_plan, to_mermaid
    from mirofish.core.registry import load_all_agents

    config = get_config()
    load_all_agents()
    plan = build_plan(config.dag_spec())
    return {
        "waves": plan.waves,
        "max_parallelism": plan.max_parallelism,
        "mermaid": to_mermaid(plan),
    }


@app.post("/run")
async def run_pipeline(
    as_of: date | None = Query(None, description="Analysis date"),
    offline: bool = Query(False, description="Use synthetic data"),
) -> JSONResponse:
    config = get_config()
    try:
        ctx = await Orchestrator(config).run(as_of=as_of, offline=offline)
    except Exception as exc:  # noqa: BLE001
        log.exception("pipeline run failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return JSONResponse(content=ctx.to_dict())


@app.post("/run/report", response_class=HTMLResponse)
async def run_and_report(
    as_of: date | None = Query(None),
    offline: bool = Query(False),
) -> HTMLResponse:
    from mirofish.reporting import render_html

    config = get_config()
    try:
        ctx = await Orchestrator(config).run(as_of=as_of, offline=offline)
    except Exception as exc:  # noqa: BLE001
        log.exception("pipeline run failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return HTMLResponse(content=render_html(ctx, config))


@app.get("/runs")
async def list_runs(limit: int = Query(20, le=200)) -> dict:
    config = get_config()
    run_dir = config.path("run.artifact_dir", "./data/runs")
    if not run_dir.exists():
        return {"runs": []}
    files = sorted(
        (f for f in run_dir.glob("*.json") if not f.name.endswith(".manifest.json")),
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    return {
        "runs": [
            {"run_id": f.stem, "size_bytes": f.stat().st_size, "modified": f.stat().st_mtime}
            for f in files[:limit]
        ]
    }


@app.get("/runs/{run_id}")
async def get_run(run_id: str) -> JSONResponse:
    import json

    config = get_config()
    path = config.path("run.artifact_dir", "./data/runs") / f"{run_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"run '{run_id}' not found")
    return JSONResponse(content=json.loads(path.read_text(encoding="utf-8")))


@app.get("/calibration")
async def calibration_status() -> dict:
    from mirofish.backtest.calibration import load_calibrator

    calibrator = load_calibrator(get_config())
    if calibrator is None:
        return {
            "fitted": False,
            "note": (
                "No calibration model. All confidence figures are raw "
                "self-assessments and must not be read as probabilities."
            ),
        }
    return {"fitted": True, **calibrator.to_dict()}
