"""FastAPI backend.

Runs are executed in a background thread and kept in memory (single-user, local prototype).
"""

from __future__ import annotations

import threading
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from researchmind import __version__
from researchmind.orchestration.coordination import STRATEGIES

app = FastAPI(title="ResearchMind", version=__version__)
_RUNS: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()


class RunRequest(BaseModel):
    question: str
    strategy: str = "hierarchical"
    provider: str | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/strategies")
def strategies() -> list[str]:
    return list(STRATEGIES)


def _execute(run_id: str, req: RunRequest) -> None:
    from researchmind.orchestration.builder import build_context
    from researchmind.orchestration.coordination import run_research, summarize

    try:
        ctx = build_context(req.provider)
        state = run_research(req.question, ctx, req.strategy, run_id=run_id)
        result = {"status": "done", "summary": summarize(state),
                  "report": state["report"].markdown if state.get("report") else None,
                  "errors": state.get("errors") or []}
    except Exception as exc:  # surfaced to the client, logged by the agent layer
        result = {"status": "failed", "error": str(exc)}
    with _LOCK:
        _RUNS[run_id].update(result)


@app.post("/runs", status_code=202)
def create_run(req: RunRequest) -> dict[str, str]:
    if req.strategy not in STRATEGIES:
        raise HTTPException(422, f"strategy must be one of {STRATEGIES}")
    from researchmind.models.schemas import new_id

    run_id = new_id("run")
    with _LOCK:
        _RUNS[run_id] = {"status": "running", "question": req.question,
                         "strategy": req.strategy}
    threading.Thread(target=_execute, args=(run_id, req), daemon=True).start()
    return {"run_id": run_id, "status": "running"}


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    with _LOCK:
        if run_id not in _RUNS:
            raise HTTPException(404, "run not found")
        return dict(_RUNS[run_id])
