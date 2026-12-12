"""FastAPI server for the Agentic SDLC — Automated API Endpoint Builder."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import threading
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents import get_model_name, load_environment, make_log
from graph import sdlc_graph

load_environment()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
WORKSPACE_ROOT = BASE_DIR / "workspace"
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Agentic SDLC — Automated API Endpoint Builder",
    description=(
        "Multi-agent LangGraph system (Planner, Developer, Tester, Reviewer) "
        "that designs, implements, tests, security-audits, and packages FastAPI endpoints."
    ),
    version="1.0.0",
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class RunRequest(BaseModel):
    """Product Owner request payload to kick off an Agentic SDLC run."""

    requirement: str = Field(
        ...,
        min_length=10,
        max_length=5000,
        description="Plain-English API requirement from the Product Owner",
    )
    max_iterations: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum Developer-Tester-Reviewer refinement cycles",
    )


_RUNS_LOCK = threading.Lock()
_RUNS: dict[str, dict[str, Any]] = {}


def _sanitize_slug(name: str, fallback: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return slug or fallback


def _determine_next_node(node_name: str, state: dict[str, Any]) -> str | None:
    iteration = int(state.get("iteration", 0))
    max_iterations = int(state.get("max_iterations", 3))
    if node_name == "planner":
        return "developer"
    if node_name == "developer":
        return "tester"
    if node_name == "tester":
        if not state.get("test_passed", False) and iteration < max_iterations:
            return "developer"
        return "reviewer"
    if node_name == "reviewer":
        if state.get("review_passed", False) or iteration >= max_iterations:
            return None
        return "developer"
    return None


def _publish_event(
    run_id: str,
    loop: asyncio.AbstractEventLoop,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    event = {
        "event": event_type,
        "timestamp": datetime.now(UTC).isoformat(),
        "data": payload,
    }
    with _RUNS_LOCK:
        run = _RUNS.get(run_id)
        if not run:
            return
        run["events"].append(event)
        subscribers = list(run["subscribers"])

    for queue in subscribers:
        loop.call_soon_threadsafe(queue.put_nowait, event)


def _execute_sdlc_run(run_id: str, loop: asyncio.AbstractEventLoop) -> None:
    with _RUNS_LOCK:
        run = _RUNS[run_id]
        initial_state = dict(run["state"])

    _publish_event(
        run_id,
        loop,
        "run_started",
        {
            "run_id": run_id,
            "active_node": "planner",
            "status": "running",
            "log": make_log(
                agent="orchestrator",
                level="info",
                iteration=0,
                message="Initialized LangGraph SDLC pipeline. Dispatching Planning Agent...",
            ),
        },
    )

    try:
        merged_state: dict[str, Any] = dict(initial_state)
        merged_state.setdefault("logs", [])

        for update in sdlc_graph.stream(initial_state, stream_mode="updates"):
            for node_name, node_delta in update.items():
                new_logs = node_delta.get("logs", [])
                for key, val in node_delta.items():
                    if key == "logs":
                        merged_state["logs"].extend(val)
                    else:
                        merged_state[key] = val

                next_node = _determine_next_node(node_name, merged_state)
                with _RUNS_LOCK:
                    run["state"] = dict(merged_state)
                    run["active_node"] = next_node

                snapshot = {
                    "run_id": run_id,
                    "node": node_name,
                    "next_node": next_node,
                    "active_node": next_node,
                    "iteration": merged_state.get("iteration", 0),
                    "max_iterations": merged_state.get("max_iterations", 3),
                    "status": merged_state.get("status", "running"),
                    "new_logs": new_logs,
                    "plan_markdown": merged_state.get("plan_markdown", ""),
                    "plan": merged_state.get("plan"),
                    "generated_files": merged_state.get("generated_files", {}),
                    "test_passed": merged_state.get("test_passed"),
                    "test_output": merged_state.get("test_output", ""),
                    "test_summary": merged_state.get("test_summary"),
                    "ruff_passed": merged_state.get("ruff_passed"),
                    "ruff_output": merged_state.get("ruff_output", ""),
                    "bandit_passed": merged_state.get("bandit_passed"),
                    "bandit_output": merged_state.get("bandit_output", ""),
                    "review_passed": merged_state.get("review_passed"),
                    "review_report": merged_state.get("review_report"),
                }
                _publish_event(run_id, loop, "node_update", snapshot)

        final_status = merged_state.get("status", "completed")
        if final_status == "running":
            final_status = (
                "approved"
                if merged_state.get("review_passed")
                else "max_iterations_reached"
            )
            merged_state["status"] = final_status

        with _RUNS_LOCK:
            run["state"] = dict(merged_state)
            run["active_node"] = None
            run["done"] = True

        _publish_event(
            run_id,
            loop,
            "run_completed",
            {
                "run_id": run_id,
                "status": final_status,
                "iteration": merged_state.get("iteration", 0),
                "review_passed": bool(merged_state.get("review_passed", False)),
                "log": make_log(
                    agent="orchestrator",
                    level="success" if final_status == "approved" else "warning",
                    iteration=int(merged_state.get("iteration", 0)),
                    message=(
                        "Pipeline approved and ready for download."
                        if final_status == "approved"
                        else "Pipeline finished at max iterations. Review findings before deployment."
                    ),
                ),
            },
        )
    except Exception as exc:  # noqa: BLE001
        err_msg = f"{type(exc).__name__}: {exc}"
        with _RUNS_LOCK:
            run["state"]["status"] = "error"
            run["error"] = err_msg
            run["active_node"] = None
            run["done"] = True

        _publish_event(
            run_id,
            loop,
            "run_error",
            {
                "run_id": run_id,
                "status": "error",
                "error": err_msg,
                "log": make_log(
                    agent="orchestrator",
                    level="error",
                    iteration=int(run["state"].get("iteration", 0)),
                    message=f"Pipeline failed: {err_msg}",
                ),
            },
        )


@app.get("/", include_in_schema=False)
async def serve_ui() -> FileResponse:
    """Serve the Product Owner single-page web UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="UI index.html not found")
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check() -> JSONResponse:
    """Return service health and Gemini key configuration status."""
    has_key = any(
        bool(os.getenv(k, "").strip())
        for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "API_KEY")
    )
    return JSONResponse(
        {
            "status": "ok",
            "model": get_model_name(),
            "gemini_key_configured": has_key,
        }
    )


@app.post("/api/runs", status_code=status.HTTP_202_ACCEPTED)
async def start_run(payload: RunRequest) -> JSONResponse:
    """Create an isolated workspace and start the cyclic LangGraph SDLC run."""
    run_id = uuid.uuid4().hex[:12]
    run_workspace = (WORKSPACE_ROOT / run_id).resolve()
    run_workspace.mkdir(parents=True, exist_ok=True)

    initial_state: dict[str, Any] = {
        "run_id": run_id,
        "workspace_dir": str(run_workspace),
        "requirement": payload.requirement.strip(),
        "iteration": 0,
        "max_iterations": payload.max_iterations,
        "status": "running",
        "logs": [],
    }

    with _RUNS_LOCK:
        _RUNS[run_id] = {
            "run_id": run_id,
            "workspace_dir": str(run_workspace),
            "state": initial_state,
            "active_node": "planner",
            "events": [],
            "subscribers": [],
            "done": False,
            "error": None,
        }

    loop = asyncio.get_running_loop()
    thread = threading.Thread(
        target=_execute_sdlc_run,
        args=(run_id, loop),
        daemon=True,
        name=f"sdlc-run-{run_id}",
    )
    thread.start()

    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={"run_id": run_id, "status": "running"},
    )


@app.get("/api/runs/{run_id}")
async def get_run_status(run_id: str) -> JSONResponse:
    """Return the latest state snapshot for a given SDLC run."""
    with _RUNS_LOCK:
        run = _RUNS.get(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        state = dict(run["state"])
        active_node = run["active_node"]
        done = run["done"]
        error = run["error"]

    return JSONResponse(
        {
            "run_id": run_id,
            "done": done,
            "active_node": active_node,
            "error": error,
            "status": state.get("status", "running"),
            "iteration": state.get("iteration", 0),
            "max_iterations": state.get("max_iterations", 3),
            "requirement": state.get("requirement", ""),
            "plan": state.get("plan"),
            "plan_markdown": state.get("plan_markdown", ""),
            "generated_files": state.get("generated_files", {}),
            "test_passed": state.get("test_passed"),
            "test_output": state.get("test_output", ""),
            "test_summary": state.get("test_summary"),
            "ruff_passed": state.get("ruff_passed"),
            "ruff_output": state.get("ruff_output", ""),
            "bandit_passed": state.get("bandit_passed"),
            "bandit_output": state.get("bandit_output", ""),
            "review_passed": state.get("review_passed"),
            "review_report": state.get("review_report"),
            "logs": state.get("logs", []),
        }
    )


@app.get("/api/runs/{run_id}/stream")
async def stream_run_events(run_id: str) -> StreamingResponse:
    """Stream real-time Server-Sent Events (SSE) for an SDLC run."""
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    with _RUNS_LOCK:
        run = _RUNS.get(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        backlog = list(run["events"])
        is_done = run["done"]
        if not is_done:
            run["subscribers"].append(queue)

    async def event_generator():
        try:
            for event in backlog:
                yield f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"
                if event["event"] in ("run_completed", "run_error"):
                    return

            if is_done:
                return

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=20.0)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue

                yield f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"
                if event["event"] in ("run_completed", "run_error"):
                    break
        finally:
            with _RUNS_LOCK:
                current_run = _RUNS.get(run_id)
                if current_run and queue in current_run["subscribers"]:
                    current_run["subscribers"].remove(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/runs/{run_id}/files")
async def list_run_files(run_id: str) -> JSONResponse:
    """List generated files for a run."""
    with _RUNS_LOCK:
        run = _RUNS.get(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        files = dict(run["state"].get("generated_files", {}))
    return JSONResponse({"run_id": run_id, "files": files})


@app.get("/api/runs/{run_id}/download")
async def download_run_zip(run_id: str) -> StreamingResponse:
    """Package the generated FastAPI project in workspace/<run_id> as a ZIP archive."""
    with _RUNS_LOCK:
        run = _RUNS.get(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        ws_dir = Path(run["workspace_dir"]).resolve()
        plan = run["state"].get("plan") or {}
        project_name = _sanitize_slug(str(plan.get("project_name", "")), f"api-{run_id}")

    if not ws_dir.is_dir():
        raise HTTPException(status_code=404, detail="Workspace directory not found")

    buffer = io.BytesIO()
    file_count = 0
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(ws_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(ws_dir).as_posix()
            if "__pycache__" in rel or ".pytest_cache" in rel or rel.endswith(".pyc"):
                continue
            zf.write(file_path, arcname=f"{project_name}/{rel}")
            file_count += 1

    if file_count == 0:
        raise HTTPException(
            status_code=400, detail="No generated files are available yet to package."
        )

    buffer.seek(0)
    headers = {"Content-Disposition": f'attachment; filename="{project_name}.zip"'}
    return StreamingResponse(buffer, media_type="application/zip", headers=headers)
