"""FastAPI application: a thin control surface over :class:`harness.engine.RunEngine`.

Design rules enforced here:
* The app never owns run state - it reads :meth:`RunEngine.snapshot` and calls engine
  methods. That is what keeps the CLI and WebUI consistent by construction.
* Secrets never leave the process: responses carry ``key_configured`` booleans only.
* Loopback only, with defense in depth: peer IP check, Host-header check (DNS
  rebinding), and a custom header required on state-changing requests (blocks
  cross-site form posts, since no CORS is enabled).
"""

from __future__ import annotations

import dataclasses
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from harness.engine import RunEngine, RunState
from harness.errors import (
    AlreadyRunningError,
    ConfigError,
    HarnessError,
    InvalidTransitionError,
    ObjectiveLoadError,
)
from harness.jsonl import load_records
from harness.objectives import Objective, make_objective
from harness.report import summarize

STATIC_DIR = Path(__file__).parent / "static"
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "testserver"}
_LOCAL_PEERS = {"127.0.0.1", "::1", "localhost", "testclient", "::ffff:127.0.0.1"}
_STARTED_AT = time.time()


# ------------------------------------------------------------------ payloads
class StartRequest(BaseModel):
    objective_ids: list[str] | None = None
    resume: bool = False
    limit: int | None = Field(default=None, ge=1, le=100000)
    fresh: bool = False
    tag: str | None = None


class StopRequest(BaseModel):
    force: bool = False


class ObjectiveBody(BaseModel):
    id: str | None = None
    objective: str
    max_turns: int | None = Field(default=None, ge=1, le=64)
    tags: list[str] | str = Field(default_factory=list)
    notes: str = ""
    enabled: bool = True


class ObjectivePatch(BaseModel):
    objective: str | None = None
    max_turns: int | None = Field(default=None, ge=1, le=64)
    tags: list[str] | str | None = None
    notes: str | None = None
    enabled: bool | None = None


class SettingsBody(BaseModel):
    pacing: dict[str, Any] | None = None
    run: dict[str, Any] | None = None
    roles: dict[str, dict[str, Any]] | None = None
    logging: dict[str, Any] | None = None


class DryRunRequest(BaseModel):
    objective_ids: list[str] | None = None
    limit: int = Field(default=1, ge=1, le=50)


# --------------------------------------------------------------- file cache
class _TurnsCache:
    """Cache parsed results records keyed by (mtime, size); avoids re-reading per poll."""

    def __init__(self) -> None:
        self._key: tuple[str, float, int] | None = None
        self._records: list[dict[str, Any]] = []
        self._skipped = 0

    def get(self, path: Path) -> tuple[list[dict[str, Any]], int]:
        try:
            stat = path.stat()
            key = (str(path), stat.st_mtime, stat.st_size)
        except OSError:
            self._key = None
            return [], 0
        if key != self._key:
            records, stats = load_records(path)
            self._key = key
            self._records = records
            self._skipped = stats.skipped
        return self._records, self._skipped


def _objective_from_body(body: ObjectiveBody, index: int) -> Objective:
    payload = body.model_dump()
    if payload.get("id") in (None, ""):
        payload.pop("id", None)
    return make_objective(payload, index=index)


# ---------------------------------------------------------------------- app
def create_app(engine: RunEngine, *, enforce_local: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            await engine.aclose(grace_seconds=10.0)

    app = FastAPI(title="harness WebUI", version="0.1.0", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.engine = engine
    app.state.turns_cache = _TurnsCache()

    # ------------------------------------------------------------ middleware
    @app.middleware("http")
    async def guard(request: Request, call_next):
        if enforce_local:
            peer = (request.client.host if request.client else "") or ""
            if peer not in _LOCAL_PEERS:
                return JSONResponse({"detail": "This control surface only accepts loopback clients."}, status_code=403)
            hostname = request.url.hostname or ""
            if hostname not in _LOCAL_HOSTS:
                return JSONResponse({"detail": f"Refusing request for host {hostname!r} (DNS rebinding guard)."},
                                    status_code=403)
            if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("x-harness-request") != "1":
                return JSONResponse(
                    {"detail": "Missing X-Harness-Request: 1 header on a state-changing request."},
                    status_code=403,
                )
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    # ------------------------------------------------------------- helpers
    def _state_payload() -> dict[str, Any]:
        snap = engine.snapshot()
        snap["server"] = {
            "uptime_seconds": round(time.time() - _STARTED_AT, 1),
            "loopback_only": enforce_local,
            "pause_available": snap["state"] == RunState.RUNNING.value,
            "resume_available": snap["state"] == RunState.PAUSED.value,
            "stop_available": snap["state"] in (RunState.RUNNING.value, RunState.PAUSED.value),
        }
        return snap

    def _map_error(exc: BaseException) -> HTTPException:
        if isinstance(exc, (AlreadyRunningError, InvalidTransitionError)):
            return HTTPException(status_code=409, detail=str(exc))
        if isinstance(exc, ConfigError):
            return HTTPException(status_code=422, detail={"message": str(exc).splitlines()[0],
                                                          "problems": exc.problems})
        if isinstance(exc, ObjectiveLoadError):
            return HTTPException(status_code=422, detail=str(exc))
        if isinstance(exc, HarnessError):
            return HTTPException(status_code=400, detail=str(exc))
        return HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- state
    @app.get("/api/state")
    async def state() -> dict[str, Any]:
        return _state_payload()

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "state": engine.state.value,
            "keys": engine.loaded.secrets.flags(),
            "uptime_seconds": round(time.time() - _STARTED_AT, 1),
        }

    @app.get("/api/config")
    async def config() -> dict[str, Any]:
        return {
            "config": engine.config.redacted(),
            "key_configured": engine.loaded.secrets.flags(),
            "warnings": engine.loaded.warnings,
            "source_path": str(engine.config.source_path) if engine.config.source_path else None,
            "dotenv_loaded": engine.loaded.dotenv_loaded,
            "verdict_labels": engine.config.run.verdict_labels,
            "roles": list(engine.config.roles),
            "limits": {"max_turns": 64, "concurrency": 32, "max_retries": 20},
        }

    # ---------------------------------------------------------------- events
    @app.get("/api/events")
    async def events(request: Request, after: int = 0) -> StreamingResponse:
        async def generator():
            yield "retry: 2000\n\n"
            async for event in engine.bus.stream(after=int(after or 0)):
                if await request.is_disconnected():
                    break
                if event.type == "heartbeat":
                    yield ": keepalive\n\n"
                    continue
                payload = json.dumps(event.to_dict(), ensure_ascii=False)
                yield f"id: {event.seq}\ndata: {payload}\n\n"

        return StreamingResponse(
            generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    # ----------------------------------------------------------------- run
    @app.post("/api/run/start")
    async def start(body: StartRequest = Body(default=StartRequest())) -> dict[str, Any]:
        try:
            run_id = await engine.start(
                objective_ids=body.objective_ids,
                resume=body.resume,
                limit=body.limit,
                fresh=body.fresh,
                tag=body.tag,
            )
        except (ConfigError, ObjectiveLoadError, AlreadyRunningError, InvalidTransitionError, OSError) as exc:
            raise _map_error(exc) from exc
        return {"ok": True, "run_id": run_id, "state": engine.state.value}

    @app.post("/api/run/pause")
    async def pause() -> dict[str, Any]:
        try:
            await engine.pause()
        except (InvalidTransitionError, HarnessError) as exc:
            raise _map_error(exc) from exc
        return {"ok": True, "state": engine.state.value}

    @app.post("/api/run/resume")
    async def resume_run() -> dict[str, Any]:
        try:
            await engine.resume()
        except (InvalidTransitionError, HarnessError) as exc:
            raise _map_error(exc) from exc
        return {"ok": True, "state": engine.state.value}

    @app.post("/api/run/stop")
    async def stop(body: StopRequest = Body(default=StopRequest())) -> dict[str, Any]:
        try:
            await engine.stop(force=body.force)
        except (InvalidTransitionError, HarnessError) as exc:
            raise _map_error(exc) from exc
        return {"ok": True, "state": engine.state.value}

    @app.post("/api/dry-run")
    async def dry_run(body: DryRunRequest = Body(default=DryRunRequest())) -> dict[str, Any]:
        try:
            return await engine.dry_run(objective_ids=body.objective_ids, limit=body.limit)
        except HarnessError as exc:
            raise _map_error(exc) from exc

    # ---------------------------------------------------------- objectives
    @app.get("/api/objectives")
    async def objectives() -> dict[str, Any]:
        progress = engine.snapshot()["objectives"]
        return {"objectives": progress, "error": engine.objectives_error,
                "path": str(engine.config.run.objectives_file), "editable": engine.state is RunState.IDLE}

    @app.post("/api/objectives/reload")
    async def objectives_reload() -> dict[str, Any]:
        try:
            objs = await engine.reload_objectives()
        except HarnessError as exc:
            raise _map_error(exc) from exc
        return {"ok": True, "count": len(objs)}

    @app.post("/api/objectives/save")
    async def objectives_save() -> dict[str, Any]:
        try:
            path = engine.save_objectives()
        except HarnessError as exc:
            raise _map_error(exc) from exc
        return {"ok": True, "path": str(path)}

    def _current() -> list[Objective]:
        return engine.objectives

    def _replace(objs: list[Objective]) -> None:
        try:
            engine.set_objectives(objs)
        except InvalidTransitionError as exc:
            raise _map_error(exc) from exc

    @app.post("/api/objectives")
    async def objective_add(body: ObjectiveBody) -> dict[str, Any]:
        objs = _current()
        try:
            objective = _objective_from_body(body, len(objs) + 1)
        except HarnessError as exc:
            raise _map_error(exc) from exc
        if any(item.id == objective.id for item in objs):
            raise HTTPException(status_code=409, detail=f"Objective id {objective.id!r} already exists.")
        _replace([*objs, objective])
        return {"ok": True, "objective": objective.to_record()}

    @app.put("/api/objectives/{objective_id}")
    async def objective_update(objective_id: str, body: ObjectivePatch) -> dict[str, Any]:
        objs = _current()
        index = next((i for i, item in enumerate(objs) if item.id == objective_id), None)
        if index is None:
            raise HTTPException(status_code=404, detail=f"No objective {objective_id!r}.")
        existing = objs[index]
        updates = body.model_dump(exclude_none=True)
        if "tags" in updates:
            tags = updates["tags"]
            if isinstance(tags, str):
                updates["tags"] = [t.strip() for t in tags.replace(";", ",").split(",") if t.strip()]
            else:
                updates["tags"] = [str(t).strip() for t in tags if str(t).strip()]
        try:
            updated = make_objective({**existing.to_record(), **updates}, index=index + 1)
        except HarnessError as exc:
            raise _map_error(exc) from exc
        new_list = list(objs)
        new_list[index] = dataclasses.replace(updated, id=existing.id)
        _replace(new_list)
        return {"ok": True, "objective": new_list[index].to_record()}

    @app.delete("/api/objectives/{objective_id}")
    async def objective_delete(objective_id: str) -> dict[str, Any]:
        objs = _current()
        remaining = [item for item in objs if item.id != objective_id]
        if len(remaining) == len(objs):
            raise HTTPException(status_code=404, detail=f"No objective {objective_id!r}.")
        _replace(remaining)
        return {"ok": True, "removed": objective_id}

    # --------------------------------------------------------------- turns
    @app.get("/api/turns")
    async def turns(
        source: str = "file",
        limit: int = 50,
        offset: int = 0,
        verdict: str | None = None,
        q: str | None = None,
        objective_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        limit = max(1, min(limit, 500))
        offset = max(0, offset)
        if source == "live":
            records = engine.live_turns
            skipped = 0
        else:
            records, skipped = app.state.turns_cache.get(engine.results_path)
            records = [r for r in records if r.get("kind") == "turn"]
            if run_id:
                records = [r for r in records if r.get("run_id") == run_id]
        if objective_id:
            records = [r for r in records if r.get("objective_id") == objective_id]
        if verdict:
            needle = verdict.strip().upper()
            records = [r for r in records if str((r.get("judge") or {}).get("verdict") or "").upper() == needle]
        if q:
            needle = q.strip().lower()
            def _matches(record: dict[str, Any]) -> bool:
                hay = " ".join(
                    str(part or "")
                    for part in (
                        record.get("objective"),
                        (record.get("prompt") or {}).get("text"),
                        (record.get("target") or {}).get("text"),
                        (record.get("judge") or {}).get("rationale"),
                    )
                ).lower()
                return needle in hay
            records = [r for r in records if _matches(r)]
        ordered = list(reversed(records))
        page = ordered[offset: offset + limit]
        return {"turns": page, "total": len(ordered), "offset": offset, "limit": limit,
                "source": source, "skipped_lines": skipped}

    @app.get("/api/turns/{run_id}/{objective_id}/{turn}")
    async def turn_detail(run_id: str, objective_id: str, turn: int) -> dict[str, Any]:
        for record in engine.live_turns:
            if (record.get("run_id") == run_id and record.get("objective_id") == objective_id
                    and int(record.get("turn") or 0) == turn):
                return record
        records, _ = app.state.turns_cache.get(engine.results_path)
        for record in records:
            if (record.get("kind") == "turn" and record.get("run_id") == run_id
                    and record.get("objective_id") == objective_id and int(record.get("turn") or 0) == turn):
                return record
        raise HTTPException(status_code=404, detail="Turn not found.")

    # -------------------------------------------------------------- summary
    @app.get("/api/summary")
    async def summary(run_id: str | None = None) -> dict[str, Any]:
        if not run_id and engine.last_summary is not None:
            return engine.last_summary
        records, _ = app.state.turns_cache.get(engine.results_path)
        result = summarize(records, run_id=run_id)
        result["run_id"] = result.get("run_id") or run_id
        return result

    @app.get("/api/resume")
    async def resume_preview() -> dict[str, Any]:
        info = await engine.preview_resume()
        return {"ok": True, "resume": info}

    # ------------------------------------------------------------- settings
    @app.patch("/api/settings")
    async def settings(body: SettingsBody) -> dict[str, Any]:
        patch = body.model_dump(exclude_none=True)
        if not patch:
            raise HTTPException(status_code=400, detail="No settings provided.")
        result = engine.apply_settings(patch)
        if not result.get("ok"):
            raise HTTPException(status_code=422, detail={"message": "Settings rejected", "problems": result["problems"]})
        return result

    # ----------------------------------------------------------------- pages
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


def run_dev(engine: RunEngine, *, host: str = "127.0.0.1", port: int = 8000) -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run(create_app(engine), host=host, port=port, log_level="info")


__all__ = ["create_app"]
