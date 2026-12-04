"""
The scouting API, with FastAPI.

Building a report takes about a minute, so asking for one and getting it are separate:

- POST /api/reports/{username}: ask for a report. It is queued, unless one for the same player
  and speeds is already queued, being built, or finished recently. Answers 202 while it isn't
  ready, and 200 with the report once it is.
- GET /api/reports/{username}: how the report is coming along: its state, its place in the
  queue, and the report itself when done. 404 if it was never asked for (or has been dropped).
- GET /api/health: whether the server is up, and how many reports are waiting.
- GET /: the page that asks for a report and shows it (static/), served from the same app so it
  needs no separate web server. GET /research.html: the write-up, with its figures.

Both report routes take ?speeds=blitz,rapid, for example; by default every speed but
correspondence. Times are in UTC, as ISO 8601.
"""
from __future__ import annotations

import dataclasses
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from chessscout.services.report_jobs import DONE, Job, QueueFull, ReportJobs

STATIC = Path(__file__).parent / "static"

# When a full queue tells callers to try again, in seconds: about two reports' time.
RETRY_AFTER = 120


def _time(seconds: Optional[float]) -> Optional[str]:
    return None if seconds is None else datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def job_status(job: Job, place: Optional[int]) -> dict[str, Any]:
    """Return what the API says about a job, as plain data."""
    return {"username": job.username, "speeds": job.speeds, "state": job.state, "place": place,
            "asked_at": _time(job.asked_at), "started_at": _time(job.started_at),
            "finished_at": _time(job.finished_at), "error": job.error,
            "report": dataclasses.asdict(job.report) if job.report is not None else None}


def create_app(jobs: ReportJobs, run_worker: bool = True) -> FastAPI:
    """
    Return the API, building reports with jobs. With run_worker, the jobs' worker thread runs
    while the app does; without, something else must call jobs.run_next (as the tests do).
    """
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if run_worker:
            jobs.start()
        try:
            yield
        finally:
            if run_worker:
                jobs.stop(timeout=5)

    app = FastAPI(title="ChessScout", summary="Scouting reports on Lichess players' openings.", lifespan=lifespan)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/research.html", include_in_schema=False)
    def research() -> FileResponse:
        return FileResponse(STATIC / "research.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "waiting": jobs.waiting()}

    @app.post("/api/reports/{username}")
    def ask_for_report(username: str, response: Response, speeds: Optional[str] = None) -> dict[str, Any]:
        try:
            job = jobs.request(username, speeds)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        except QueueFull as error:
            raise HTTPException(status_code=503, detail=str(error), headers={"Retry-After": str(RETRY_AFTER)}) from None
        response.status_code = 200 if job.state == DONE else 202
        return job_status(job, jobs.place(job))

    @app.get("/api/reports/{username}")
    def report(username: str, speeds: Optional[str] = None) -> dict[str, Any]:
        try:
            job = jobs.get(username, speeds)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        if job is None:
            raise HTTPException(status_code=404, detail=f"No report on {username} has been asked for. "
                                                        f"POST to this address to ask for one.")
        return job_status(job, jobs.place(job))

    return app


__all__ = ["create_app", "job_status"]
