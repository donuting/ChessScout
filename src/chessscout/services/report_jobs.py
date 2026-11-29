"""
Building scouting reports in the background, one at a time, and keeping them for a while.

A report takes about a minute (downloading the player's games, then fine-tuning the network on
them), far too long to hold a web request open. So a request queues a job and returns at once,
and the caller asks again until the job is done. One worker thread builds the reports in turn:
fine-tuning keeps the CPU busy, so two at once would each take twice as long, and Lichess asks
clients to make one request at a time.

A finished report is kept for keep_for seconds, and asking for the same player and speeds again
in that time returns it rather than building a new one. A job that failed is kept so the caller
can see why, and asking again tries once more.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

from chessscout.domain.errors import GameSourceError
# SPEED_NAMES, the speeds Lichess knows, is also the order they are kept in a job's key.
from chessscout.services.games import DEFAULT_MAX_GAMES, SPEED_NAMES, valid_username
from chessscout.services.scouting import DEFAULT_SPEEDS, ScoutingReport, scout

QUEUED, DONE, FAILED = "queued", "done", "failed"  # with the scout's stages between: download, fine-tune, evaluate, report

KEEP_FOR = 6 * 3600  # how long a finished report is kept, in seconds
MAX_QUEUED = 20  # how many reports may wait at once

# Builds a report: (username, speeds, on_stage) -> report.
Scout = Callable[[str, str, Callable[[str], None]], ScoutingReport]


class QueueFull(Exception):
    """Too many reports are waiting; ask again later."""


@dataclass
class Job:
    """
    One report asked for. state is QUEUED, then each stage of scouting.scout as it starts
    ("download", "fine-tune", "evaluate" with an engine, "report"), then DONE or FAILED. Times are from the clock given
    to ReportJobs, in seconds.
    """
    username: str
    speeds: str
    state: str
    asked_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    report: Optional[ScoutingReport] = None
    error: Optional[str] = None

    @property
    def key(self) -> tuple[str, str]:
        return job_key(self.username, self.speeds)


def job_key(username: str, speeds: str) -> tuple[str, str]:
    """
    Lichess usernames ignore case, so a job is found by the name in lower case.

    >>> job_key("DrNykterstein", "blitz")
    ('drnykterstein', 'blitz')
    """
    return username.lower(), speeds


def normal_speeds(speeds: Optional[str]) -> str:
    """
    Return speeds in a fixed order, so the same set always finds the same job. None or empty
    gives the default. Raise ValueError for a speed Lichess doesn't know.

    >>> normal_speeds("rapid,blitz")
    'blitz,rapid'
    >>> normal_speeds(None) == DEFAULT_SPEEDS
    True
    """
    if not speeds:
        return DEFAULT_SPEEDS
    asked = {speed.strip() for speed in speeds.split(",") if speed.strip()}
    unknown = asked - set(SPEED_NAMES)
    if unknown or not asked:
        named = ", ".join(sorted(unknown)) if unknown else repr(speeds)
        raise ValueError(f"Unknown speed: {named}. Choose from {', '.join(SPEED_NAMES)}.")
    return ",".join(speed for speed in SPEED_NAMES if speed in asked)


class ReportJobs:
    """
    The queue of reports, and the reports kept. Safe to use from several threads.

    - scout: builds one report
    - keep_for: how long a finished report is kept, in seconds
    - max_queued: how many jobs may wait at once; request raises QueueFull beyond that
    """

    def __init__(self, scout: Scout, keep_for: float = KEEP_FOR, max_queued: int = MAX_QUEUED,
                 clock: Callable[[], float] = time.time) -> None:
        self._scout = scout
        self._keep_for = keep_for
        self._max_queued = max_queued
        self._clock = clock
        self._jobs: dict[tuple[str, str], Job] = {}
        self._queue: deque[Job] = deque()
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._stopping = False
        self._worker: Optional[threading.Thread] = None

    def request(self, username: str, speeds: Optional[str] = None) -> Job:
        """
        Return the job for username at speeds: the one already queued, running or finished
        within keep_for, or a new one, queued. Raise ValueError for a name that can't be a
        Lichess username or an unknown speed, and QueueFull if too many are waiting.
        """
        if not valid_username(username):
            raise ValueError(f"Not a valid Lichess username: {username!r}")
        speeds = normal_speeds(speeds)
        with self._lock:
            self._forget_old()
            job = self._jobs.get(job_key(username, speeds))
            if job is not None and job.state != FAILED:
                return job
            if len(self._queue) >= self._max_queued:
                raise QueueFull(f"{len(self._queue)} reports are waiting already. Try again in a few minutes.")
            job = Job(username, speeds, QUEUED, self._clock())
            self._jobs[job.key] = job
            self._queue.append(job)
            self._wake.notify()
            return job

    def get(self, username: str, speeds: Optional[str] = None) -> Optional[Job]:
        """Return the job for username at speeds, if one was asked for and is still kept."""
        speeds = normal_speeds(speeds)
        with self._lock:
            self._forget_old()
            return self._jobs.get(job_key(username, speeds))

    def place(self, job: Job) -> Optional[int]:
        """Return the job's place in the queue, 1 for next; None if it isn't waiting."""
        with self._lock:
            for i, waiting in enumerate(self._queue):
                if waiting is job:
                    return i + 1
        return None

    def waiting(self) -> int:
        """Return how many jobs are waiting to start."""
        with self._lock:
            return len(self._queue)

    def run_next(self) -> bool:
        """Build the next report in the queue, here and now. Return False if none was waiting."""
        with self._lock:
            if not self._queue:
                return False
            job = self._queue.popleft()
            job.started_at = self._clock()
        self._build(job)
        return True

    def start(self) -> None:
        """Start the worker thread, which builds reports as they are asked for."""
        with self._lock:
            if self._worker is not None:
                return
            self._stopping = False
            self._worker = threading.Thread(target=self._work, name="report-jobs", daemon=True)
            self._worker.start()

    def stop(self, timeout: Optional[float] = None) -> None:
        """Stop the worker thread, after the report it is building, if any."""
        with self._lock:
            self._stopping = True
            self._wake.notify_all()
            worker, self._worker = self._worker, None
        if worker is not None:
            worker.join(timeout)

    def _work(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._stopping:
                    self._wake.wait()
                if self._stopping:
                    return
            self.run_next()

    def _build(self, job: Job) -> None:
        def on_stage(stage: str) -> None:
            with self._lock:
                job.state = stage

        try:
            report = self._scout(job.username, job.speeds, on_stage)
        except (ValueError, GameSourceError) as error:
            self._finish(job, error=str(error))
        except Exception as error:  # noqa: BLE001 - a failed report must not stop the worker
            self._finish(job, error=f"Building the report failed: {type(error).__name__}: {error}")
        else:
            self._finish(job, report=report)

    def _finish(self, job: Job, report: Optional[ScoutingReport] = None, error: Optional[str] = None) -> None:
        with self._lock:
            job.report, job.error = report, error
            job.state = DONE if report is not None else FAILED
            job.finished_at = self._clock()

    def _forget_old(self) -> None:
        """Drop finished jobs older than keep_for. Call with the lock held."""
        now = self._clock()
        for key, job in list(self._jobs.items()):
            if job.finished_at is not None and now - job.finished_at > self._keep_for:
                del self._jobs[key]


def scouting_jobs(network_path: str, max_games: int = DEFAULT_MAX_GAMES, keep_for: float = KEEP_FOR,
                  max_queued: int = MAX_QUEUED, engine_path: Optional[str] = None, use_engine: bool = True) -> ReportJobs:
    """
    Return a queue that builds real reports: max_games of the player's games, the network
    saved at network_path fine-tuned on them, and their positions after the opening evaluated
    by the engine at engine_path, or one found, unless use_engine is False (see scouting.scout).
    """
    def build(username: str, speeds: str, on_stage: Callable[[str], None]) -> ScoutingReport:
        return scout(username, network_path, max_games, speeds, on_stage=on_stage, engine_path=engine_path,
                     use_engine=use_engine)

    return ReportJobs(build, keep_for, max_queued)


__all__ = ["DONE", "FAILED", "KEEP_FOR", "MAX_QUEUED", "Job", "QUEUED", "QueueFull", "ReportJobs", "SPEED_NAMES", "job_key", "normal_speeds", "scouting_jobs"]
