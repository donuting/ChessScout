"""services.report_jobs: the queue of scouting reports, with a stand-in for building them."""
import threading
from typing import Optional

import pytest

from chessscout.domain.errors import GameSourceError
from chessscout.domain.game import Game, Result
from chessscout.models.baselines import UniformPredictor
from chessscout.services.report_jobs import DONE, FAILED, QUEUED, QueueFull, ReportJobs, normal_speeds
from chessscout.services.scouting import DEFAULT_SPEEDS, build_report


def a_report(username):
    games = [Game(moves=("e4", "e5"), white=username, black="bob", result=Result.WHITE, white_rating=1500,
                  black_rating=1500)] * 3
    return build_report(username, games, UniformPredictor())


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


class FakeScout:
    """Builds a report at once, going through the stages, and remembers what it was asked."""

    def __init__(self, fail=None):
        self.asked = []
        self.fail = fail
        self.seen_states = []
        self.jobs: Optional[ReportJobs] = None

    def __call__(self, username, speeds, on_stage):
        self.asked.append((username, speeds))
        for stage in ("download", "fine-tune", "report"):
            on_stage(stage)
            if self.jobs is not None:
                job = self.jobs.get(username, speeds)
                self.seen_states.append(job.state if job else None)
        if self.fail is not None:
            raise self.fail
        return a_report(username)


def test_speeds_are_put_in_a_fixed_order():
    assert normal_speeds("rapid, blitz") == "blitz,rapid"
    assert normal_speeds("") == DEFAULT_SPEEDS
    with pytest.raises(ValueError, match="Unknown speed: hyper"):
        normal_speeds("blitz,hyper")


def test_a_request_is_queued_and_built_through_each_stage():
    scout = FakeScout()
    jobs = ReportJobs(scout)
    scout.jobs = jobs
    job = jobs.request("Alice", "blitz")
    assert (job.state, jobs.place(job), jobs.waiting()) == (QUEUED, 1, 1)
    assert jobs.request("ALICE", "blitz") is job  # names ignore case, and it's already queued
    assert jobs.get("alice", "blitz") is job and jobs.get("alice", "rapid") is None
    assert jobs.run_next() is True
    assert scout.asked == [("Alice", "blitz")]
    assert scout.seen_states == ["download", "fine-tune", "report"]
    assert job.state == DONE and job.report is not None and job.report.username == "Alice"
    assert job.started_at is not None and job.finished_at is not None
    assert jobs.place(job) is None and jobs.run_next() is False
    assert jobs.request("alice", "blitz") is job  # finished recently: kept, not built again
    assert len(scout.asked) == 1


def test_jobs_wait_their_turn():
    jobs = ReportJobs(FakeScout())
    first, second = jobs.request("alice"), jobs.request("bob")
    assert (jobs.place(first), jobs.place(second)) == (1, 2)
    jobs.run_next()
    assert jobs.place(second) == 1 and first.state == DONE and second.state == QUEUED


@pytest.mark.parametrize("error, message", [(GameSourceError("Lichess couldn't find that user (HTTP 404)."),
                                             "Lichess couldn't find that user (HTTP 404)."),
                                            (RuntimeError("out of memory"),
                                             "Building the report failed: RuntimeError: out of memory")])
def test_a_failure_is_kept_and_asking_again_tries_again(error, message):
    scout = FakeScout(fail=error)
    jobs = ReportJobs(scout)
    job = jobs.request("alice")
    jobs.run_next()
    assert (job.state, job.error, job.report) == (FAILED, message, None)
    assert jobs.get("alice") is job
    again = jobs.request("alice")
    assert again is not job and again.state == QUEUED


def test_reports_are_dropped_after_keep_for():
    clock = Clock()
    jobs = ReportJobs(FakeScout(), keep_for=60, clock=clock)
    job = jobs.request("alice")
    jobs.run_next()
    clock.now += 59
    assert jobs.get("alice") is job
    clock.now += 2
    assert jobs.get("alice") is None
    assert jobs.request("alice") is not job


def test_a_full_queue_says_so_and_bad_names_are_refused():
    jobs = ReportJobs(FakeScout(), max_queued=2)
    jobs.request("alice")
    jobs.request("bob")
    assert jobs.request("alice") is not None  # already queued: no new place needed
    with pytest.raises(QueueFull, match="2 reports are waiting"):
        jobs.request("carol")
    with pytest.raises(ValueError, match="Not a valid Lichess username"):
        jobs.request("not a name")
    with pytest.raises(ValueError, match="Unknown speed"):
        jobs.request("dave", "hyper")


def test_the_worker_thread_builds_reports_as_they_come():
    built = threading.Event()

    def scout(username, speeds, on_stage):
        report = a_report(username)
        built.set()
        return report

    jobs = ReportJobs(scout)
    jobs.start()
    try:
        job = jobs.request("alice")
        assert built.wait(timeout=10)
        for _ in range(1000):
            if job.state == DONE:
                break
            threading.Event().wait(0.01)
        assert job.state == DONE
    finally:
        jobs.stop(timeout=5)
    jobs.request("bob")
    assert jobs.waiting() == 1  # stopped: nothing picks it up
