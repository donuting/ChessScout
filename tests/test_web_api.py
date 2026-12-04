"""interfaces.web.api: the scouting API, with a stand-in for building reports. Skipped without FastAPI."""
import importlib.util
import re
import threading

import pytest

pytest.importorskip("fastapi")
if not (importlib.util.find_spec("httpx2") or importlib.util.find_spec("httpx")):
    pytest.skip("the test client needs httpx2 (or httpx)", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from chessscout.domain.errors import GameSourceError  # noqa: E402
from chessscout.interfaces.cli import app as cli  # noqa: E402
from chessscout.interfaces.web.api import create_app  # noqa: E402
from chessscout.services.report_jobs import ReportJobs  # noqa: E402

from tests.test_report_jobs import FakeScout  # noqa: E402


@pytest.fixture
def setup():
    scout = FakeScout()
    jobs = ReportJobs(scout, max_queued=2)
    return TestClient(create_app(jobs, run_worker=False)), jobs, scout


def test_health(setup):
    client, jobs, _ = setup
    jobs.request("alice")
    assert client.get("/api/health").json() == {"status": "ok", "waiting": 1}
    assert client.get("/docs").status_code == 200  # FastAPI's generated documentation
    assert "/api/reports/{username}" in client.get("/openapi.json").json()["paths"]


def test_the_page_is_served(setup):
    client, _, _ = setup
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert '<script src="static/app.js" defer></script>' in page.text
    script = client.get("/static/app.js")
    assert script.status_code == 200 and "/api/reports/" in script.text
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/missing.js").status_code == 404


def test_the_research_page_is_served_and_links_back(setup):
    client, _, _ = setup
    page = client.get("/research.html")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert 'href="static/style.css"' in page.text and 'href="./"' in page.text
    # Every link to a section of the write-up has its section.
    for anchor in re.findall(r'href="#([^"]+)"', page.text):
        assert f'id="{anchor}"' in page.text, anchor
    assert 'href="research.html"' in client.get("/").text


def test_the_report_gives_the_page_each_position(setup):
    client, jobs, _ = setup
    client.post("/api/reports/alice")
    jobs.run_next()
    first = client.get("/api/reports/alice").json()["report"]["white"]["moves"][0]
    assert len(first["uci"]) == 4 and first["fen"].count("/") == 7


def test_ask_wait_and_get_a_report(setup):
    client, jobs, scout = setup
    asked = client.post("/api/reports/Alice?speeds=rapid,blitz")
    assert asked.status_code == 202
    status = asked.json()
    assert (status["username"], status["speeds"], status["state"], status["place"]) == ("Alice", "blitz,rapid",
                                                                                       "queued", 1)
    assert status["report"] is None and status["asked_at"].endswith("+00:00")
    assert client.get("/api/reports/alice?speeds=blitz,rapid").json()["state"] == "queued"
    jobs.run_next()
    done = client.get("/api/reports/alice?speeds=blitz,rapid")
    assert done.status_code == 200
    body = done.json()
    assert body["state"] == "done" and body["place"] is None and body["error"] is None
    report = body["report"]
    assert report["username"] == "Alice" and report["white"]["games"] == 3
    assert report["white"]["moves"][0]["games"] in (0, 3)
    again = client.post("/api/reports/alice?speeds=blitz,rapid")
    assert again.status_code == 200 and again.json()["state"] == "done"
    assert len(scout.asked) == 1


def test_a_failed_report_says_why(setup):
    client, jobs, scout = setup
    scout.fail = GameSourceError("Lichess couldn't find that tournament or user (HTTP 404).")
    client.post("/api/reports/nobody")
    jobs.run_next()
    body = client.get("/api/reports/nobody").json()
    assert body["state"] == "failed" and "HTTP 404" in body["error"]


def test_bad_requests(setup):
    client, _, _ = setup
    assert client.post("/api/reports/x").status_code == 400  # too short for a Lichess name
    bad_speed = client.post("/api/reports/alice?speeds=hyper")
    assert bad_speed.status_code == 400 and "Unknown speed" in bad_speed.json()["detail"]
    assert client.get("/api/reports/alice?speeds=hyper").status_code == 400
    missing = client.get("/api/reports/alice")
    assert missing.status_code == 404 and "POST to this address" in missing.json()["detail"]


def test_a_full_queue_asks_to_come_back(setup):
    client, _, _ = setup
    client.post("/api/reports/alice")
    client.post("/api/reports/bob")
    full = client.post("/api/reports/carol")
    assert full.status_code == 503 and full.headers["retry-after"] == "120"


def test_the_worker_runs_with_the_app():
    built = threading.Event()
    scout = FakeScout()

    def build(username, speeds, on_stage):
        report = scout(username, speeds, on_stage)
        built.set()
        return report

    jobs = ReportJobs(build)
    with TestClient(create_app(jobs)) as client:
        client.post("/api/reports/alice")
        assert built.wait(timeout=10)
        for _ in range(1000):
            if client.get("/api/reports/alice").json()["state"] == "done":
                break
            threading.Event().wait(0.01)
        assert client.get("/api/reports/alice").json()["state"] == "done"


def test_serve_needs_a_network(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["serve", "--network", str(tmp_path / "missing.pt")])
    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert "No network at" in err or "needs the ml and web extras" in err
