"""deploy/static_site.py: putting the static demo together from saved reports (nothing is scouted)."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "deploy" / "static_site.py"
spec = importlib.util.spec_from_file_location("static_site", SCRIPT)
assert spec is not None and spec.loader is not None
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


def save_reports(folder: Path, names: list[str]) -> None:
    folder.mkdir()
    index = {}
    for name in names:
        (folder / site.report_file(name)).write_text(json.dumps({"username": name}), encoding="utf-8")
        index[name] = {"file": site.report_file(name), "scouted": "2026-11-26"}
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")


def demo_settings(page: str) -> dict:
    start = page.index("window.CHESSSCOUT_DEMO = ") + len("window.CHESSSCOUT_DEMO = ")
    return json.loads(page[start:page.index(";</script>", start)])


def test_the_site_has_the_page_its_files_and_each_report(tmp_path):
    reports = tmp_path / "reports"
    save_reports(reports, ["DrNykterstein", "Fins"])
    out = tmp_path / "site"
    assert site.build(out, reports) == ["DrNykterstein", "Fins"]
    assert (out / "static" / "app.js").exists() and (out / "static" / "style.css").exists()
    assert json.loads((out / "reports" / "drnykterstein.json").read_text(encoding="utf-8")) == {"username": "DrNykterstein"}
    assert (out / ".nojekyll").exists()
    # The write-up sits next to the Home page, where its links (./, static/) expect it.
    assert (out / "research.html").read_text(encoding="utf-8") == (site.STATIC / "research.html").read_text(encoding="utf-8")
    page = (out / "index.html").read_text(encoding="utf-8")
    # The settings come before app.js, which reads them as it starts.
    assert page.index("window.CHESSSCOUT_DEMO") < page.index('src="static/app.js"')
    assert demo_settings(page) == {"players": [
        {"username": "DrNykterstein", "file": "reports/drnykterstein.json", "scouted": "2026-11-26"},
        {"username": "Fins", "file": "reports/fins.json", "scouted": "2026-11-26"}]}


def test_nothing_in_the_data_can_close_the_script_early(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "x.json").write_text("{}", encoding="utf-8")
    (reports / "index.json").write_text(json.dumps({"</script><b>x": {"file": "x.json", "scouted": "2026-11-26"}}),
                                        encoding="utf-8")
    out = tmp_path / "site"
    site.build(out, reports)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "</script><b>" not in page
    assert demo_settings(page)["players"][0]["username"] == "</script><b>x"


def test_a_rebuild_replaces_the_old_site(tmp_path):
    reports = tmp_path / "reports"
    save_reports(reports, ["Fins"])
    out = tmp_path / "site"
    (out / "reports").mkdir(parents=True)
    (out / "reports" / "old.json").write_text("{}", encoding="utf-8")
    site.build(out, reports)
    assert not (out / "reports" / "old.json").exists()


def test_building_with_no_reports_says_so(tmp_path):
    (tmp_path / "reports").mkdir()
    with pytest.raises(SystemExit, match="No reports"):
        site.build(tmp_path / "site", tmp_path / "reports")


def test_the_committed_reports_build(tmp_path):
    if not site.INDEX.exists():
        pytest.skip("No reports have been made yet.")
    players = site.build(tmp_path / "site")
    assert players
    for player in players:
        report = json.loads((tmp_path / "site" / "reports" / site.report_file(player)).read_text(encoding="utf-8"))
        assert report["username"] == player
        assert {"white", "black", "games"} <= set(report)
