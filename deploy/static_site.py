"""
Build the static demo: the web page with reports made ahead of time, for a host with no
Python, such as GitHub Pages. It never goes to sleep or runs out of capacity, but it can only
show the players it was built with.

    python deploy/static_site.py scout DrNykterstein penguingim1   # make or refresh their reports
    python deploy/static_site.py scout --max-games 1000 Fins         # on more of their games
    python deploy/static_site.py build --out _site                 # put the site together

`scout` runs `chessscout scout` on each player, so it needs the `ml` extra, and Stockfish to
evaluate positions, and takes a few minutes each. It saves the reports in demo/reports/, with the date each was made in
demo/reports/index.json; they're committed, so the site can be built anywhere. `build` needs
only Python: it copies the pages from src/chessscout/interfaces/web/static/, the reports next to
them, and tells the Home page which players it has. The "Static demo" workflow runs it on every push
to main and publishes the result to GitHub Pages.
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "src" / "chessscout" / "interfaces" / "web" / "static"
REPORTS = ROOT / "demo" / "reports"
INDEX_NAME = "index.json"  # in the reports folder: each player's report file, and when it was made
INDEX = REPORTS / INDEX_NAME
# The page loads app.js after this, so the demo's settings are in place when it runs.
SCRIPT_TAG = '<script src="static/app.js" defer></script>'


def report_file(username: str) -> str:
    return f"{username.lower()}.json"


def read_index(reports: Path = REPORTS) -> dict[str, dict[str, str]]:
    """Return what the index says about each player's report, by username."""
    index = reports / INDEX_NAME
    return json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}


def scout(usernames: list[str], reports: Path = REPORTS, max_games: Optional[int] = None) -> int:
    """Make a report on each player with `chessscout scout`, and record it. Return the exit status."""
    reports.mkdir(parents=True, exist_ok=True)
    index = read_index(reports)
    for username in usernames:
        out = reports / report_file(username)
        print(f"Scouting {username}...", flush=True)
        more = ["--max-games", str(max_games)] if max_games else []
        done = subprocess.run([sys.executable, "-m", "chessscout", "scout", username, "--out", str(out), *more],
                              stdout=subprocess.DEVNULL)
        if done.returncode != 0:
            print(f"Scouting {username} failed; its report was left as it was.", file=sys.stderr)
            return done.returncode
        # The report spells the name as Lichess does, which may differ from what was typed.
        name = json.loads(out.read_text(encoding="utf-8"))["username"]
        index = {key: value for key, value in index.items() if key.lower() != name.lower()}
        index[name] = {"file": report_file(name), "scouted": datetime.date.today().isoformat()}
        (reports / INDEX_NAME).write_text(json.dumps(dict(sorted(index.items(), key=lambda kv: kv[0].lower())),
                                                       indent=2) + "\n", encoding="utf-8")
    return 0


def build(out: Path, reports: Path = REPORTS, static: Path = STATIC) -> list[str]:
    """Put the static site together in out, replacing what was there. Return its players."""
    index = read_index(reports)
    if not index:
        raise SystemExit(f"No reports in {reports}: make some with `scout` first.")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(static, out / "static")
    (out / "reports").mkdir()
    players = []
    for username, entry in index.items():
        shutil.copy2(reports / entry["file"], out / "reports" / entry["file"])
        players.append({"username": username, "file": f"reports/{entry['file']}", "scouted": entry["scouted"]})
    page = (static / "index.html").read_text(encoding="utf-8")
    if SCRIPT_TAG not in page:
        raise SystemExit(f"The page no longer loads app.js as {SCRIPT_TAG}; update static_site.py.")
    # "</" is escaped, so nothing in the data can end the script element early.
    settings = json.dumps({"players": players}).replace("</", "<\\/")
    page = page.replace(SCRIPT_TAG, f"<script>window.CHESSSCOUT_DEMO = {settings};</script>\n  {SCRIPT_TAG}")
    (out / "index.html").write_text(page, encoding="utf-8")
    # The other pages (the write-up) need no settings: they're copied next to it as they are.
    for other in sorted(static.glob("*.html")):
        if other.name != "index.html":
            shutil.copy2(other, out / other.name)
    # GitHub Pages would otherwise run the site through Jekyll.
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return [player["username"] for player in players]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Build the static ChessScout demo.")
    commands = parser.add_subparsers(dest="command", required=True)
    scouting = commands.add_parser("scout", help="Make or refresh the reports on some players")
    scouting.add_argument("usernames", nargs="+", help="Lichess usernames")
    scouting.add_argument("--max-games", type=int, help="How many of their recent games to use (default: as scout)")
    building = commands.add_parser("build", help="Put the site together")
    building.add_argument("--out", default="_site", help="Where to put it (default: %(default)s); replaced")
    args = parser.parse_args(argv)
    if args.command == "scout":
        return scout(args.usernames, max_games=args.max_games)
    players = build(Path(args.out))
    print(f"Built the static demo in {args.out}, with {len(players)} players: {', '.join(players)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
