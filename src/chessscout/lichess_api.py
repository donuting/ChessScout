"""
Download games from the Lichess API (https://lichess.org/api) as PGN, and read them into the
same dataframe format as local .pgn files.

Only the Python standard library is used for the network. Lichess allows unauthenticated
access to public games; a personal API token (environment variable LICHESS_TOKEN, or the token
argument) raises the rate limit but isn't required.
"""
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Mapping, Optional

import pandas as pd

from chessscout.game_reader import read_pgn, read_pgn_text

API_ROOT = "https://lichess.org/api"
USER_AGENT = "ChessOpeningAnalyzer/1.0"
DEFAULT_TIMEOUT = 60.0
DEFAULT_CACHE_DIR = "data/games"

_TOURNAMENT_ID = re.compile(r"[A-Za-z0-9]{8}")
_TOURNAMENT_URL = re.compile(r"lichess\.org/tournament/([A-Za-z0-9]{8})(?![A-Za-z0-9])")
_USERNAME = re.compile(r"[A-Za-z0-9_-]{2,30}")

# Anything with the same call shape as urllib.request.urlopen (replaced with a fake in tests)
Opener = Callable[..., Any]


class LichessError(Exception):
    """Raised with a readable message when a Lichess request can't be completed."""


def parse_tournament_id(text: str) -> str:
    """
    Return the tournament id from a bare id or a lichess.org/tournament/<id> URL.

    >>> parse_tournament_id("45UeSiXu")
    '45UeSiXu'
    >>> parse_tournament_id("https://lichess.org/tournament/45UeSiXu")
    '45UeSiXu'

    Raise ValueError if it doesn't look like a tournament.
    """
    text = text.strip()
    if _TOURNAMENT_ID.fullmatch(text):
        return text
    match = _TOURNAMENT_URL.search(text)
    if match:
        return match.group(1)
    raise ValueError(f"Not a Lichess tournament id or URL: {text!r}")


def build_url(path: str, params: Mapping[str, object]) -> str:
    """
    Return the API URL for path with the given query parameters (booleans become true/false).

    >>> build_url("/tournament/45UeSiXu/games", {"moves": True, "clocks": False})
    'https://lichess.org/api/tournament/45UeSiXu/games?moves=true&clocks=false'
    """
    query = urllib.parse.urlencode({key: str(value).lower() if isinstance(value, bool) else value
                                    for key, value in params.items()})
    return f"{API_ROOT}{path}?{query}"


def fetch_pgn(url: str, token: Optional[str] = None, opener: Opener = urllib.request.urlopen,
              timeout: float = DEFAULT_TIMEOUT) -> str:
    """
    GET url asking for PGN, and return the response text.

    Raise LichessError, with a readable reason, if Lichess can't be reached or answers with an error.
    """
    headers = {"Accept": "application/x-chess-pgn", "User-Agent": USER_AGENT}
    token = token or os.environ.get("LICHESS_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)

    try:
        with opener(request, timeout=timeout) as response:
            return response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        raise LichessError(_describe_http_error(error.code)) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise LichessError(f"Could not reach Lichess: {getattr(error, 'reason', error)}") from error


def _describe_http_error(code: int) -> str:
    """Return a message for an HTTP error status from Lichess."""
    if code == 404:
        return "Lichess couldn't find that tournament or user (HTTP 404)."
    if code == 429:
        return "Lichess is rate limiting this client (HTTP 429). Wait a minute and try again."
    if code in (401, 403):
        return f"Lichess refused the request (HTTP {code}). Check your LICHESS_TOKEN."
    return f"Lichess returned HTTP {code}."


def fetch_tournament_games(tournament: str, cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
                           refresh: bool = False, token: Optional[str] = None,
                           opener: Opener = urllib.request.urlopen) -> pd.DataFrame:
    """
    Download every game of a Lichess tournament (id or URL) and return them as a dataframe,
    all tagged with the tournament's id.

    If cache_dir is given, the PGN is saved there as lichess_tournament_<id>.pgn and reused
    on later calls instead of downloading again, unless refresh is True.
    """
    tournament_id = parse_tournament_id(tournament)
    cache_path = os.path.join(cache_dir, f"lichess_tournament_{tournament_id}.pgn") if cache_dir else None
    if cache_path and not refresh and os.path.exists(cache_path):
        return read_pgn([cache_path])

    url = build_url(f"/tournament/{tournament_id}/games",
                    {"moves": True, "tags": True, "opening": True, "clocks": False, "evals": False})
    pgn = fetch_pgn(url, token, opener)
    if cache_path:
        _write_cache(cache_path, pgn)
    return read_pgn_text(pgn, tournament=tournament_id)


def fetch_user_games(username: str, max_games: int = 500, perf_type: Optional[str] = None,
                     cache_dir: Optional[str] = DEFAULT_CACHE_DIR, refresh: bool = False,
                     token: Optional[str] = None, opener: Opener = urllib.request.urlopen) -> pd.DataFrame:
    """
    Download up to max_games of a user's most recent finished games and return them as a dataframe.

    perf_type restricts them to some speeds, e.g. "blitz" or "bullet,blitz". Games that were
    played in a tournament are tagged with it when Lichess names the tournament in their Event
    header. cache_dir and refresh work as in fetch_tournament_games.
    """
    if not _USERNAME.fullmatch(username):
        raise ValueError(f"Not a valid Lichess username: {username!r}")
    if max_games < 1:
        raise ValueError("max_games must be at least 1")

    params: dict[str, object] = {"max": max_games, "finished": True, "moves": True, "tags": True,
                                 "opening": True, "clocks": False, "evals": False}
    if perf_type:
        params["perfType"] = perf_type
    cache_path = None
    if cache_dir:
        speeds = perf_type.replace(",", "-") if perf_type else "all"
        cache_path = os.path.join(cache_dir, f"lichess_user_{username}_{speeds}_{max_games}.pgn")
        if not refresh and os.path.exists(cache_path):
            return read_pgn([cache_path])

    pgn = fetch_pgn(build_url(f"/games/user/{username}", params), token, opener)
    if cache_path:
        _write_cache(cache_path, pgn)
    return read_pgn_text(pgn)


def _write_cache(path: str, pgn: str) -> None:
    """Save downloaded PGN text at path, creating its folder if needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(pgn)
