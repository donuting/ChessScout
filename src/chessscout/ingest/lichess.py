"""
Download games from the Lichess API (https://lichess.org/api) as PGN, and read them as Game
objects, like local .pgn files.

Only the Python standard library is used for the network. Lichess allows unauthenticated
access to public games; a personal API token (environment variable LICHESS_TOKEN, or the token
argument) raises the rate limit but isn't required.
"""
import hashlib
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from chessscout.domain.errors import GameSourceError
from chessscout.domain.game import Game
from chessscout.ingest.cache import read_text, read_through, write_text
from chessscout.ingest.pgn import LICHESS_ID, TOURNAMENT_URL, read_pgn_text

API_ROOT = "https://lichess.org/api"
USER_AGENT = "ChessOpeningAnalyzer/1.0"
DEFAULT_TIMEOUT = 60.0
DEFAULT_CACHE_DIR = "data/games"
DEFAULT_MAX_GAMES = 500

# Every speed Lichess knows, fastest first: what perfType takes, separated by commas.
SPEED_NAMES = ("ultraBullet", "bullet", "blitz", "rapid", "classical", "correspondence")
# Every speed played over the board: all but correspondence.
OVER_THE_BOARD = ",".join(speed for speed in SPEED_NAMES if speed != "correspondence")

# What every export asks for: the moves, headers and opening names, but not clocks or evaluations.
_EXPORT: Mapping[str, object] = {"moves": True, "tags": True, "opening": True, "clocks": False, "evals": False}

_ID = re.compile(LICHESS_ID)
_USERNAME = re.compile(r"[A-Za-z0-9_-]{2,30}")

# Anything with the same call shape as urllib.request.urlopen (replaced with a fake in tests)
Opener = Callable[..., Any]


class LichessError(GameSourceError):
    """
    Raised with a readable message when a Lichess request can't be completed. status is the
    HTTP status Lichess answered with, if it answered.
    """

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


def is_username(text: str) -> bool:
    """
    Return whether text could be a Lichess username: 2 to 30 letters, digits, - or _.

    >>> is_username("DrNykterstein"), is_username("a b"), is_username("x")
    (True, False, False)
    """
    return bool(_USERNAME.fullmatch(text))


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
    if _ID.fullmatch(text):
        return text
    match = TOURNAMENT_URL.search(text)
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
              timeout: float = DEFAULT_TIMEOUT, body: Optional[str] = None) -> str:
    """
    GET url asking for PGN, and return the response text. With a body, POST it as plain text.

    Raise LichessError, with a readable reason, if Lichess can't be reached or answers with an error.
    """
    headers = {"Accept": "application/x-chess-pgn", "User-Agent": USER_AGENT}
    token = token or os.environ.get("LICHESS_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        headers["Content-Type"] = "text/plain"
        data = body.encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers)

    try:
        with opener(request, timeout=timeout) as response:
            return response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        raise LichessError(_describe_http_error(error.code), error.code) from error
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
                           opener: Opener = urllib.request.urlopen) -> list[Game]:
    """
    Download every game of a Lichess tournament (id or URL) and return them, all tagged with the
    tournament's id.

    If cache_dir is given, the PGN is saved there as lichess_tournament_<id>.pgn and reused
    on later calls instead of downloading again, unless refresh is True.
    """
    tournament_id = parse_tournament_id(tournament)
    url = build_url(f"/tournament/{tournament_id}/games", _EXPORT)
    pgn = read_through(_cache_path(cache_dir, f"lichess_tournament_{tournament_id}.pgn"),
                       lambda: fetch_pgn(url, token, opener), refresh)
    return list(read_pgn_text(pgn, tournament=tournament_id))


def fetch_user_games(username: str, max_games: int = DEFAULT_MAX_GAMES, perf_type: Optional[str] = None,
                     cache_dir: Optional[str] = DEFAULT_CACHE_DIR, refresh: bool = False,
                     token: Optional[str] = None, opener: Opener = urllib.request.urlopen,
                     update: bool = True) -> list[Game]:
    """
    Download up to max_games of a user's most recent finished games and return them, newest first.

    perf_type restricts them to some speeds, e.g. "blitz" or "bullet,blitz". Games that were
    played in a tournament are tagged with it when Lichess names the tournament in their Event
    header.

    If cache_dir is given, every game downloaded for the user at these speeds is kept there in
    lichess_user_<name>_<speeds>.pgn. A later call then asks Lichess only for the games started
    since the newest one saved, plus older ones if it wants more games than are saved. refresh
    throws the saved games away and downloads again. update=False returns the saved games, if
    there are any, without asking Lichess for new ones.
    """
    if not is_username(username):
        raise ValueError(f"Not a valid Lichess username: {username!r}")
    if max_games < 1:
        raise ValueError("max_games must be at least 1")

    params: dict[str, object] = {"finished": True, **_EXPORT}
    if perf_type:
        params["perfType"] = perf_type

    def download(**limits: int) -> list[str]:
        try:
            return split_games(fetch_pgn(build_url(f"/games/user/{username}", {**params, **limits}), token, opener))
        except LichessError as error:
            if error.status == 404:
                raise LichessError(f"Lichess has no player called {username} (HTTP 404).", 404) from error
            raise

    speeds = perf_type.replace(",", "-") if perf_type else "all"
    path = _cache_path(cache_dir, f"lichess_user_{username.lower()}_{speeds}.pgn")
    saved = [] if path is None or refresh else split_games(read_text(path) or "")
    if not all(_started_ms(game) is not None for game in saved):
        saved = []  # not saved by this function: without start times, download again
    complete = path is not None and not refresh and os.path.exists(path + _COMPLETE)
    if saved and not update:
        return list(read_pgn_text("".join(saved[:max_games])))

    if not saved:
        games = download(max=max_games)
        complete = len(games) < max_games
    else:
        newer = download(since=_known(_started_ms(saved[0])), max=max_games)
        saved_ids = {_game_id(game) for game in saved}
        if len(newer) >= max_games and _game_id(newer[-1]) not in saved_ids:
            # So many new games that some between them and the saved ones may be missing: start again.
            games, complete = newer, False
        else:
            games = _merge(newer, saved)
            if len(games) < max_games and not complete:
                # until includes the oldest saved game, so ask for one more than needed.
                wanted = max_games - len(games)
                older = download(until=_known(_started_ms(saved[-1])), max=wanted + 1)
                before = len(games)
                games = _merge(games, older)
                complete = len(games) - before < wanted
    if path is not None:
        write_text(path, "".join(games))
        _set_marker(path + _COMPLETE, complete)
    return list(read_pgn_text("".join(games[:max_games])))


# Lichess exports at most this many games per request by id.
IDS_PER_REQUEST = 300


def fetch_games_by_id(game_ids: Sequence[str], cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
                      token: Optional[str] = None, opener: Opener = urllib.request.urlopen) -> list[Game]:
    """
    Download the games with these Lichess ids and return them. Ids Lichess doesn't know are left
    out. If cache_dir is given, the download is saved under a name made from the ids, and reused.
    """
    ids = list(dict.fromkeys(game_ids))
    for game_id in ids:
        if not _ID.fullmatch(game_id):
            raise ValueError(f"Not a Lichess game id: {game_id!r}")
    url = build_url("/games/export/_ids", _EXPORT)

    def download() -> str:
        return "".join(fetch_pgn(url, token, opener, body=",".join(ids[start:start + IDS_PER_REQUEST]))
                       for start in range(0, len(ids), IDS_PER_REQUEST))

    digest = hashlib.blake2b(",".join(sorted(ids)).encode("ascii"), digest_size=8).hexdigest()
    pgn = read_through(_cache_path(cache_dir, f"lichess_ids_{len(ids)}_{digest}.pgn"), download)
    return list(read_pgn_text(pgn))


# Saved next to a user's games when they hold the player's whole history at those speeds.
_COMPLETE = ".complete"

_GAME_START = re.compile(r"\n\s*\n(?=\[)")  # a blank line, then a header
_HEADER = re.compile(r'^\[(\w+) "([^"]*)"\]', re.MULTILINE)


def split_games(pgn: str) -> list[str]:
    """
    Return the games in a Lichess PGN export, one text per game, in order. Each ends with a blank
    line, so joining them gives a PGN file again.
    """
    return [part.strip() + "\n\n\n" for part in _GAME_START.split(pgn.strip()) if part.strip()]


def _headers(game: str) -> dict[str, str]:
    return dict(_HEADER.findall(game.split("\n\n", 1)[0]))


def _game_id(game: str) -> str:
    headers = _headers(game)
    return headers.get("GameId") or headers.get("Site", "") or game


def _started_ms(game: str) -> Optional[int]:
    """
    Return when the game started, in milliseconds since 1970 as Lichess's since and until take
    it, or None if its headers don't say.
    """
    headers = _headers(game)
    try:
        started = datetime.strptime(f"{headers.get('UTCDate')} {headers.get('UTCTime')}", "%Y.%m.%d %H:%M:%S")
    except ValueError:
        return None
    return int(started.replace(tzinfo=timezone.utc).timestamp() * 1000)


def _known(value: Optional[int]) -> int:
    assert value is not None  # saved games were checked to have start times
    return value


def _merge(first: list[str], then: list[str]) -> list[str]:
    """Return the games of first, then those of then not already in first (by game id)."""
    seen = {_game_id(game) for game in first}
    return first + [game for game in then if _game_id(game) not in seen]


def _set_marker(path: str, present: bool) -> None:
    if present:
        open(path, "w", encoding="utf-8").close()
    elif os.path.exists(path):
        os.remove(path)


def _cache_path(cache_dir: Optional[str], filename: str) -> Optional[str]:
    """Return where a download is cached, or None if caching is off."""
    return os.path.join(cache_dir, filename) if cache_dir else None
