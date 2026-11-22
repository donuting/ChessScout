"""ingest.lichess: URL building, error mapping, caching and tagging. No test touches the network."""
import io
import urllib.error
import urllib.parse

import pytest

from chessscout.domain.errors import GameSourceError
from chessscout.domain.game import Result
from chessscout.ingest import lichess
from chessscout.ingest.lichess import (LichessError, build_url, fetch_pgn, fetch_tournament_games, fetch_user_games,
                                    parse_tournament_id, split_games)

PGN = """[Event "Rated Blitz game"]
[TimeControl "180+0"]
[Result "1-0"]

1. e4 e5 1-0

[Event "Rated Blitz game"]
[TimeControl "180+0"]
[Result "0-1"]

1. d4 d5 0-1
"""


class FakeResponse:
    def __init__(self, body: str):
        self._body = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


class FakeOpener:
    """Stands in for urllib.request.urlopen; records the requests it receives."""

    def __init__(self, body: str = PGN, error: Exception | None = None):
        self.body, self.error, self.requests = body, error, []

    def __call__(self, request, timeout=None):
        self.requests.append((request, timeout))
        if self.error:
            raise self.error
        return FakeResponse(self.body)


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://lichess.org/api/x", code, "msg", {}, io.BytesIO(b""))  # type: ignore[arg-type]


# ---------------------------------------------------------------- ids and urls

@pytest.mark.parametrize("text, expected", [
    ("45UeSiXu", "45UeSiXu"),
    ("  45UeSiXu\n", "45UeSiXu"),
    ("https://lichess.org/tournament/45UeSiXu", "45UeSiXu"),
    ("lichess.org/tournament/45UeSiXu/", "45UeSiXu"),
    ("https://lichess.org/tournament/45UeSiXu?page=2", "45UeSiXu"),
])
def test_parse_tournament_id(text, expected):
    assert parse_tournament_id(text) == expected


@pytest.mark.parametrize("text", ["", "short", "waytoolongtournamentid", "45UeSiX!", "https://example.com/tournament/45UeSiXu",
                                  "https://lichess.org/tournament/45UeSiXu9", "../etc/passwd"])
def test_parse_tournament_id_rejects_junk(text):
    with pytest.raises(ValueError):
        parse_tournament_id(text)


def test_build_url_lowercases_booleans():
    url = build_url("/games/user/someone", {"max": 10, "moves": True, "clocks": False, "perfType": "blitz,bullet"})
    assert url.startswith("https://lichess.org/api/games/user/someone?")
    assert "max=10" in url and "moves=true" in url and "clocks=false" in url
    assert "perfType=blitz%2Cbullet" in url


# ---------------------------------------------------------------- fetch_pgn

def test_fetch_pgn_returns_the_body_and_sends_expected_headers():
    opener = FakeOpener()
    assert fetch_pgn("https://lichess.org/api/x", opener=opener) == PGN
    request, timeout = opener.requests[0]
    assert request.get_header("Accept") == "application/x-chess-pgn"
    assert "ChessOpeningAnalyzer" in request.get_header("User-agent")
    assert timeout == lichess.DEFAULT_TIMEOUT


def test_fetch_pgn_sends_a_token_only_when_given(monkeypatch):
    monkeypatch.delenv("LICHESS_TOKEN", raising=False)
    opener = FakeOpener()
    fetch_pgn("https://lichess.org/api/x", opener=opener)
    assert not opener.requests[0][0].has_header("Authorization")
    fetch_pgn("https://lichess.org/api/x", token="abc", opener=opener)
    assert opener.requests[1][0].get_header("Authorization") == "Bearer abc"


def test_fetch_pgn_reads_the_token_from_the_environment(monkeypatch):
    monkeypatch.setenv("LICHESS_TOKEN", "envtoken")
    opener = FakeOpener()
    fetch_pgn("https://lichess.org/api/x", opener=opener)
    assert opener.requests[0][0].get_header("Authorization") == "Bearer envtoken"


@pytest.mark.parametrize("code, fragment", [(404, "couldn't find"), (429, "rate limiting"),
                                            (401, "LICHESS_TOKEN"), (403, "LICHESS_TOKEN"), (500, "HTTP 500")])
def test_http_errors_become_readable_lichess_errors(code, fragment):
    with pytest.raises(LichessError, match=fragment):
        fetch_pgn("https://lichess.org/api/x", opener=FakeOpener(error=http_error(code)))


def test_lichess_errors_are_game_source_errors():
    """Interfaces handle this general error, without knowing about Lichess."""
    assert issubclass(LichessError, GameSourceError)


def test_network_failure_becomes_a_lichess_error():
    error = urllib.error.URLError("name resolution failed")
    with pytest.raises(LichessError, match="Could not reach Lichess: name resolution failed"):
        fetch_pgn("https://lichess.org/api/x", opener=FakeOpener(error=error))


def test_timeout_becomes_a_lichess_error():
    with pytest.raises(LichessError, match="Could not reach Lichess"):
        fetch_pgn("https://lichess.org/api/x", opener=FakeOpener(error=TimeoutError("timed out")))


# ---------------------------------------------------------------- tournaments

def test_fetch_tournament_games_tags_every_game_with_the_id():
    opener = FakeOpener()
    games = fetch_tournament_games("https://lichess.org/tournament/45UeSiXu", cache_dir=None, opener=opener)
    assert [game.tournament for game in games] == ["45UeSiXu", "45UeSiXu"]
    assert [game.moves for game in games] == [("e4", "e5"), ("d4", "d5")]
    assert [game.result for game in games] == [Result.WHITE, Result.BLACK]
    url = opener.requests[0][0].full_url
    assert url.startswith("https://lichess.org/api/tournament/45UeSiXu/games?")
    assert "moves=true" in url


def test_fetch_tournament_games_rejects_a_bad_id_without_a_request():
    opener = FakeOpener()
    with pytest.raises(ValueError):
        fetch_tournament_games("nope", cache_dir=None, opener=opener)
    assert opener.requests == []


def test_tournament_download_is_cached_and_reused(tmp_path):
    opener = FakeOpener()
    first = fetch_tournament_games("45UeSiXu", cache_dir=str(tmp_path), opener=opener)
    assert (tmp_path / "lichess_tournament_45UeSiXu.pgn").read_text(encoding="utf-8") == PGN
    second = fetch_tournament_games("45UeSiXu", cache_dir=str(tmp_path), opener=opener)
    assert len(opener.requests) == 1  # second call came from disk
    assert second == first
    assert [game.tournament for game in second] == ["45UeSiXu", "45UeSiXu"]


def test_refresh_downloads_again(tmp_path):
    opener = FakeOpener()
    fetch_tournament_games("45UeSiXu", cache_dir=str(tmp_path), opener=opener)
    fetch_tournament_games("45UeSiXu", cache_dir=str(tmp_path), refresh=True, opener=opener)
    assert len(opener.requests) == 2


def test_cache_directory_is_created(tmp_path):
    target = tmp_path / "a" / "b"
    fetch_tournament_games("45UeSiXu", cache_dir=str(target), opener=FakeOpener())
    assert (target / "lichess_tournament_45UeSiXu.pgn").exists()


def test_failed_download_leaves_no_cache_file(tmp_path):
    with pytest.raises(LichessError):
        fetch_tournament_games("45UeSiXu", cache_dir=str(tmp_path), opener=FakeOpener(error=http_error(404)))
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- users

def test_fetch_user_games_builds_the_request():
    opener = FakeOpener()
    games = fetch_user_games("some_user-1", max_games=50, perf_type="blitz,bullet", cache_dir=None, opener=opener)
    assert len(games) == 2
    url = opener.requests[0][0].full_url
    assert url.startswith("https://lichess.org/api/games/user/some_user-1?")
    assert "max=50" in url and "perfType=blitz%2Cbullet" in url and "finished=true" in url


def test_fetch_user_games_omits_perf_type_when_not_given():
    opener = FakeOpener()
    fetch_user_games("someone", cache_dir=None, opener=opener)
    assert "perfType" not in opener.requests[0][0].full_url


def test_user_games_tag_tournaments_named_in_the_event_header():
    body = PGN.replace('[Event "Rated Blitz game"]', '[Event "Rated Blitz tournament https://lichess.org/tournament/45UeSiXu"]', 1)
    games = fetch_user_games("someone", cache_dir=None, opener=FakeOpener(body))
    assert [game.tournament for game in games] == ["45UeSiXu", None]


@pytest.mark.parametrize("name", ["", "a", "has space", "slash/name", "semi;colon", "x" * 31, "../x"])
def test_fetch_user_games_rejects_bad_usernames(name):
    opener = FakeOpener()
    with pytest.raises(ValueError):
        fetch_user_games(name, cache_dir=None, opener=opener)
    assert opener.requests == []


def test_fetch_user_games_rejects_nonpositive_max():
    with pytest.raises(ValueError):
        fetch_user_games("someone", max_games=0, cache_dir=None, opener=FakeOpener())


def test_an_unknown_user_is_named():
    with pytest.raises(LichessError, match="Lichess has no player called nobody9 \\(HTTP 404\\)") as raised:
        fetch_user_games("nobody9", cache_dir=None, opener=FakeOpener(error=http_error(404)))
    assert raised.value.status == 404
    with pytest.raises(LichessError, match="rate limiting") as limited:
        fetch_user_games("nobody9", cache_dir=None, opener=FakeOpener(error=http_error(429)))
    assert limited.value.status == 429


def lichess_game(i: int) -> str:
    """Game i of a user's history: later games have higher numbers, one minute apart."""
    return (f'[Event "Rated Blitz game"]\n[Site "https://lichess.org/game/g{i:07d}"]\n[GameId "g{i:07d}"]\n'
            f'[UTCDate "2026.10.01"]\n[UTCTime "{i // 60:02d}:{i % 60:02d}:00"]\n[TimeControl "180+0"]\n'
            f'[Result "1-0"]\n\n1. e4 e5 1-0\n\n\n')


def started_ms(i: int) -> int:
    return 1790812800000 + i * 60_000  # 2026-10-01 00:00 UTC, plus i minutes


class FakeLichess:
    """Serves a user's games newest first, honouring max, since and until (both inclusive) like Lichess."""

    def __init__(self, count: int):
        self.count, self.queries = count, []

    def __call__(self, request, timeout=None):
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(request.full_url).query))
        self.queries.append({k: v for k, v in query.items() if k in ("max", "since", "until")})
        numbers = [i for i in range(self.count - 1, -1, -1)
                   if started_ms(i) >= int(query.get("since", 0)) and started_ms(i) <= int(query.get("until", 10**15))]
        return FakeResponse("".join(lichess_game(i) for i in numbers[:int(query["max"])]))


def ids(games) -> list[str]:
    return [game.game_id for game in games]


def newest(count: int, total: int) -> list[str]:
    return [f"g{i:07d}" for i in range(total - 1, total - 1 - count, -1) if i >= 0]


def test_split_games_round_trips():
    pgn = lichess_game(1) + lichess_game(0)
    assert split_games(pgn) == [lichess_game(1), lichess_game(0)]
    assert split_games("") == []


def test_a_repeat_fetch_asks_only_for_new_games(tmp_path):
    lichess = FakeLichess(30)
    assert ids(fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess)) == newest(10, 30)
    lichess.count = 33  # three games played since
    assert ids(fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess)) == newest(10, 33)
    assert lichess.queries == [{"max": "10"}, {"since": str(started_ms(29)), "max": "10"}]


def test_asking_for_more_games_fetches_only_the_older_ones(tmp_path):
    lichess = FakeLichess(30)
    fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess)
    assert ids(fetch_user_games("someone", 25, cache_dir=str(tmp_path), opener=lichess)) == newest(25, 30)
    assert lichess.queries[-1] == {"until": str(started_ms(20)), "max": "16"}


def test_a_whole_history_is_not_asked_for_again(tmp_path):
    lichess = FakeLichess(5)
    assert ids(fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess)) == newest(5, 5)
    fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess)
    assert [list(query) for query in lichess.queries] == [["max"], ["since", "max"]]  # no older games to ask for


def test_fewer_games_come_from_the_saved_ones(tmp_path):
    lichess = FakeLichess(30)
    fetch_user_games("someone", 20, cache_dir=str(tmp_path), opener=lichess)
    assert ids(fetch_user_games("someone", 5, cache_dir=str(tmp_path), opener=lichess)) == newest(5, 30)


def test_too_many_new_games_start_the_saved_games_again(tmp_path):
    lichess = FakeLichess(30)
    fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess)
    lichess.count = 60  # more new games than asked for: some between may be missing
    assert ids(fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess)) == newest(10, 60)
    assert ids(fetch_user_games("someone", 15, cache_dir=str(tmp_path), opener=lichess)) == newest(15, 60)
    assert lichess.queries[-1] == {"until": str(started_ms(50)), "max": "6"}  # from the new games, not the old


def test_refresh_downloads_the_games_again(tmp_path):
    lichess = FakeLichess(30)
    fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess)
    fetch_user_games("someone", 10, cache_dir=str(tmp_path), refresh=True, opener=lichess)
    assert lichess.queries[-1] == {"max": "10"}


def test_saved_games_are_kept_per_user_and_speed(tmp_path):
    lichess = FakeLichess(3)
    fetch_user_games("SomeOne", 10, perf_type="blitz,bullet", cache_dir=str(tmp_path), opener=lichess)
    fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "lichess_user_someone_all.pgn", "lichess_user_someone_all.pgn.complete",
        "lichess_user_someone_blitz-bullet.pgn", "lichess_user_someone_blitz-bullet.pgn.complete"]


def test_saved_games_without_start_times_are_downloaded_again(tmp_path):
    (tmp_path / "lichess_user_someone_all.pgn").write_text(PGN, encoding="utf-8")
    lichess = FakeLichess(3)
    assert ids(fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess)) == newest(3, 3)
    assert lichess.queries == [{"max": "10"}]


def test_a_failed_update_keeps_the_saved_games(tmp_path):
    fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=FakeLichess(3))
    with pytest.raises(LichessError):
        fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=FakeOpener(error=http_error(429)))
    assert len(split_games((tmp_path / "lichess_user_someone_all.pgn").read_text(encoding="utf-8"))) == 3

# ---------------------------------------------------------------- games by id and saved games only

class FakeExport:
    """Answers POSTs to the export-by-id endpoint with the games asked for that it knows."""

    def __init__(self, known):
        self.known, self.bodies = known, []

    def __call__(self, request, timeout=None):
        assert request.get_method() == "POST" and "/games/export/_ids?" in request.full_url
        self.bodies.append(request.data.decode("utf-8"))
        known = {f"g{i:07d}": i for i in self.known}  # answered in the order asked, as Lichess does
        return FakeResponse("".join(lichess_game(known[i]) for i in self.bodies[-1].split(",") if i in known))


def test_games_are_downloaded_by_id_in_batches(monkeypatch, tmp_path):
    monkeypatch.setattr(lichess, "IDS_PER_REQUEST", 2)
    export = FakeExport(range(5))
    wanted = ["g0000003", "g0000001", "g0000004", "zzzzzzzz", "g0000001"]  # an unknown id, and a repeat
    games = lichess.fetch_games_by_id(wanted, cache_dir=str(tmp_path), opener=export)
    assert ids(games) == ["g0000003", "g0000001", "g0000004"]
    assert export.bodies == ["g0000003,g0000001", "g0000004,zzzzzzzz"]
    lichess.fetch_games_by_id(list(reversed(wanted)), cache_dir=str(tmp_path), opener=export)
    assert len(export.bodies) == 2  # the same ids, in any order, come from the saved download


def test_ids_are_checked_before_any_request():
    export = FakeExport([])
    with pytest.raises(ValueError):
        lichess.fetch_games_by_id(["../../x"], cache_dir=None, opener=export)
    assert export.bodies == []


def test_update_false_uses_only_the_saved_games(tmp_path):
    lichess_server = FakeLichess(30)
    fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess_server)
    lichess_server.count = 40
    games = fetch_user_games("someone", 10, cache_dir=str(tmp_path), opener=lichess_server, update=False)
    assert ids(games) == newest(10, 30) and len(lichess_server.queries) == 1
