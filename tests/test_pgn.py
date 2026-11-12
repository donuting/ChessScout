"""ingest.pgn: PGN header edge cases and tournament tagging."""
import pytest

from chessscout.domain.game import Game, Result
from chessscout.ingest.pgn import read_pgn, read_pgn_text, tournament_from_filename


def pgn(moves="1. e4 e5 2. Nf3", **headers) -> str:
    """Return one PGN game with the given headers (Event and Result get defaults)."""
    tags = {"Event": "Casual game", "Result": "1-0", **headers}
    tag_lines = "\n".join(f'[{key} "{value}"]' for key, value in tags.items() if value is not None)
    return f"{tag_lines}\n\n{moves} {tags.get('Result') or '*'}\n\n"


def single(text: str, **kwargs) -> Game:
    games = list(read_pgn_text(text, **kwargs))
    assert len(games) == 1
    return games[0]


# ---------------------------------------------------------------- basic parsing

def test_a_full_lichess_style_game_is_read_completely():
    game = single(pgn(WhiteElo="1500", BlackElo="1600", TimeControl="180+2", Termination="Normal",
                      Opening="Sicilian Defense", Event="Rated Blitz tournament https://lichess.org/tournament/45UeSiXu"))
    assert game == Game(moves=("e4", "e5", "Nf3"), result=Result.WHITE, time_control=180, increment=2,
                        white_rating=1500, black_rating=1600, opening="Sicilian Defense", termination="Normal",
                        tournament="45UeSiXu")


def test_no_text_gives_no_games():
    assert list(read_pgn_text("")) == []


def test_several_games_in_one_text():
    games = list(read_pgn_text(pgn("1. e4", Result="1-0") + pgn("1. d4", Result="0-1") + pgn("1. c4", Result="1/2-1/2")))
    assert [game.result for game in games] == [Result.WHITE, Result.BLACK, Result.DRAW]
    assert [game.moves[0] for game in games] == ["e4", "d4", "c4"]


def test_san_includes_captures_and_checkmate():
    game = single(pgn("1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7#"))
    assert game.moves == ("e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#")


def test_san_includes_castling():
    game = single(pgn("1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6", Result="*"))
    assert game.moves[6] == "O-O"


def test_san_is_normalised_by_the_board_not_copied_from_the_text():
    # The text claims a check that isn't one; the stored move is the board's SAN.
    game = single(pgn("1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6 5. Nxe5+ Nxe5", Result="*"))
    assert game.moves[8] == "Nxe5"


def test_game_with_no_moves_has_no_moves():
    assert single(pgn("", Result="*")).moves == ()


# ---------------------------------------------------------------- header edge cases

@pytest.mark.parametrize("value, time_control, increment", [
    ("180+0", 180, 0), ("300+17", 300, 17), ("600", 600, 0), ("60+1", 60, 1),
    ("-", None, None),  # unlimited / correspondence-style
    ("1/86400", None, None),  # daily correspondence
    ("", None, None), ("abc", None, None), ("N/A", None, None), ("60+abc", None, None),
])
def test_time_control_values(value, time_control, increment):
    game = single(pgn(TimeControl=value))
    assert (game.time_control, game.increment) == (time_control, increment)


def test_missing_time_control_header_is_unknown():
    game = single(pgn())
    assert game.time_control is None and game.increment is None


@pytest.mark.parametrize("result, expected", [
    ("1-0", Result.WHITE), ("0-1", Result.BLACK), ("1/2-1/2", Result.DRAW), ("*", None), ("garbage", None),
])
def test_result_values(result, expected):
    assert single(pgn(Result=result)).result == expected


def test_missing_result_header_counts_as_unfinished():
    assert single(pgn(Result=None)).result is None


def test_missing_optional_headers_are_none():
    game = single(pgn())
    assert game.white_rating is None
    assert game.black_rating is None
    assert game.opening is None
    assert game.termination is None


@pytest.mark.parametrize("value", ["?", "", "abc", "-1"])
def test_unusable_rating_is_none(value):
    assert single(pgn(WhiteElo=value)).white_rating is None


def test_missing_event_header_does_not_break_tagging():
    assert single(pgn(Event=None)).tournament is None


@pytest.mark.parametrize("variant", ["Chess960", "Crazyhouse", "King of the Hill", "chess960"])
def test_variant_games_are_skipped(variant):
    games = list(read_pgn_text(pgn("1. e4", Variant=variant) + pgn("1. d4")))
    assert [game.moves[0] for game in games] == ["d4"]


def test_explicit_standard_variant_is_kept():
    assert len(list(read_pgn_text(pgn(Variant="Standard")))) == 1


# ---------------------------------------------------------------- tournament tagging

def test_tournament_from_event_url():
    event = "Rated Bullet tournament https://lichess.org/tournament/tqzGNmOv"
    assert single(pgn(Event=event)).tournament == "tqzGNmOv"


def test_event_url_beats_the_default():
    event = "Rated Bullet tournament https://lichess.org/tournament/tqzGNmOv"
    assert single(pgn(Event=event), tournament="zzzzzzzz").tournament == "tqzGNmOv"


def test_default_tags_games_without_a_tournament_in_their_event():
    assert single(pgn(Event="Rated Blitz game"), tournament="45UeSiXu").tournament == "45UeSiXu"


@pytest.mark.parametrize("name, expected", [
    ("data/games/lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn", "45UeSiXu"),
    ("lichess_tournament_2025.03.26_G0j0ZKLB_2000-superblitz (1).pgn", "G0j0ZKLB"),
    ("lichess_tournament_45UeSiXu.pgn", "45UeSiXu"),
    ("C:\\games\\lichess_tournament_2025.03.24_aByKLmHE_daily-superblitz.pgn", "aByKLmHE"),
    ("my_games.pgn", None),
    ("lichess_db_standard_rated_2015-05.pgn", None),
    ("lichess_tournament_short.pgn", None),
])
def test_tournament_from_filename(name, expected):
    assert tournament_from_filename(name) == expected


# ---------------------------------------------------------------- reading files

def test_read_pgn_reads_several_files_and_tags_by_filename(tmp_path):
    first = tmp_path / "lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn"
    second = tmp_path / "lichess_tournament_2025.03.25_tqzGNmOv_daily-bullet.pgn"
    first.write_text(pgn("1. e4", TimeControl="180+0") + pgn("1. d4", TimeControl="180+0"), encoding="utf-8")
    second.write_text(pgn("1. c4", TimeControl="60+0"), encoding="utf-8")
    games = list(read_pgn([str(first), str(second)]))
    assert [game.tournament for game in games] == ["45UeSiXu", "45UeSiXu", "tqzGNmOv"]
    assert [game.time_control for game in games] == [180, 180, 60]


def test_read_pgn_handles_non_ascii_names(tmp_path):
    path = tmp_path / "games.pgn"
    path.write_text(pgn("1. e4", White="José Ñandú", Black="李"), encoding="utf-8")
    assert len(list(read_pgn([str(path)]))) == 1


def test_read_pgn_empty_file(tmp_path):
    path = tmp_path / "empty.pgn"
    path.write_text("", encoding="utf-8")
    assert list(read_pgn([str(path)])) == []


def test_read_pgn_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(read_pgn([str(tmp_path / "nope.pgn")]))


def test_read_pgn_no_files():
    assert list(read_pgn([])) == []


def test_read_pgn_produces_games_one_at_a_time(tmp_path):
    path = tmp_path / "games.pgn"
    path.write_text(pgn("1. e4") + pgn("1. d4"), encoding="utf-8")
    games = read_pgn([str(path)])
    assert next(games).moves == ("e4",)
    assert next(games).moves == ("d4",)
