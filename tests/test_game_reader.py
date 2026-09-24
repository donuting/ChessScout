"""game_reader: PGN header edge cases, tournament tagging, and filtering."""
import pandas as pd
import pytest

import game_reader
from game_reader import (HEADERS, filter_games, list_tournaments, most_common_time_control, read_pgn,
                         read_pgn_text, tournament_from_filename)
from tests.conftest import make_games


def pgn(moves="1. e4 e5 2. Nf3", **headers) -> str:
    """Return one PGN game with the given headers (Event and Result get defaults)."""
    tags = {"Event": "Casual game", "Result": "1-0", **headers}
    tag_lines = "\n".join(f'[{key} "{value}"]' for key, value in tags.items() if value is not None)
    return f"{tag_lines}\n\n{moves} {tags.get('Result') or '*'}\n\n"


def single(text: str, **kwargs) -> pd.Series:
    frame = read_pgn_text(text, **kwargs)
    assert len(frame) == 1
    return frame.iloc[0]


# ---------------------------------------------------------------- basic parsing

def test_a_full_lichess_style_game_is_read_completely():
    game = single(pgn(WhiteElo="1500", BlackElo="1600", TimeControl="180+2", Termination="Normal",
                      Opening="Sicilian Defense", Event="Rated Blitz tournament https://lichess.org/tournament/45UeSiXu"))
    assert game["elo_white"] == "1500"
    assert game["elo_black"] == "1600"
    assert game["opening"] == "Sicilian Defense"
    assert game["time_control"] == 180
    assert game["winner"] == "white"
    assert game["termination"] == "Normal"
    assert game["moves"] == ["e4", "e5", "Nf3"]
    assert game["tournament"] == "45UeSiXu"


def test_frame_has_all_columns_even_with_no_games():
    frame = read_pgn_text("")
    assert list(frame.columns) == HEADERS
    assert frame.empty


def test_several_games_in_one_text():
    frame = read_pgn_text(pgn("1. e4", Result="1-0") + pgn("1. d4", Result="0-1") + pgn("1. c4", Result="1/2-1/2"))
    assert frame["winner"].tolist() == ["white", "black", "draw"]
    assert [moves[0] for moves in frame["moves"]] == ["e4", "d4", "c4"]


def test_san_includes_captures_and_checkmate():
    game = single(pgn("1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7#"))
    assert game["moves"] == ["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"]


def test_san_includes_castling():
    game = single(pgn("1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6", Result="*"))
    assert game["moves"][6] == "O-O"


def test_san_is_normalised_by_the_board_not_copied_from_the_text():
    # The text claims a check that isn't one; the stored move is the board's SAN.
    game = single(pgn("1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6 5. Nxe5+ Nxe5", Result="*"))
    assert game["moves"][8] == "Nxe5"


def test_game_with_no_moves_has_an_empty_move_list():
    game = single(pgn("", Result="*"))
    assert game["moves"] == []


# ---------------------------------------------------------------- header edge cases

@pytest.mark.parametrize("value, expected", [
    ("180+0", 180), ("300+17", 300), ("600", 600), ("60+1", 60),
    ("-", -1),  # unlimited / correspondence-style
    ("1/86400", -1),  # daily correspondence
    ("", -1), ("abc", -1), ("N/A", -1),
])
def test_time_control_values(value, expected):
    assert single(pgn(TimeControl=value))["time_control"] == expected


def test_missing_time_control_header_is_unknown():
    assert single(pgn())["time_control"] == -1


@pytest.mark.parametrize("result, expected", [
    ("1-0", "white"), ("0-1", "black"), ("1/2-1/2", "draw"), ("*", "N/A"), ("garbage", "N/A"),
])
def test_result_values(result, expected):
    assert single(pgn(Result=result))["winner"] == expected


def test_missing_result_header_counts_as_unfinished():
    assert single(pgn(Result=None))["winner"] == "N/A"


def test_missing_optional_headers_default_to_na():
    game = single(pgn())
    assert game["elo_white"] == "N/A"
    assert game["elo_black"] == "N/A"
    assert game["opening"] == "N/A"
    assert game["termination"] == "N/A"


def test_anonymous_player_rating_marker_is_kept_as_is():
    assert single(pgn(WhiteElo="?"))["elo_white"] == "?"


def test_missing_event_header_does_not_break_tagging():
    assert single(pgn(Event=None))["tournament"] == "N/A"


@pytest.mark.parametrize("variant", ["Chess960", "Crazyhouse", "King of the Hill", "chess960"])
def test_variant_games_are_skipped(variant):
    text = pgn("1. e4", Variant=variant) + pgn("1. d4")
    frame = read_pgn_text(text)
    assert [moves[0] for moves in frame["moves"]] == ["d4"]


def test_explicit_standard_variant_is_kept():
    assert len(read_pgn_text(pgn(Variant="Standard"))) == 1


# ---------------------------------------------------------------- tournament tagging

def test_tournament_from_event_url():
    event = "Rated Bullet tournament https://lichess.org/tournament/tqzGNmOv"
    assert single(pgn(Event=event))["tournament"] == "tqzGNmOv"


def test_event_url_beats_the_default():
    event = "Rated Bullet tournament https://lichess.org/tournament/tqzGNmOv"
    assert single(pgn(Event=event), tournament="zzzzzzzz")["tournament"] == "tqzGNmOv"


def test_default_tags_games_without_a_tournament_in_their_event():
    assert single(pgn(Event="Rated Blitz game"), tournament="45UeSiXu")["tournament"] == "45UeSiXu"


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


def test_every_bundled_dataset_filename_yields_a_tournament_id():
    from datasets import ALL_GAMES
    assert all(tournament_from_filename(path) for path in ALL_GAMES)


# ---------------------------------------------------------------- reading files

def test_read_pgn_reads_several_files_and_tags_by_filename(tmp_path):
    first = tmp_path / "lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn"
    second = tmp_path / "lichess_tournament_2025.03.25_tqzGNmOv_daily-bullet.pgn"
    first.write_text(pgn("1. e4", TimeControl="180+0") + pgn("1. d4", TimeControl="180+0"), encoding="utf-8")
    second.write_text(pgn("1. c4", TimeControl="60+0"), encoding="utf-8")
    frame = read_pgn([str(first), str(second)])
    assert len(frame) == 3
    assert frame["tournament"].tolist() == ["45UeSiXu", "45UeSiXu", "tqzGNmOv"]
    assert frame["time_control"].tolist() == [180, 180, 60]


def test_read_pgn_handles_non_ascii_names(tmp_path):
    path = tmp_path / "games.pgn"
    path.write_text(pgn("1. e4", White="José Ñandú", Black="李"), encoding="utf-8")
    assert len(read_pgn([str(path)])) == 1


def test_read_pgn_empty_file(tmp_path):
    path = tmp_path / "empty.pgn"
    path.write_text("", encoding="utf-8")
    frame = read_pgn([str(path)])
    assert frame.empty and list(frame.columns) == HEADERS


def test_read_pgn_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_pgn([str(tmp_path / "nope.pgn")])


def test_read_pgn_no_files():
    assert read_pgn([]).empty


# ---------------------------------------------------------------- filtering / summaries

def test_filter_by_tournament():
    filtered = filter_games(make_games(), tournaments=["AAAAAAAA"])
    assert len(filtered) == 3
    assert set(filtered["tournament"]) == {"AAAAAAAA"}


def test_filter_by_time_control():
    assert set(filter_games(make_games(), time_controls=[60])["time_control"]) == {60}


def test_filter_by_both():
    assert len(filter_games(make_games(), tournaments=["BBBBBBBB"], time_controls=[180])) == 3


def test_filter_without_arguments_keeps_everything():
    assert len(filter_games(make_games())) == 8


def test_filter_with_no_matches_is_empty_but_keeps_columns():
    filtered = filter_games(make_games(), tournaments=["nope1234"])
    assert filtered.empty
    assert "moves" in filtered.columns


def test_list_tournaments_most_games_first():
    assert list_tournaments(make_games()) == {"BBBBBBBB": 5, "AAAAAAAA": 3}


def test_list_tournaments_empty():
    assert list_tournaments(make_games([])) == {}


def test_most_common_time_control():
    assert most_common_time_control(make_games()) == 180


def test_most_common_time_control_ignores_unknown():
    frame = make_games([(["e4"], -1, "white", "x")] * 5 + [(["e4"], 60, "white", "x")])
    assert most_common_time_control(frame) == 60


def test_most_common_time_control_tie_prefers_the_smaller():
    frame = make_games([(["e4"], 300, "white", "x"), (["e4"], 60, "white", "x")])
    assert most_common_time_control(frame) == 60


def test_most_common_time_control_none_when_nothing_is_known():
    assert most_common_time_control(make_games([])) is None
    assert most_common_time_control(make_games([(["e4"], -1, "white", "x")])) is None


def test_unknown_time_control_constant_matches_what_the_reader_produces():
    assert single(pgn())["time_control"] == game_reader.UNKNOWN_TIME_CONTROL
