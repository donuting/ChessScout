"""services.games: loading and choosing among games."""
import pytest

from chessscout.services.games import count_by_tournament, filter_games, load_pgn_files, store_games
from tests.conftest import make_games


def test_load_pgn_files_raises_straight_away_for_a_missing_file(tmp_path):
    """The prompt handles this error, so it must not wait until the games are first used."""
    with pytest.raises(FileNotFoundError):
        load_pgn_files([str(tmp_path / "nope.pgn")])


def test_filter_by_tournament():
    filtered = filter_games(make_games(), tournaments=["AAAAAAAA"])
    assert len(filtered) == 3
    assert {game.tournament for game in filtered} == {"AAAAAAAA"}


def test_filter_by_time_control():
    assert {game.time_control for game in filter_games(make_games(), time_controls=[60])} == {60}


def test_filter_by_both():
    assert len(filter_games(make_games(), tournaments=["BBBBBBBB"], time_controls=[180])) == 3


def test_filter_without_arguments_keeps_everything():
    assert len(filter_games(make_games())) == 8


def test_filter_with_no_matches_is_empty():
    assert filter_games(make_games(), tournaments=["nope1234"]) == []


def test_games_with_no_tournament_can_be_listed_and_chosen():
    games = make_games([(["e4"], 60, "white", None), (["e4"], 60, "white", "AAAAAAAA")])
    assert count_by_tournament(games) == {"N/A": 1, "AAAAAAAA": 1}
    assert len(filter_games(games, tournaments=["N/A"])) == 1


def test_count_by_tournament_most_games_first():
    counts = count_by_tournament(make_games())
    assert counts == {"BBBBBBBB": 5, "AAAAAAAA": 3}
    assert list(counts) == ["BBBBBBBB", "AAAAAAAA"]


def test_count_by_tournament_empty():
    assert count_by_tournament(make_games([])) == {}



def test_store_games_writes_a_moves_table(tmp_path):
    result = store_games(make_games(), str(tmp_path / "moves"), 5)
    assert (result.games, result.rows) == (8, 21)
