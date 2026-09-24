"""ChessData: counting, rates, and the zero-division / missing-time-control paths."""
import pytest

from chess_data import ChessData


def test_empty_data_has_no_plays_and_zero_rates():
    data = ChessData(["e4"])
    assert data.time_controls == []
    assert data.get_plays(180) == 0
    assert data.get_playrate(180) == 0.0
    assert data.get_winrate("white", 180) == 0.0


def test_record_game_counts_per_time_control():
    data = ChessData([])
    data.record_game(180, "white")
    data.record_game(180, "black")
    data.record_game(60, "draw")
    assert data.time_controls == [60, 180]
    assert data.get_plays(180) == 2
    assert data.get_plays(60) == 1
    assert data.get_winrate("white", 180) == 0.5
    assert data.get_winrate("draw", 60) == 1.0


def test_missing_time_control_returns_zero_instead_of_raising():
    data = ChessData([])
    data.record_game(180, "white")
    assert data.get_plays(300) == 0
    assert data.get_playrate(300) == 0.0
    assert data.get_winrate("white", 300) == 0.0


def test_unknown_winner_string_returns_zero():
    data = ChessData([])
    data.record_game(180, "white")
    assert data.get_winrate("nobody", 180) == 0.0


def test_unfinished_games_count_as_plays_but_not_wins():
    data = ChessData([])
    data.record_game(180, "white")
    data.record_game(180, "N/A")
    assert data.get_plays(180) == 2
    assert data.get_winrate("white", 180) == 0.5
    assert data.get_winrate("black", 180) == 0.0
    assert data.get_winrate("draw", 180) == 0.0


def test_root_playrate_is_one_when_games_exist():
    root = ChessData([])
    root.record_game(180, "white")
    assert root.get_playrate(180) == 1.0


def test_playrate_is_relative_to_the_previous_position():
    root = ChessData([])
    e4 = ChessData(["e4"], parent=root)
    for winner in ("white", "black", "white"):
        root.record_game(180, winner)
    e4.record_game(180, "white")
    e4.record_game(180, "white")
    assert e4.get_playrate(180) == pytest.approx(2 / 3)


def test_playrate_is_zero_when_previous_position_has_no_games_for_that_tc():
    # Not reachable through the tree builder, but it is the division the code must guard.
    root = ChessData([])
    e4 = ChessData(["e4"], parent=root)
    e4.record_game(180, "white")
    assert e4.get_playrate(180) == 0.0


def test_playrate_per_time_control_is_independent():
    root = ChessData([])
    e4 = ChessData(["e4"], parent=root)
    root.record_game(180, "white")
    root.record_game(180, "white")
    root.record_game(60, "white")
    e4.record_game(180, "white")
    e4.record_game(60, "white")
    assert e4.get_playrate(180) == 0.5
    assert e4.get_playrate(60) == 1.0


def test_move_sequence_is_copied():
    moves = ["e4"]
    data = ChessData(moves)
    moves.append("e5")
    assert data.move_sequence == ["e4"]


def test_unknown_time_control_is_just_another_key():
    data = ChessData([])
    data.record_game(-1, "white")
    assert data.get_plays(-1) == 1
