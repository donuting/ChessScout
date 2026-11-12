"""GameStats: counting, rates, and the zero-division / missing-time-control paths."""
from chessscout.stats import GameStats


def test_empty_stats_have_no_plays_and_zero_rates():
    data = GameStats()
    assert data.time_controls == []
    assert data.get_plays(180) == 0
    assert data.get_winrate("white", 180) == 0.0


def test_record_game_counts_per_time_control():
    data = GameStats()
    data.record_game(180, "white")
    data.record_game(180, "black")
    data.record_game(60, "draw")
    assert data.time_controls == [60, 180]
    assert data.get_plays(180) == 2
    assert data.get_plays(60) == 1
    assert data.get_winrate("white", 180) == 0.5
    assert data.get_winrate("draw", 60) == 1.0


def test_missing_time_control_returns_zero_instead_of_raising():
    data = GameStats()
    data.record_game(180, "white")
    assert data.get_plays(300) == 0
    assert data.get_winrate("white", 300) == 0.0


def test_unknown_winner_string_returns_zero():
    data = GameStats()
    data.record_game(180, "white")
    assert data.get_winrate("nobody", 180) == 0.0


def test_unfinished_games_count_as_plays_but_not_wins():
    data = GameStats()
    data.record_game(180, "white")
    data.record_game(180, "N/A")
    assert data.get_plays(180) == 2
    assert data.get_winrate("white", 180) == 0.5
    assert data.get_winrate("black", 180) == 0.0
    assert data.get_winrate("draw", 180) == 0.0


def test_unknown_time_control_is_just_another_key():
    data = GameStats()
    data.record_game(-1, "white")
    assert data.get_plays(-1) == 1
