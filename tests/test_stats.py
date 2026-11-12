"""GameStats: counting, rates, and the zero-division / missing-time-control paths."""
from chessscout.domain.game import Result
from chessscout.services.stats import GameStats


def test_empty_stats_have_no_plays_and_zero_rates():
    data = GameStats()
    assert data.time_controls == []
    assert data.get_plays(180) == 0
    assert data.get_winrate(Result.WHITE, 180) == 0.0


def test_record_game_counts_per_time_control():
    data = GameStats()
    data.record_game(180, Result.WHITE)
    data.record_game(180, Result.BLACK)
    data.record_game(60, Result.DRAW)
    assert data.time_controls == [60, 180]
    assert data.get_plays(180) == 2
    assert data.get_plays(60) == 1
    assert data.get_winrate(Result.WHITE, 180) == 0.5
    assert data.get_winrate(Result.DRAW, 60) == 1.0


def test_missing_time_control_returns_zero_instead_of_raising():
    data = GameStats()
    data.record_game(180, Result.WHITE)
    assert data.get_plays(300) == 0
    assert data.get_winrate(Result.WHITE, 300) == 0.0


def test_unfinished_games_count_as_plays_but_not_wins():
    data = GameStats()
    data.record_game(180, Result.WHITE)
    data.record_game(180, None)
    assert data.get_plays(180) == 2
    assert data.get_winrate(Result.WHITE, 180) == 0.5
    assert data.get_winrate(Result.BLACK, 180) == 0.0
    assert data.get_winrate(Result.DRAW, 180) == 0.0


def test_games_with_no_time_control_are_counted_but_not_listed():
    data = GameStats()
    data.record_game(None, Result.WHITE)
    data.record_game(60, Result.WHITE)
    assert data.get_plays(None) == 1
    assert data.time_controls == [60]
