"""services.evaluation_players: picking the test players, saving them, and getting their games."""
from datetime import datetime, timedelta, timezone

import pytest

from chessscout.domain.game import Game
from chessscout.ingest.lichess import LichessError
from chessscout.services.evaluation_players import (SPEEDS, PlayerPick, after_population, fetch_players_games,
                                                     baseline_predictors, pick_players, player_history,
                                                     player_data, rating_band, read_players, read_sample,
                                                     write_players)


def games_of(name: str, rating: int, count: int, title=None) -> list[Game]:
    return [Game(white=name, black=f"{name}-opponent{i}", white_rating=rating, black_rating=1500, white_title=title)
            for i in range(count)]


SAMPLE = (games_of("Alice", 1100, 6) + games_of("bob", 1500, 6) + games_of("Carol", 1550, 6)
          + games_of("dave", 2500, 6) + games_of("engine", 2600, 6, title="BOT") + games_of("quiet", 1500, 2))


def test_rating_bands_cover_every_rating():
    assert [rating_band(r) for r in (0, 1599, 1600, 2399, 3500)] == [
        "under 1200", "1200-1599", "1600-1999", "2000-2399", "2400+"]


def test_players_are_picked_by_band_without_bots_or_rarely_seen_players():
    picks = pick_players(SAMPLE, per_band=5, min_games=5)
    assert [(p.name, p.band, p.rating, p.games) for p in picks] == [
        ("Alice", "under 1200", 1100, 6), ("bob", "1200-1599", 1500, 6), ("Carol", "1200-1599", 1550, 6),
        ("dave", "2400+", 2500, 6)]


def test_a_player_who_was_ever_a_bot_is_left_out():
    sample = games_of("sneaky", 1500, 5) + games_of("sneaky", 1500, 1, title="BOT")
    assert "sneaky" not in [p.name for p in pick_players(sample, min_games=1)]


def test_names_are_matched_ignoring_case():
    sample = games_of("Alice", 1100, 3) + games_of("ALICE", 1100, 3)
    assert [(p.name, p.games) for p in pick_players(sample, min_games=5)] == [("Alice", 6)]


def test_picks_are_random_but_repeatable():
    sample = [game for i in range(30) for game in games_of(f"player{i:02d}", 1500, 5)]
    first = pick_players(sample, per_band=5, seed=1)
    assert len(first) == 5
    assert first == pick_players(sample, per_band=5, seed=1)
    assert first != pick_players(sample, per_band=5, seed=2)
    assert [p.name for p in first] == sorted(p.name for p in first)


def test_players_are_saved_and_read_back(tmp_path):
    picks = pick_players(SAMPLE, min_games=5)
    write_players(str(tmp_path / "players.csv"), picks)
    assert read_players(str(tmp_path / "players.csv")) == picks


def test_read_sample_keeps_headers_only(tmp_path):
    path = tmp_path / "games.pgn"
    path.write_text('[White "alice"]\n[WhiteElo "1500"]\n[WhiteTitle "BOT"]\n\n1. e4 e5 1-0\n\n'
                    '[White "bob"]\n[Variant "Chess960"]\n\n1. e4 1-0\n\n'
                    '[White "carol"]\n\n1. d4 1-0\n\n', encoding="utf-8")
    games = list(read_sample([str(path)]))
    assert [(g.white, g.white_rating, g.white_title, g.moves) for g in games] == [
        ("alice", 1500, "BOT", ()), ("carol", None, None, ())]
    assert len(list(read_sample([str(path)], max_games=1))) == 1


def test_fetching_reports_players_that_fail_and_carries_on():
    calls = []

    def fetch(name, max_games, speeds, cache_dir, update):
        calls.append((name, max_games, speeds, cache_dir, update))
        if name == "gone":
            raise LichessError("Lichess couldn't find that tournament or user (HTTP 404).")
        return [Game(white=name)]

    seen = []
    picks = [PlayerPick("alice", "under 1200", 1100, 6), PlayerPick("gone", "2400+", 2500, 6)]
    fetched = fetch_players_games(picks, 300, "cache", on_player=lambda pick, n: seen.append((pick.name, n)),
                                  fetch=fetch)
    assert list(fetched.games) == ["alice"] and "HTTP 404" in fetched.failed["gone"]
    assert calls[0] == ("alice", 300, SPEEDS, "cache", True)
    assert seen == [("alice", 1)]


def test_player_data_splits_by_date_and_takes_the_players_moves():
    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    games = [Game(moves=("e4", "e5", "Nf3"), white="alice", played_at=start + timedelta(days=i), game_id=f"g{i}")
             for i in range(10)]
    data = player_data(PlayerPick("alice", "under 1200", 1100, 6), games, validation=0.2, test=0.2)
    assert (len(data.split.train), len(data.split.validation), len(data.split.test)) == (6, 2, 2)
    assert [e.move for e in data.test] == ["e4", "Nf3", "e4", "Nf3"]
    assert len(data.validation) == 4


@pytest.mark.parametrize("per_band", [0, 1])
def test_per_band_limits_the_picks(per_band):
    assert len(pick_players(SAMPLE, per_band=per_band, min_games=5)) == per_band * 3


def test_only_players_tested_after_the_population_are_kept():
    start = datetime(2026, 10, 1, tzinfo=timezone.utc)

    def data_from(first_day):
        games = [Game(moves=("e4",), white="alice", played_at=start + timedelta(days=first_day + i)) for i in range(10)]
        return player_data(PlayerPick("alice", "under 1200", 1100, 6), games, validation=0.2, test=0.2)

    early, late = data_from(-10), data_from(0)  # tuning games start on 25 September and 7 October
    kept, dropped = after_population([early, late], start)
    assert (kept, dropped) == ([late], [early])
    assert after_population([early], None) == ([early], [])


def test_player_history_only_counts_earlier_games():
    import chess
    from chessscout.domain.position import position_hash
    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    games = [Game(moves=(move,), white="alice", played_at=start + timedelta(days=i))
             for i, move in enumerate(["e4"] * 6 + ["d4"] * 2 + ["c4"] * 2)]
    data = player_data(PlayerPick("alice", "under 1200", 1100, 6), games, validation=0.2, test=0.2)
    here = position_hash(chess.Board())
    assert player_history(data)[here] == {"e4": 6}
    assert player_history(data, for_test=True)[here] == {"e4": 6, "d4": 2}


def test_baseline_predictors_learn_only_from_earlier_games():
    import chess
    from chessscout.models.base import Situation
    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    games = [Game(moves=(move,), white="alice", played_at=start + timedelta(days=i))
             for i, move in enumerate(["e4"] * 6 + ["d4"] * 2 + ["c4"] * 2)]
    data = player_data(PlayerPick("alice", "under 1200", 1100, 6), games, validation=0.2, test=0.2)
    queries = []

    class NoCounts:
        def count_moves(self, positions, query):
            queries.append(query)
            return {}

    predictors = baseline_predictors(NoCounts(), data, for_test=True)
    assert [p.name for p in predictors] == ["uniform", "popularity", "popularity, similar rating",
                                            "player history alone", "player history + popularity"]
    personal = predictors[-1].predict(Situation(chess.Board())).probabilities
    assert personal["e4"] > personal["d4"] > personal["c4"]  # c4 only came in the test games
    assert queries and all(q.played_before == data.split.test_start for q in queries)


def test_pinned_games_are_saved_and_loaded_by_id(tmp_path):
    from chessscout.services.evaluation_players import load_pinned_games, read_pinned_games, write_pinned_games
    played = datetime(2026, 10, 1, tzinfo=timezone.utc)
    games = {"alice": [Game(game_id="aaaaaaaa", played_at=played), Game(game_id="bbbbbbbb")],
             "bob": [Game(game_id="cccccccc")]}
    write_pinned_games(str(tmp_path / "games.csv"), games)
    pinned = read_pinned_games(str(tmp_path / "games.csv"))
    assert pinned == {"alice": ["aaaaaaaa", "bbbbbbbb"], "bob": ["cccccccc"]}
    asked = []

    def fetch(ids, cache_dir):
        asked.append(ids)
        return [Game(game_id=i) for i in ids if i != "bbbbbbbb"]  # one game Lichess no longer has

    loaded = load_pinned_games(pinned, "cache", fetch=fetch)
    assert {p: [g.game_id for g in gs] for p, gs in loaded.items()} == {"alice": ["aaaaaaaa"], "bob": ["cccccccc"]}
    assert asked == [["aaaaaaaa", "bbbbbbbb", "cccccccc"]]


def test_a_game_without_an_id_cannot_be_pinned(tmp_path):
    from chessscout.services.evaluation_players import write_pinned_games
    with pytest.raises(ValueError):
        write_pinned_games(str(tmp_path / "games.csv"), {"alice": [Game()]})


def test_player_history_can_keep_only_the_most_recent_games():
    import chess
    from chessscout.domain.position import position_hash
    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    games = [Game(moves=(move,), white="alice", played_at=start + timedelta(days=i))
             for i, move in enumerate(["e4"] * 4 + ["d4"] * 2 + ["c4"] * 2 + ["Nf3"] * 2)]
    data = player_data(PlayerPick("alice", "under 1200", 1100, 6), games, validation=0.2, test=0.2)
    here = position_hash(chess.Board())
    assert player_history(data, games=3)[here] == {"e4": 1, "d4": 2}  # the last 3 of her 6 training games
    assert player_history(data, games=100)[here] == {"e4": 4, "d4": 2}
    assert player_history(data, games=0) == {}
    assert player_history(data, for_test=True, games=2)[here] == {"c4": 2}  # her validation games are the latest
