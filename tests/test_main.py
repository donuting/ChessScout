"""main's helper functions (the interactive prompts are driven by a scripted input())."""
import builtins

import pytest

import main
from tests.conftest import make_games


def feed_inputs(monkeypatch, answers):
    feed = iter(answers)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(feed))


def test_max_moves_accepts_a_value_in_range(monkeypatch):
    feed_inputs(monkeypatch, ["3"])
    assert main.max_moves() == 3


def test_max_moves_reprompts_until_valid(monkeypatch, capsys):
    feed_inputs(monkeypatch, ["", "abc", "0", str(main.MAX_PLIES + 1), "4"])
    assert main.max_moves() == 4
    assert capsys.readouterr().out.count("Please enter a number between") == 4


@pytest.mark.parametrize("edge", [main.MIN_PLIES, main.MAX_PLIES])
def test_max_moves_accepts_the_limits(monkeypatch, edge):
    feed_inputs(monkeypatch, [str(edge)])
    assert main.max_moves() == edge


def test_pick_default_tc_prefers_the_datasets_own_when_present(games):
    assert main.pick_default_tc(games, 60) == 60


def test_pick_default_tc_falls_back_to_the_most_common(games):
    assert main.pick_default_tc(games, 600) == 180
    assert main.pick_default_tc(games, None) == 180


def test_pick_default_tc_none_when_no_games():
    assert main.pick_default_tc(make_games([]), 180) is None


def test_choose_tournaments_skips_the_question_for_a_single_tournament(monkeypatch):
    single = make_games([(["e4"], 180, "white", "AAAAAAAA")])
    feed_inputs(monkeypatch, [])  # any input() call would raise StopIteration
    assert main.choose_tournaments(single) is single


def test_choose_tournaments_blank_keeps_everything(monkeypatch, games):
    feed_inputs(monkeypatch, [""])
    assert len(main.choose_tournaments(games)) == len(games)


def test_choose_tournaments_filters(monkeypatch, games):
    feed_inputs(monkeypatch, ["AAAAAAAA"])
    assert set(main.choose_tournaments(games)["tournament"]) == {"AAAAAAAA"}


def test_choose_tournaments_accepts_commas_and_spaces(monkeypatch, games):
    feed_inputs(monkeypatch, ["AAAAAAAA, BBBBBBBB"])
    assert len(main.choose_tournaments(games)) == len(games)


def test_choose_tournaments_unknown_id_falls_back_to_all(monkeypatch, games, capsys):
    feed_inputs(monkeypatch, ["zzzzzzzz"])
    assert len(main.choose_tournaments(games)) == len(games)
    assert "No games in those tournaments" in capsys.readouterr().out


def test_select_source_invalid_choice_falls_back_to_all_games(monkeypatch):
    loaded = []

    def fake_read_pgn(files):
        loaded.append(files)
        return make_games()

    monkeypatch.setattr(main, "read_pgn", fake_read_pgn)
    feed_inputs(monkeypatch, ["nonsense"])
    _games, tc = main.select_source()
    assert loaded == [main.DATASET_CHOICES[1][0]]
    assert tc == main.DATASET_CHOICES[1][1]


def test_select_source_reports_a_load_error_and_asks_again(monkeypatch, capsys):
    calls = []

    def flaky(files):
        calls.append(files)
        if len(calls) == 1:
            raise FileNotFoundError("missing.pgn")
        return make_games()

    monkeypatch.setattr(main, "read_pgn", flaky)
    feed_inputs(monkeypatch, ["1", "3"])
    _games, tc = main.select_source()
    assert "Could not load games: missing.pgn" in capsys.readouterr().out
    assert calls[1] == main.DATASET_CHOICES[3][0] and tc == main.DATASET_CHOICES[3][1]


def test_select_source_lichess_tournament_path(monkeypatch):
    monkeypatch.setattr(main, "fetch_tournament_games",
                        lambda tournament: make_games([(["e4"], 180, "white", tournament)]))
    feed_inputs(monkeypatch, ["5", "45UeSiXu, tqzGNmOv"])
    games, tc = main.select_source()
    assert sorted(games["tournament"]) == ["45UeSiXu", "tqzGNmOv"]
    assert tc is None


def test_select_source_bad_tournament_input_asks_again(monkeypatch, capsys):
    monkeypatch.setattr(main, "read_pgn", lambda files: make_games())
    feed_inputs(monkeypatch, ["5", "", "1"])
    main.select_source()
    assert "Could not load games: no tournaments given" in capsys.readouterr().out
