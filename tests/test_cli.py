"""interfaces.cli.app: the helper functions (the interactive prompts are driven by a scripted input())."""
import builtins
import os
import subprocess
import sys

import pytest

from chessscout.domain.errors import GameSourceError
from chessscout.interfaces.cli import app as cli
from tests.conftest import make_games


def feed_inputs(monkeypatch, answers):
    feed = iter(answers)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(feed))


def test_max_moves_accepts_a_value_in_range(monkeypatch):
    feed_inputs(monkeypatch, ["3"])
    assert cli.max_moves() == 3


def test_max_moves_reprompts_until_valid(monkeypatch, capsys):
    feed_inputs(monkeypatch, ["", "abc", "0", str(cli.MAX_PLIES + 1), "4"])
    assert cli.max_moves() == 4
    assert capsys.readouterr().out.count("Please enter a number between") == 4


@pytest.mark.parametrize("edge", [cli.MIN_PLIES, cli.MAX_PLIES])
def test_max_moves_accepts_the_limits(monkeypatch, edge):
    feed_inputs(monkeypatch, [str(edge)])
    assert cli.max_moves() == edge


def test_load_openings_without_the_files_warns_and_carries_on(monkeypatch, capsys):
    def missing(plies):
        raise FileNotFoundError("a.tsv")

    monkeypatch.setattr(cli, "opening_names", missing)
    assert cli.load_openings(5) == {}
    assert "Opening names are not available" in capsys.readouterr().out


def test_choose_tournaments_skips_the_question_for_a_single_tournament(monkeypatch):
    single = make_games([(["e4"], 180, "white", "AAAAAAAA")])
    feed_inputs(monkeypatch, [])  # any input() call would raise StopIteration
    assert cli.choose_tournaments(single) is single


def test_choose_tournaments_blank_keeps_everything(monkeypatch, games):
    feed_inputs(monkeypatch, [""])
    assert len(cli.choose_tournaments(games)) == len(games)


def test_choose_tournaments_filters(monkeypatch, games):
    feed_inputs(monkeypatch, ["AAAAAAAA"])
    assert {game.tournament for game in cli.choose_tournaments(games)} == {"AAAAAAAA"}


def test_choose_tournaments_accepts_commas_and_spaces(monkeypatch, games):
    feed_inputs(monkeypatch, ["AAAAAAAA, BBBBBBBB"])
    assert len(cli.choose_tournaments(games)) == len(games)


def test_choose_tournaments_unknown_id_falls_back_to_all(monkeypatch, games, capsys):
    feed_inputs(monkeypatch, ["zzzzzzzz"])
    assert len(cli.choose_tournaments(games)) == len(games)
    assert "No games in those tournaments" in capsys.readouterr().out


def test_select_source_reads_the_given_pgn_files(monkeypatch):
    loaded = []

    def fake_read_pgn(files):
        loaded.append(files)
        return make_games()

    monkeypatch.setattr(cli.game_service, "load_pgn_files", fake_read_pgn)
    feed_inputs(monkeypatch, ["1", 'mine.pgn, "folder with spaces/other (1).pgn"'])
    cli.select_source()
    assert loaded == [["mine.pgn", "folder with spaces/other (1).pgn"]]


def test_select_source_invalid_choice_asks_again(monkeypatch, capsys):
    monkeypatch.setattr(cli.game_service, "load_pgn_files", lambda files: make_games())
    feed_inputs(monkeypatch, ["nonsense", "1", "mine.pgn"])
    cli.select_source()
    assert "Invalid choice." in capsys.readouterr().out


def test_select_source_with_no_files_asks_again(monkeypatch, capsys):
    monkeypatch.setattr(cli.game_service, "load_pgn_files", lambda files: make_games())
    feed_inputs(monkeypatch, ["1", " , ", "1", "mine.pgn"])
    cli.select_source()
    assert "Could not load games: no files given" in capsys.readouterr().out


def test_select_source_reports_a_missing_file_and_asks_again(monkeypatch, capsys, tmp_path):
    good = tmp_path / "good.pgn"
    good.write_text('[Result "1-0"]\n\n1. e4 1-0\n', encoding="utf-8")
    feed_inputs(monkeypatch, ["1", str(tmp_path / "missing.pgn"), "1", str(good)])
    games = cli.select_source()
    assert "Could not load games:" in capsys.readouterr().out
    assert len(games) == 1


def test_select_source_lichess_tournament_path(monkeypatch):
    monkeypatch.setattr(cli.game_service, "download_tournament",
                        lambda tournament: make_games([(["e4"], 180, "white", tournament)]))
    feed_inputs(monkeypatch, ["2", "45UeSiXu, tqzGNmOv"])
    games = cli.select_source()
    assert isinstance(games, list)
    assert [game.tournament for game in games] == ["45UeSiXu", "tqzGNmOv"]


def test_select_source_lichess_user_path(monkeypatch):
    calls = []

    def fake_fetch(username, count, speeds):
        calls.append((username, count, speeds))
        return make_games()

    monkeypatch.setattr(cli.game_service, "download_user_games", fake_fetch)
    feed_inputs(monkeypatch, ["3", "someone", "", "blitz"])
    cli.select_source()
    assert calls == [("someone", 500, "blitz")]


def test_select_source_reports_a_source_error_and_asks_again(monkeypatch, capsys):
    def failing(tournament):
        raise GameSourceError("Lichess returned HTTP 500.")

    monkeypatch.setattr(cli.game_service, "download_tournament", failing)
    monkeypatch.setattr(cli.game_service, "load_pgn_files", lambda files: make_games())
    feed_inputs(monkeypatch, ["2", "45UeSiXu", "1", "mine.pgn"])
    cli.select_source()
    assert "Could not load games: Lichess returned HTTP 500." in capsys.readouterr().out


def test_main_runs_end_to_end_from_a_pgn_file(monkeypatch, capsys, tmp_path):
    pgn = tmp_path / "games.pgn"
    pgn.write_text('[TimeControl "300+0"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n\n'
                   '[TimeControl "300+0"]\n[Result "0-1"]\n\n1. d4 d5 0-1\n', encoding="utf-8")
    feed_inputs(monkeypatch, ["4", "1", str(pgn), "cd e4", "stats", "exit"])
    cli.main([])
    out = capsys.readouterr().out
    assert "Loaded 2 games." in out
    assert "Chosen Timecontrol: 300" in out
    assert "PLAYS: 1" in out


def test_tree_prints_when_output_is_piped_with_a_legacy_encoding(tmp_path):
    """Regression: on Windows, piped output is cp1252, and printing the tree's lines crashed."""
    (tmp_path / "games.pgn").write_text('[TimeControl "300+0"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n', encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "chessscout"], input="4\n1\ngames.pgn\ntree\nexit\n",
                            capture_output=True, encoding="utf-8", cwd=tmp_path, timeout=60,
                            env={**os.environ, "PYTHONIOENCODING": "cp1252"})
    assert result.returncode == 0, result.stderr
    assert "╚══ e4" in result.stdout


@pytest.mark.parametrize("interrupt", [EOFError(), KeyboardInterrupt()])
def test_main_leaves_quietly_when_input_ends(monkeypatch, interrupt):
    def stop(prompt=""):
        raise interrupt

    monkeypatch.setattr(builtins, "input", stop)
    cli.main([])  # must simply return


def test_build_table_command(tmp_path, capsys):
    pgn = tmp_path / "games.pgn"
    pgn.write_text('[TimeControl "300+0"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n\n'
                   '[TimeControl "300+0"]\n[Result "0-1"]\n\n1. d4 d5 0-1\n', encoding="utf-8")
    out = str(tmp_path / "moves")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["build-table", str(pgn), "--out", out, "--max-plies", "4"])
    assert exit_info.value.code == 0
    assert "Wrote 6 rows from 2 games" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exit_info:  # the table is there now
        cli.main(["build-table", str(pgn), "--out", out])
    assert exit_info.value.code == 1
    assert "already has data" in capsys.readouterr().err


def test_pick_players_command(tmp_path, capsys):
    pgn = tmp_path / "games.pgn"
    pgn.write_text("".join(f'[White "alice"]\n[Black "opponent{i}"]\n[WhiteElo "1650"]\n[BlackElo "1500"]\n\n1. e4 1-0\n\n'
                           for i in range(5)), encoding="utf-8")
    out = tmp_path / "evaluation" / "players.csv"
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["pick-players", str(pgn), "--out", str(out)])
    assert exit_info.value.code == 0
    assert "1600-1999      1  alice" in capsys.readouterr().out
    assert out.read_text(encoding="utf-8").splitlines() == ["name,band,rating,games", "alice,1600-1999,1650,5"]


def test_pick_players_reports_a_missing_file(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["pick-players", str(tmp_path / "missing.pgn"), "--out", str(tmp_path / "p.csv")])
    assert exit_info.value.code == 1
    assert "Could not pick players" in capsys.readouterr().err


def test_select_source_opens_a_moves_table(monkeypatch, tmp_path):
    from chessscout.storage.moves_table import write_games
    write_games(str(tmp_path / "moves"), make_games(), 5)
    feed_inputs(monkeypatch, ["4", str(tmp_path / "moves")])
    assert cli.select_source() == str(tmp_path / "moves")


def test_select_source_rejects_a_folder_without_a_table(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli.game_service, "load_pgn_files", lambda files: make_games())
    feed_inputs(monkeypatch, ["4", str(tmp_path / "empty"), "1", "mine.pgn"])
    cli.select_source()
    assert "Could not load games: no moves table in" in capsys.readouterr().out


def test_main_explores_a_table_built_with_build_table(monkeypatch, capsys, tmp_path):
    pgn = tmp_path / "games.pgn"
    pgn.write_text('[TimeControl "300+0"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n\n'
                   '[TimeControl "300+0"]\n[Result "0-1"]\n\n1. e4 c5 0-1\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["build-table", str(pgn), "--out", str(tmp_path / "moves")])
    feed_inputs(monkeypatch, ["4", "4", str(tmp_path / "moves"), "cd e4", "ls", "exit"])
    cli.main([])
    out = capsys.readouterr().out
    assert "e5" in out and "c5" in out and "50.0%" in out


def evaluation_setup(tmp_path):
    from datetime import datetime, timedelta, timezone

    from chessscout.domain.game import Game
    from chessscout.storage.moves_table import write_games
    september = datetime(2026, 9, 1, tzinfo=timezone.utc)
    write_games(str(tmp_path / "population"), [Game(moves=("e4", "e5"), played_at=september)] * 3, 20)
    (tmp_path / "players.csv").write_text("name,band,rating,games\nalice,under 1200,1100,5\n", encoding="utf-8")
    return [Game(moves=("e4", "e5", "Nf3"), white="alice", black="bob", game_id=f"g{i:07d}",
                 played_at=september + timedelta(days=10 + i)) for i in range(20)]


def test_evaluate_downloads_pins_and_scores(monkeypatch, tmp_path, capsys):
    import json

    games = evaluation_setup(tmp_path)
    monkeypatch.setattr(cli.evaluation_players, "fetch_players_games",
                        lambda picks, cache_dir, on_player: cli.evaluation_players.Fetched({"alice": games}, {}))
    args = ["evaluate", "--players", str(tmp_path / "players.csv"), "--games", str(tmp_path / "games.csv"),
            "--population", str(tmp_path / "population"), "--out", str(tmp_path / "results.json")]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "All 6 test moves of 1 players" in out and "player history + popularity" in out
    assert "top-1: " in out and "95% range" in out
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert results["moves_scored"] == "test" and results["overall"]["player history + popularity"]["top1"] == 1.0
    assert "network" not in results["overall"] and results["network"] is None
    assert (tmp_path / "games.csv").read_text(encoding="utf-8").count("alice,") == 20

    # A second run loads the pinned games by id instead of downloading recent ones.
    loaded = []
    monkeypatch.setattr(cli.evaluation_players, "load_pinned_games",
                        lambda pinned, cache: loaded.append(pinned) or {"alice": games})
    with pytest.raises(SystemExit):
        cli.main(args + ["--validation"])
    assert len(loaded[0]["alice"]) == 20
    assert "All 6 validation moves" in capsys.readouterr().out


def test_evaluate_needs_a_population_table(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["evaluate", "--population", str(tmp_path / "missing")])
    assert exit_info.value.code == 1
    assert "No moves table" in capsys.readouterr().err


def test_export_training_writes_and_reports(tmp_path, capsys):
    from chessscout.storage.moves_table import write_games
    write_games(str(tmp_path / "moves"), make_games(), max_plies=5)
    out = str(tmp_path / "training")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["export-training", "--population", str(tmp_path / "moves"), "--out", out])
    assert exit_info.value.code == 0
    assert "Wrote 13 examples from 7 games" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["export-training", "--population", str(tmp_path / "moves"), "--out", out])
    assert exit_info.value.code == 1
    assert "already has data" in capsys.readouterr().err


def test_export_training_needs_a_population_table(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["export-training", "--population", str(tmp_path / "missing")])
    assert exit_info.value.code == 1
    assert "No moves table" in capsys.readouterr().err


@pytest.mark.parametrize("command", [["scout", "someone"], ["serve"]])
@pytest.mark.parametrize("count", ["0", "-5", "many"])
def test_max_games_must_be_a_whole_number_from_one(command, count, capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(command + ["--max-games", count])
    assert stopped.value.code == 2
    assert "must be a whole number from 1" in capsys.readouterr().err
