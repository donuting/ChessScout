"""interfaces.cli.app: the helper functions."""
import sys

import pytest

from chessscout.domain.errors import GameSourceError
from chessscout.interfaces.cli import app as cli
from tests.conftest import make_games


def test_no_command_prints_the_help(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main([])
    assert stopped.value.code == 0
    assert "scout" in capsys.readouterr().out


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
