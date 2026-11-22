"""services.learning_curve and the learning-curve command."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from chessscout.domain.game import Game
from chessscout.interfaces.cli import app as cli
from chessscout.services.evaluation_players import PlayerPick, player_data
from chessscout.services.evaluation_report import pooled_for
from chessscout.services.learning_curve import learning_curve
from chessscout.storage.moves_table import write_games

START = datetime(2026, 10, 1, tzinfo=timezone.utc)


class NoCounts:
    def __init__(self):
        self.asked = 0

    def count_moves(self, positions, query):
        self.asked += 1
        return {}


def alice(lines):
    games = [Game(moves=line, white="alice", played_at=START + timedelta(days=i)) for i, line in enumerate(lines)]
    return player_data(PlayerPick("alice", "under 1200", 1100, len(games)), games, validation=0.2, test=0.2)


def test_more_history_helps_a_player_who_has_changed_her_mind():
    # She played 1. d4 for years, then switched to 1. e4, which she still plays.
    data = alice([("d4",)] * 6 + [("e4",)] * 14)  # 12 training and 4 validation games before her 4 test games
    points = learning_curve([data], NoCounts(), sizes=[0, 2, 6, None], for_test=True)
    assert [p.games for p in points] == [0, 2, 6, None]
    assert [p.fewer for p in points] == [0, 0, 0, 0]
    top1 = [pooled_for(p.results, "player history alone").top1 for p in points]
    assert top1[0] < 0.1  # no history: a uniform guess
    assert top1[1] == top1[2] == 1.0  # her recent games are all e4
    assert top1[3] == 1.0  # all 16 earlier games: 10 e4 against 6 d4
    loss = [pooled_for(p.results, "player history + popularity").log_loss for p in points]
    assert loss[1] > loss[2]  # more of the same games: more confident


def test_counts_players_with_fewer_games_and_works_priors_out_once():
    counts = NoCounts()
    points = learning_curve([alice([("e4",)] * 10)], counts, sizes=[3, 6, 20])
    assert [p.fewer for p in points] == [0, 0, 1]  # 6 training games
    assert list(points[0].results[0].evaluations) == ["player history alone", "player history + popularity"]
    three_sizes = counts.asked
    learning_curve([alice([("e4",)] * 10)], counts, sizes=[3])
    assert counts.asked == 2 * three_sizes  # one size asks as many lookups as three: the prior is reused


def test_learning_curve_command(monkeypatch, tmp_path, capsys):
    september = datetime(2026, 9, 1, tzinfo=timezone.utc)
    write_games(str(tmp_path / "population"), [Game(moves=("e4", "e5"), played_at=september)] * 3, 20)
    (tmp_path / "players.csv").write_text("name,band,rating,games\nalice,under 1200,1100,5\n", encoding="utf-8")
    games = [Game(moves=("e4", "e5", "Nf3"), white="alice", black="bob", game_id=f"g{i:07d}",
                  played_at=september + timedelta(days=10 + i)) for i in range(20)]
    monkeypatch.setattr(cli.evaluation_players, "fetch_players_games",
                        lambda picks, cache_dir, on_player: cli.evaluation_players.Fetched({"alice": games}, {}))
    out = tmp_path / "curve.json"
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["learning-curve", "--players", str(tmp_path / "players.csv"), "--games", str(tmp_path / "games.csv"),
                  "--population", str(tmp_path / "population"), "--validation", "--sizes", "0,5,all",
                  "--out", str(out)])
    assert exit_info.value.code == 0
    printed = capsys.readouterr().out
    assert "player history + popularity, on 6 validation moves of 1 players" in printed
    assert "TOP-1 MOVES 1-5" in printed
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["moves_scored"] == "validation"
    assert [s["games"] for s in saved["sizes"]] == [0, 5, None]
    assert saved["sizes"][2]["overall"]["player history alone"]["top1"] == 1.0


def test_learning_curve_command_checks_the_sizes(tmp_path, capsys):
    write_games(str(tmp_path / "population"), [Game(moves=("e4",))], 20)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["learning-curve", "--population", str(tmp_path / "population"), "--sizes", "10,lots"])
    assert exit_info.value.code == 1
    assert "--sizes must be whole numbers" in capsys.readouterr().err
