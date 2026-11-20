"""services.fine_tuning and the fine-tune command. Skipped without PyTorch."""
import json
import math
import sys
from datetime import datetime, timedelta, timezone

import chess
import pytest

torch = pytest.importorskip("torch")

from chessscout.domain.game import Game  # noqa: E402
from chessscout.interfaces.cli import app as cli  # noqa: E402
from chessscout.models.base import Situation  # noqa: E402
from chessscout.models.neural import MoveNet, NetConfig, NeuralPredictor, save_net  # noqa: E402
from chessscout.services import fine_tuning  # noqa: E402
from chessscout.services.evaluation import player_examples  # noqa: E402
from chessscout.services.evaluation_players import PlayerPick, earlier_games, player_data  # noqa: E402
from chessscout.services.evaluation_report import pooled_for  # noqa: E402
from chessscout.storage.moves_table import write_games  # noqa: E402

START = datetime(2026, 10, 1, tzinfo=timezone.utc)


def alice(count=20, line=("a4", "e5", "h4")):
    games = [Game(moves=line, white="alice", black="bob", game_id=f"g{i:07d}", played_at=START + timedelta(days=i))
             for i in range(count)]
    return player_data(PlayerPick("alice", "under 1200", 1100, count), games, validation=0.2, test=0.2), games


def untrained():
    torch.manual_seed(0)
    return MoveNet(NetConfig(8, 1))


def test_training_moves_are_the_moves_played():
    data, _ = alice()
    examples = player_examples(earlier_games(data), "alice")
    planes, targets = fine_tuning.training_moves(examples)
    assert planes.shape == (len(examples), 18, 8, 8)
    assert targets[0].item() == chess.A2 * 64 + chess.A4  # 1. a4
    assert targets[1].item() == chess.H2 * 64 + chess.H4  # 2. h4, as she's White


def test_fine_tuning_learns_her_habit_and_leaves_the_network_alone():
    data, _ = alice()
    net = untrained()
    before = [p.detach().clone() for p in net.parameters()]
    planes, targets = fine_tuning.training_moves(player_examples(earlier_games(data), "alice"))
    start = Situation(chess.Board())
    chances = {}
    for passes, tuned in fine_tuning.fine_tune(net, planes, targets, 1e-2, [5, 1], batch_size=4):
        chances[passes] = NeuralPredictor(tuned).predict(start).probabilities["a4"]
    assert list(chances) == [1, 5]  # in increasing order
    untuned = NeuralPredictor(net).predict(start).probabilities["a4"]
    assert untuned < chances[1] < chances[5]
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters()))


def test_fine_tuning_only_the_head_keeps_the_body():
    data, _ = alice()
    net = untrained()
    planes, targets = fine_tuning.training_moves(player_examples(earlier_games(data), "alice"))
    _, tuned = next(fine_tuning.fine_tune(net, planes, targets, 1e-2, [1], layers="head", batch_size=4))
    assert all(torch.equal(a, b) for a, b in zip(net.stem.parameters(), tuned.stem.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(net.blocks.parameters(), tuned.blocks.parameters()))
    assert not torch.equal(net.head.weight, tuned.head.weight)
    with pytest.raises(ValueError):
        next(fine_tuning.fine_tune(net, planes, targets, 1e-2, [1], layers="most"))


def test_score_fine_tuning_compares_every_setting_with_the_network():
    data, _ = alice()
    results = fine_tuning.score_fine_tuning([data], untrained(), [1e-3, 1e-2], [1, 3], batch_size=4)
    names = list(results[0].evaluations)
    assert names[:2] == ["network", "player history + network"]
    assert len(names) == 2 + 2 * 2 * 2
    settings = fine_tuning.FineTuneSettings(1e-2, 3, batch_size=4)
    assert fine_tuning.fine_tuned_name(settings) in names and fine_tuning.history_name(settings) in names
    network = pooled_for(results, "network")
    tuned = pooled_for(results, fine_tuning.fine_tuned_name(settings))
    assert network.examples == tuned.examples == len(data.validation)
    assert tuned.log_loss < network.log_loss  # she always plays the same moves


def test_fine_tune_command(monkeypatch, tmp_path, capsys):
    september = datetime(2026, 9, 1, tzinfo=timezone.utc)
    write_games(str(tmp_path / "population"), [Game(moves=("e4", "e5"), played_at=september)] * 3, 20)
    (tmp_path / "players.csv").write_text("name,band,rating,games\nalice,under 1200,1100,5\n", encoding="utf-8")
    _, games = alice()
    monkeypatch.setattr(cli.evaluation_players, "fetch_players_games",
                        lambda picks, cache_dir, on_player: cli.evaluation_players.Fetched({"alice": games}, {}))
    save_net(str(tmp_path / "net.pt"), untrained())
    out = tmp_path / "tuned.json"
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fine-tune", "--players", str(tmp_path / "players.csv"), "--games", str(tmp_path / "games.csv"),
                  "--population", str(tmp_path / "population"), "--network", str(tmp_path / "net.pt"),
                  "--validation", "--learning-rates", "1e-3,1e-2", "--passes", "2", "--layers", "all,head",
                  "--batch-size", "4", "--out", str(out)])
    assert exit_info.value.code == 0
    printed = capsys.readouterr().out
    assert "at 4 settings" in printed and "the lowest log loss, against player history + network" in printed
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["moves_scored"] == "validation" and saved["best"].startswith("player history + fine-tuned")
    assert len(saved["overall"]) == 2 + 4 * 2
    assert not math.isnan(saved["best_against_player history + network"]["log_loss"]["value"])


@pytest.mark.parametrize("option", [["--passes", "0"], ["--learning-rates", "fast"], ["--layers", "most"]])
def test_fine_tune_command_checks_its_settings(tmp_path, capsys, option):
    write_games(str(tmp_path / "population"), [Game(moves=("e4",))], 20)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fine-tune", "--population", str(tmp_path / "population")] + option)
    assert exit_info.value.code == 1
    assert "--learning-rates must be" in capsys.readouterr().err


def test_fine_tune_command_without_pytorch(monkeypatch, tmp_path, capsys):
    write_games(str(tmp_path / "population"), [Game(moves=("e4",))], 20)
    monkeypatch.setitem(sys.modules, "chessscout.services.fine_tuning", None)
    monkeypatch.delattr("chessscout.services.fine_tuning", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fine-tune", "--population", str(tmp_path / "population")])
    assert exit_info.value.code == 1
    assert "needs PyTorch" in capsys.readouterr().err


def test_docstring_examples():
    import doctest
    result = doctest.testmod(fine_tuning)
    assert result.attempted and not result.failed
