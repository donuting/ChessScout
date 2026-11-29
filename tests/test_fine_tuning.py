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


def test_score_fine_tuning_tries_each_history_strength():
    data, _ = alice()
    results = fine_tuning.score_fine_tuning([data], untrained(), [1e-2], [1], batch_size=4, tuned_strengths=[0.5, 4])
    settings = fine_tuning.FineTuneSettings(1e-2, 1, batch_size=4)
    assert list(results[0].evaluations) == ["network", "player history + network", fine_tuning.fine_tuned_name(settings),
                                            fine_tuning.history_name(settings, 0.5),
                                            fine_tuning.history_name(settings, 4)]


def test_fine_tuned_predictors_learn_only_from_the_most_recent_games():
    # Her earliest games open 1. a4, and the most recent 1. h4.
    early = [Game(moves=("a4", "e5"), white="alice", black="bob", game_id=f"a{i:06d}",
                  played_at=START + timedelta(days=i)) for i in range(10)]
    late = [Game(moves=("h4", "e5"), white="alice", black="bob", game_id=f"h{i:06d}",
                 played_at=START + timedelta(days=10 + i)) for i in range(5)]
    data = player_data(PlayerPick("alice", "under 1200", 1100, 15), early + late, validation=0.0, test=0.0)
    net = untrained()
    start = Situation(chess.Board())
    untuned = NeuralPredictor(net).predict(start).probabilities

    def chances(games):
        return [p.predict(start).probabilities for p in
                fine_tuning.fine_tuned_predictors(net, data, 1e-2, [3, 1], games=games, batch_size=2)]

    none = chances(0)
    assert [p == untuned for p in none] == [True, True]
    one, three = chances(5)
    assert untuned["h4"] < one["h4"] < three["h4"]  # copies: the later passes didn't change the first
    assert three["a4"] < untuned["a4"]
    assert chances(None)[1]["a4"] > three["a4"]
    names = [p.name for p in fine_tuning.fine_tuned_predictors(net, data, 1e-2, [3, 1], games=5, batch_size=2)]
    assert names == [fine_tuning.fine_tuned_name(fine_tuning.FineTuneSettings(1e-2, n, batch_size=2)) for n in (1, 3)]


def test_learning_curve_command_fine_tunes_at_each_size(monkeypatch, tmp_path, capsys):
    september = datetime(2026, 9, 1, tzinfo=timezone.utc)
    write_games(str(tmp_path / "population"), [Game(moves=("e4", "e5"), played_at=september)] * 3, 20)
    (tmp_path / "players.csv").write_text("name,band,rating,games\nalice,under 1200,1100,5\n", encoding="utf-8")
    _, games = alice()
    monkeypatch.setattr(cli.evaluation_players, "fetch_players_games",
                        lambda picks, cache_dir, on_player: cli.evaluation_players.Fetched({"alice": games}, {}))
    save_net(str(tmp_path / "net.pt"), untrained())
    out = tmp_path / "curve.json"
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["learning-curve", "--players", str(tmp_path / "players.csv"), "--games", str(tmp_path / "games.csv"),
                  "--population", str(tmp_path / "population"), "--network", str(tmp_path / "net.pt"),
                  "--validation", "--sizes", "0,5", "--fine-tune", "1,2", "--learning-rate", "1e-2",
                  "--batch-size", "4", "--tuned-strength", "2", "--out", str(out)])
    assert exit_info.value.code == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["fine_tune"] == {"passes": "1,2", "learning_rate": 0.01, "layers": "all", "batch_size": 4,
                                  "strength": 2.0}
    name = fine_tuning.fine_tuned_name(fine_tuning.FineTuneSettings(1e-2, 2, batch_size=4))
    none, five = (size["overall"] for size in saved["sizes"])
    # With no games, there's nothing to fine-tune on, and no history.
    assert none["player history + " + name] == none["player history + network"]
    assert five[name]["log_loss"] < none[name]["log_loss"]
    assert "player history + " + name in five
    ranges = saved["sizes"][1]["against player history + network"]
    assert set(ranges) == {name, "player history + " + name, name.replace("2 passes", "1 pass"),
                           "player history + " + name.replace("2 passes", "1 pass")}
    assert ranges[name]["top1"]["low"] <= ranges[name]["top1"]["value"] <= ranges[name]["top1"]["high"]
    assert "calibration" in saved["sizes"][1]
    printed = capsys.readouterr().out
    assert f"player history + {name}, on" in printed
    assert f"{name}, against player history + network, with 5 games:" in printed
    assert "Calibration error, with 5 games" in printed


@pytest.mark.parametrize("option, message", [([], "--fine-tune needs --network"),
                                             (["--network", "net.pt", "--learning-rate", "0"], "--fine-tune must be")])
def test_learning_curve_command_checks_its_fine_tuning(tmp_path, capsys, option, message):
    write_games(str(tmp_path / "population"), [Game(moves=("e4",))], 20)
    save_net(str(tmp_path / "net.pt"), untrained())
    option = [str(tmp_path / o) if o == "net.pt" else o for o in option]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["learning-curve", "--population", str(tmp_path / "population"), "--fine-tune", "4"] + option)
    assert exit_info.value.code == 1
    assert message in capsys.readouterr().err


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
                  "--batch-size", "4", "--strengths", "0.5,2", "--out", str(out)])
    assert exit_info.value.code == 0
    printed = capsys.readouterr().out
    assert "at 4 settings" in printed and "the lowest log loss, against player history + network" in printed
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["moves_scored"] == "validation" and saved["best"].startswith("player history + fine-tuned")
    assert len(saved["overall"]) == 2 + 4 * 3
    assert set(saved["calibration"]) == set(saved["overall"])
    assert "Calibration error" in printed
    assert saved["tuned_strengths"] == [0.5, 2.0] and saved["best"].endswith(("strength 0.5", "strength 2"))
    assert not math.isnan(saved["best_against_player history + network"]["log_loss"]["value"])


@pytest.mark.parametrize("option", [["--passes", "0"], ["--learning-rates", "fast"], ["--layers", "most"],
                                    ["--strengths", "0"]])
def test_fine_tune_command_checks_its_settings(tmp_path, capsys, option):
    write_games(str(tmp_path / "population"), [Game(moves=("e4",))], 20)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fine-tune", "--population", str(tmp_path / "population")] + option)
    assert exit_info.value.code == 1
    assert "--learning-rates and --strengths must be" in capsys.readouterr().err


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


def test_the_network_shipped_with_the_package_loads():
    from chessscout.services.scouting import BUNDLED_NETWORK
    net = fine_tuning.load_network(BUNDLED_NETWORK)
    assert sum(p.numel() for p in net.parameters()) == 81_600  # the 32x4 network from Phase 3
    assert NeuralPredictor(net).predict(Situation(chess.Board())).probabilities["e4"] > 0.2


def test_the_personalised_predictor_learns_her_habit_from_all_her_games():
    _, games = alice()  # she always opens 1. a4
    net = untrained()
    start = Situation(chess.Board())
    untuned = NeuralPredictor(net).predict(start).probabilities["a4"]
    settings = fine_tuning.FineTuneSettings(1e-2, 3, batch_size=4)
    personal = fine_tuning.personalised_predictor(net, games, "alice", settings)
    assert personal.name == "player history + fine-tuned network"
    assert personal.predict(start).probabilities["a4"] > 0.9 > untuned
    # Behind no history, the network alone: with no moves of hers, nothing is fine-tuned.
    nobody = fine_tuning.personalised_predictor(net, games, "carol", settings)
    assert nobody.predict(start).probabilities["a4"] == pytest.approx(untuned)


def test_scout_command(monkeypatch, tmp_path, capsys):
    from chessscout.services import games as game_service
    _, games = alice()
    asked = []

    def download(username, max_games, speeds):
        asked.append((username, max_games, speeds))
        return games

    monkeypatch.setattr(game_service, "download_user_games", download)
    # A fake engine that finds every position level, and a cache of its evaluations kept in tmp_path.
    import chess.engine
    from tests.test_engine import FakeEngine
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: FakeEngine())
    monkeypatch.chdir(tmp_path)
    save_net(str(tmp_path / "net.pt"), untrained())
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["scout", "alice", "--network", str(tmp_path / "net.pt"), "--max-games", "50", "--max-plies", "4",
                  "--out", str(out), "--engine", "fake"])
    assert exit_info.value.code == 0
    assert asked == [("alice", 50, "ultraBullet,bullet,blitz,rapid,classical")]
    printed = capsys.readouterr().out
    assert "Downloading alice's games..." in printed and "Fine-tuning the network on them..." in printed
    assert "Scouting report on alice: 20 games" in printed and "alice as White: 20 games" in printed
    assert "s to download" in printed and "s to fine-tune" in printed and "s to evaluate" in printed
    assert "AFTER OPENING is how good their position was after move 12, against a level one" in printed
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["username"] == "alice" and saved["games"] == 20
    assert saved["white"]["moves"][0]["move"] == "a4"  # her history: she always opens 1. a4
    assert set(saved["seconds"]) == {"download", "fine-tune", "evaluate", "report"}
    assert saved["engine"] == "Fake 1, 50,000 nodes" and saved["opening_plies"] == 24
    assert saved["white"]["position"]["games"] == 20 and (tmp_path / "data" / "evals").is_dir()


def test_scout_command_without_an_engine(monkeypatch, tmp_path, capsys):
    from chessscout.services import games as game_service
    _, games = alice()
    monkeypatch.setattr(game_service, "download_user_games", lambda username, max_games, speeds: games)
    save_net(str(tmp_path / "net.pt"), untrained())
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["scout", "alice", "--network", str(tmp_path / "net.pt"), "--out", str(out), "--no-engine"])
    assert exit_info.value.code == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["engine"] is None and saved["white"]["position"] is None
    assert set(saved["seconds"]) == {"download", "fine-tune", "report"}


@pytest.mark.parametrize("option, message", [(["not a name"], "Could not get the games"),
                                             (["alice", "--max-plies", "30"], "--max-plies must be from 1 to 20"),
                                             (["alice", "--network", "missing.pt"], "Could not load the network")])
def test_scout_command_says_what_went_wrong(monkeypatch, tmp_path, capsys, option, message):
    from chessscout.services import games as game_service
    monkeypatch.setattr(game_service, "download_user_games", lambda username, max_games, speeds: [])
    option = [str(tmp_path / o) if o == "missing.pt" else o for o in option]
    if option[0] == "not a name":
        monkeypatch.undo()  # the real download checks the name before asking Lichess
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["scout"] + option)
    assert exit_info.value.code == 1
    assert message in capsys.readouterr().err


def test_scout_command_without_pytorch(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "chessscout.services.fine_tuning", None)
    monkeypatch.delattr("chessscout.services.fine_tuning", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["scout", "alice"])
    assert exit_info.value.code == 1
    assert "needs PyTorch" in capsys.readouterr().err
