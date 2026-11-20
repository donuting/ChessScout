"""services.training and the train command. Skipped without PyTorch."""
import json
import math
import sys

import chess
import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from chessscout.domain.game import Game  # noqa: E402
from chessscout.interfaces.cli import app as cli  # noqa: E402
from chessscout.models.base import Context, Situation  # noqa: E402
from chessscout.models.encoding import board_from_fields  # noqa: E402
from chessscout.models.neural import MoveNet, NetConfig, NeuralPredictor, load_net, move_indices  # noqa: E402
from chessscout.services import training  # noqa: E402
from chessscout.services.training_data import TRAIN_FILE, VALIDATION_FILE, export_training_data  # noqa: E402
from chessscout.storage.moves_table import write_games  # noqa: E402

OPENINGS = [["e4", "e5", "Nf3", "Nc6"], ["d4", "d5", "c4", "e6"], ["e4", "c5", "Nf3", "d6"]]


@pytest.fixture
def exported(tmp_path):
    games = [Game(moves=tuple(OPENINGS[i % 3]), white="w", black="b", white_rating=1200 + i, black_rating=1800,
                  time_control=180, game_id=f"g{i:03d}") for i in range(60)]
    write_games(str(tmp_path / "moves"), games, max_plies=20)
    export_training_data(str(tmp_path / "moves"), str(tmp_path / "data"), validation_share=0.3)
    return str(tmp_path / "data")


def small() -> training.TrainSettings:
    return training.TrainSettings(config=NetConfig(8, 1), examples=None, epochs=20, batch_size=16,
                                  validation_examples=1000, validate_every=10, learning_rate=0.01)


def test_targets_match_move_indices(exported):
    examples = training.load_examples(f"{exported}/{TRAIN_FILE}", None, 0)
    from chessscout.storage.training_examples import read_examples
    table = read_examples(f"{exported}/{TRAIN_FILE}")
    assert examples.targets.tolist() == move_indices(table["move"].to_pylist(),
                                                     table["white_to_move"].to_numpy()).tolist()


def test_load_examples_draws_the_number_asked(exported):
    assert len(training.load_examples(f"{exported}/{TRAIN_FILE}", 10, 0)) == 10


def test_legal_scores_agree_with_the_predictor(exported):
    torch.manual_seed(0)
    net = MoveNet(NetConfig(8, 1))
    examples = training.load_examples(f"{exported}/{VALIDATION_FILE}", None, 0)
    losses, hits = training.legal_scores(net, examples, training.legal_indices(examples), batch_size=7)
    situations, played = [], []
    for i in range(len(examples)):
        board = board_from_fields(training.fields_at(examples, i))
        situations.append(Situation(board, Context(rating=int(examples.columns["rating"][i]))))
        target = int(examples.targets[i])
        flip = 0 if board.turn == chess.WHITE else 56
        played.append(board.san(chess.Move((target // 64) ^ flip, (target % 64) ^ flip)))
    predictions = NeuralPredictor(net).predict_many(situations)
    for loss, hit, prediction, move in zip(losses, hits, predictions, played):
        assert math.isclose(loss, -math.log(prediction.probabilities[move]), rel_tol=1e-4, abs_tol=1e-5)
        assert hit == (max(prediction.probabilities, key=prediction.probabilities.__getitem__) == move)


def test_training_learns_the_openings_and_saves(exported, tmp_path):
    seen = []
    out = str(tmp_path / "nets" / "net.pt")
    report = training.train(exported, out, small(), seen.append)
    assert seen == report.checks
    first, last = report.checks[0], report.checks[-1]
    assert first.step == 0 and math.isnan(first.train_loss)
    assert last.examples_seen == report.train_examples * 20  # 20 epochs
    assert [c.step for c in report.checks[1:-1]] == list(range(10, last.step, 10))
    assert last.log_loss < first.log_loss / 2
    assert last.top1 > 0.6  # three openings, each move after the first predictable from the position
    assert set(last.by_stage) == {"moves 1-5"}
    net, info = load_net(out)
    assert info["checks"][-1]["log_loss"] == last.log_loss
    assert net.config == NetConfig(8, 1)


def test_train_command_saves_the_net_and_a_report(exported, tmp_path, capsys):
    out = str(tmp_path / "net.pt")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["train", "--data", exported, "--out", out, "--channels", "8", "--blocks", "1", "--examples", "0",
                  "--batch-size", "32", "--validate-every", "5"])
    assert exit_info.value.code == 0
    printed = capsys.readouterr().out
    assert "validation: log loss" in printed and "Saved to" in printed
    with open(str(tmp_path / "net.json"), encoding="utf-8") as file:
        report = json.load(file)
    assert report["settings"]["config"] == {"channels": 8, "blocks": 1}
    assert report["checks"][-1]["examples_seen"] == report["train_examples"]


def test_train_command_without_pytorch(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "chessscout.services.training", None)
    monkeypatch.delattr("chessscout.services.training", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["train"])
    assert exit_info.value.code == 1
    assert "needs PyTorch" in capsys.readouterr().err


def test_baselines_score_a_network_alone_and_behind_player_history():
    from datetime import datetime, timedelta, timezone

    from chessscout.services.evaluation_players import PlayerPick, player_data
    from chessscout.services.evaluation_report import run_baselines

    class NoCounts:
        def count_moves(self, positions, query):
            return {}

    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    games = [Game(moves=("e4", "e5", "Nf3"), white="alice", played_at=start + timedelta(days=i)) for i in range(10)]
    data = player_data(PlayerPick("alice", "under 1200", 1100, 10), games, validation=0.2, test=0.2)
    torch.manual_seed(0)
    network = NeuralPredictor(MoveNet(NetConfig(8, 1)))
    results = run_baselines([data], NoCounts(), network=network, network_strength=0.5)
    evaluations = results[0].evaluations
    assert list(evaluations)[-2:] == ["network", "player history + network"]
    assert evaluations["network"].overall.known == 1.0
    # She always plays the same, so her history wins over an untrained network's guess.
    assert evaluations["player history + network"].overall.top1 == 1.0
    assert evaluations["player history + network"].overall.log_loss < evaluations["network"].overall.log_loss


def test_evaluate_command_scores_a_network(tmp_path, monkeypatch, capsys):
    from datetime import datetime, timedelta, timezone

    from chessscout.models.neural import save_net

    september = datetime(2026, 9, 1, tzinfo=timezone.utc)
    write_games(str(tmp_path / "population"), [Game(moves=("e4", "e5"), played_at=september)] * 3, 20)
    (tmp_path / "players.csv").write_text("name,band,rating,games\nalice,under 1200,1100,5\n", encoding="utf-8")
    games = [Game(moves=("e4", "e5", "Nf3"), white="alice", black="bob", game_id=f"g{i:07d}",
                  played_at=september + timedelta(days=10 + i)) for i in range(20)]
    monkeypatch.setattr(cli.evaluation_players, "fetch_players_games",
                        lambda picks, cache_dir, on_player: cli.evaluation_players.Fetched({"alice": games}, {}))
    save_net(str(tmp_path / "net.pt"), MoveNet(NetConfig(8, 1)))
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["evaluate", "--players", str(tmp_path / "players.csv"), "--games", str(tmp_path / "games.csv"),
                  "--population", str(tmp_path / "population"), "--out", str(tmp_path / "results.json"),
                  "--network", str(tmp_path / "net.pt"), "--network-strength", "2", "--validation"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "player history + network, against player history + popularity:" in out
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert results["network_strength"] == 2.0 and "network" in results["overall"]
    assert set(results["comparisons"]) == {"player history + popularity against popularity",
                                           "network against popularity",
                                           "player history + network against player history + popularity"}


def test_evaluate_command_reports_a_missing_network(tmp_path, capsys):
    write_games(str(tmp_path / "population"), [Game(moves=("e4",))], 20)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["evaluate", "--population", str(tmp_path / "population"), "--network", str(tmp_path / "nope.pt")])
    assert exit_info.value.code == 1
    assert "Could not load the network" in capsys.readouterr().err


def test_learning_curve_with_no_history_is_the_network_alone():
    from datetime import datetime, timedelta, timezone

    from chessscout.services.evaluation import evaluate
    from chessscout.services.evaluation_players import PlayerPick, player_data
    from chessscout.services.learning_curve import learning_curve

    class NoCounts:
        def count_moves(self, positions, query):
            return {}

    start = datetime(2026, 10, 1, tzinfo=timezone.utc)
    games = [Game(moves=("e4", "e5", "Nf3"), white="alice", played_at=start + timedelta(days=i)) for i in range(10)]
    data = player_data(PlayerPick("alice", "under 1200", 1100, 10), games, validation=0.2, test=0.2)
    torch.manual_seed(0)
    network = NeuralPredictor(MoveNet(NetConfig(8, 1)))
    none, some = learning_curve([data], NoCounts(), sizes=[0, None], network=network)
    assert list(none.results[0].evaluations)[-1] == "player history + network"
    assert none.results[0].evaluations["player history + network"].overall == evaluate(network, data.validation).overall
    assert some.results[0].evaluations["player history + network"].overall.top1 == 1.0
