"""services.maia_comparison and the compare-maia command's settings. Skipped without PyTorch.

Maia-2 itself isn't needed: any predictor can stand in for it.
"""
from datetime import datetime, timedelta, timezone

import pytest

torch = pytest.importorskip("torch")

from chessscout.domain.game import Game  # noqa: E402
from chessscout.interfaces.cli import app as cli  # noqa: E402
from chessscout.models.base import Prediction, Predictor, legal_moves, uniform  # noqa: E402
from chessscout.models.neural import MoveNet, NetConfig  # noqa: E402
from chessscout.services import maia_comparison  # noqa: E402
from chessscout.services.evaluation_players import PlayerPick, player_data  # noqa: E402
from chessscout.services.evaluation_report import pooled_for  # noqa: E402
from chessscout.services.maia_comparison import SPANS, BlendSetting, score_against_maia, span_examples  # noqa: E402

START = datetime(2026, 10, 1, tzinfo=timezone.utc)
LINE = ("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6", "d3", "d6", "O-O", "O-O", "a4", "a6", "h3", "h6")


class Known(Predictor):
    """Every legal move equally likely, but 'known', as Maia-2 always is."""
    name = "stand-in"

    def predict(self, situation):
        return Prediction(uniform(legal_moves(situation.board)), True)


def alice(count=10):
    games = [Game(moves=LINE, white="alice", black="bob", white_rating=1500, black_rating=1600,
                  game_id=f"g{i:07d}", played_at=START + timedelta(days=i)) for i in range(count)]
    return player_data(PlayerPick("alice", "1200-1599", 1500, count), games, validation=0.2, test=0.2)


def net():
    torch.manual_seed(0)
    return MoveNet(NetConfig(8, 1))


def test_the_late_span_skips_the_first_ten_plies():
    games = alice().split.train
    plies = [e.ply for e in span_examples(games, "alice", SPANS["late"])]
    assert plies and min(plies) >= 10
    assert max(e.ply for e in span_examples(games, "alice", SPANS["opening"])) < 20


def test_every_predictor_is_scored_alone_and_behind_history():
    [result] = score_against_maia([alice()], net(), Known(), blends=[BlendSetting(0.5)], strengths=(1.0, 2.0))
    names = set(result.evaluations)
    for prior in ("maia-2", "network", "fine-tuned", "geometric blend w0.5"):
        assert prior in names
        assert {f"history + {prior} @1", f"history + {prior} @2"} <= names
    assert maia_comparison.BEST_BLEND in names and maia_comparison.FINE_TUNED in names
    assert maia_comparison.MAIA in names


def test_history_wins_when_the_player_always_repeats_themselves():
    # alice plays the same line in every game, so her history knows every move she'll make.
    results = score_against_maia([alice()], net(), Known(), strengths=(1.0,))
    assert pooled_for(results, "history + maia-2 @1").top1 == 1.0
    assert pooled_for(results, "maia-2").top1 < 1.0


def test_test_moves_come_from_the_newest_games():
    data = alice()
    [validation] = score_against_maia([data], net(), Known(), for_test=False, strengths=(1.0,))
    [test] = score_against_maia([data], net(), Known(), for_test=True, strengths=(1.0,))
    count = len(span_examples(data.split.test, "alice", SPANS["opening"]))
    assert test.evaluations["maia-2"].overall.examples == count
    assert validation.evaluations["maia-2"].overall.examples == len(
        span_examples(data.split.validation, "alice", SPANS["opening"]))


def test_blend_settings_are_parsed():
    assert cli._parse_blends("0.5:geometric, 0.25:linear,0.75") == [
        BlendSetting(0.5, "geometric"), BlendSetting(0.25, "linear"), BlendSetting(0.75, "geometric")]
    assert cli._parse_blends("") == []
    for bad in ("1.5", "0.5:average", "half"):
        with pytest.raises(ValueError):
            cli._parse_blends(bad)
