"""models.ensemble: two predictors' probabilities blended into one."""
import math

import chess
import pytest

from chessscout.models.base import Prediction, Predictor, Situation, legal_moves
from chessscout.models.ensemble import BlendPredictor, blend


class Fixed(Predictor):
    """The same probabilities for the start position every time."""

    def __init__(self, probabilities, known=True):
        self.probabilities, self.known = probabilities, known
        self.calls = 0

    def predict(self, situation):
        self.calls += 1
        moves = legal_moves(situation.board)
        rest = (1 - sum(self.probabilities.values())) / (len(moves) - len(self.probabilities))
        return Prediction({m: self.probabilities.get(m, rest) for m in moves}, self.known)


@pytest.mark.parametrize("mode", ["geometric", "linear"])
def test_a_blend_adds_up_to_one_over_the_same_moves(mode):
    first, second = {"e4": 0.7, "d4": 0.2, "c4": 0.1}, {"e4": 0.1, "d4": 0.3, "c4": 0.6}
    mixed = blend(first, second, 0.3, mode)
    assert set(mixed) == set(first)
    assert math.isclose(sum(mixed.values()), 1.0)


@pytest.mark.parametrize("mode", ["geometric", "linear"])
def test_weight_one_or_zero_gives_one_predictor_back(mode):
    first, second = {"e4": 0.7, "d4": 0.3}, {"e4": 0.4, "d4": 0.6}
    assert blend(first, second, 1.0, mode) == pytest.approx(first)
    assert blend(first, second, 0.0, mode) == pytest.approx(second)


def test_geometric_blend_holds_back_a_move_either_thinks_unlikely():
    first, second = {"e4": 0.5, "d4": 0.5}, {"e4": 0.999, "d4": 0.001}
    assert blend(first, second, 0.5, "geometric")["d4"] < blend(first, second, 0.5, "linear")["d4"]


def test_a_zero_probability_doesnt_break_the_geometric_blend():
    mixed = blend({"e4": 1.0, "d4": 0.0}, {"e4": 0.5, "d4": 0.5}, 0.5)
    assert mixed["e4"] > 0.99 and mixed["d4"] >= 0


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        blend({"e4": 1.0}, {"e4": 1.0}, 0.5, "average")
    with pytest.raises(ValueError):
        blend({"e4": 1.0}, {"e4": 1.0}, 1.5)
    with pytest.raises(ValueError):
        BlendPredictor(Fixed({}), Fixed({}), 0.5, "average")


def test_blend_predictor_mixes_its_two_predictors():
    first, second = Fixed({"e4": 0.9}), Fixed({"d4": 0.9}, known=False)
    predictor = BlendPredictor(first, second, 0.5)
    assert predictor.name == "geometric blend w0.5"
    situation = Situation(chess.Board())
    [prediction] = predictor.predict_many([situation])
    assert prediction.known
    assert prediction.probabilities["e4"] == pytest.approx(prediction.probabilities["d4"])
    assert math.isclose(sum(prediction.probabilities.values()), 1.0)
    assert (first.calls, second.calls) == (1, 1)
