"""services.evaluation: the date split, the test examples, and the scores."""
import math
from datetime import datetime, timedelta, timezone

import pytest

from chessscout.domain.game import Game
from chessscout.models.base import Prediction, Predictor, Situation
from chessscout.models.baselines import UniformPredictor
from chessscout.services.evaluation import Calibration, evaluate, player_examples, time_split, top_k_credit

DAY = datetime(2026, 10, 1, tzinfo=timezone.utc)


def dated(i: int) -> Game:
    return Game(moves=("e4",), played_at=DAY + timedelta(days=i), game_id=f"g{i:07d}")


class Fixed(Predictor):
    """Gives the same probabilities in every situation."""
    name = "fixed"

    def __init__(self, probabilities, known=True):
        self.probabilities, self.known = probabilities, known

    def predict(self, situation: Situation) -> Prediction:
        return Prediction(self.probabilities, self.known)


# ---------------------------------------------------------------- the date split

def test_time_split_keeps_the_latest_games_for_testing():
    games = [dated(i) for i in (5, 3, 19, 0)] + [dated(i) for i in range(20) if i not in (5, 3, 19, 0)]
    split = time_split(games + [Game(moves=("d4",))], validation=0.15, test=0.15)  # the undated game is dropped
    assert [len(split.train), len(split.validation), len(split.test)] == [14, 3, 3]
    assert [g.game_id for g in split.test] == ["g0000017", "g0000018", "g0000019"]
    assert [g.game_id for g in split.validation] == ["g0000014", "g0000015", "g0000016"]
    assert split.train[-1].game_id == "g0000013"
    assert split.test_start == DAY + timedelta(days=14)


def test_time_split_without_validation():
    split = time_split([dated(i) for i in range(10)], validation=0, test=0.2)
    assert (len(split.train), len(split.validation), len(split.test)) == (8, 0, 2)
    assert split.test_start == DAY + timedelta(days=8)


@pytest.mark.parametrize("validation, test", [(-0.1, 0.2), (0.6, 0.6)])
def test_time_split_rejects_impossible_shares(validation, test):
    with pytest.raises(ValueError):
        time_split([], validation, test)


# ---------------------------------------------------------------- examples

GAME = Game(moves=("e4", "e5", "Nf3", "Nc6", "Bb5"), white="Alice", black="bob", white_rating=1500,
            black_rating=1700, time_control=180, game_id="abcdefgh")


def test_examples_are_the_moves_the_player_chose():
    assert [(e.ply, e.move) for e in player_examples([GAME], "alice")] == [(0, "e4"), (2, "Nf3"), (4, "Bb5")]
    black = player_examples([GAME], "BOB")
    assert [(e.ply, e.move, e.move_number) for e in black] == [(1, "e5", 1), (3, "Nc6", 2)]
    assert black[1].situation.board.fen() == "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    assert (black[0].situation.context.rating, black[0].situation.context.time_control) == (1700, 180)


def test_examples_know_the_opponents_rating():
    white, black = player_examples([GAME], "alice"), player_examples([GAME], "bob")
    assert (white[0].situation.context.rating, white[0].situation.context.opponent_rating) == (1500, 1700)
    assert (black[0].situation.context.rating, black[0].situation.context.opponent_rating) == (1700, 1500)


def test_examples_skip_other_players_games_and_respect_the_ply_limit():
    assert player_examples([GAME], "carol") == []
    assert [e.move for e in player_examples([GAME], "alice", max_plies=3)] == ["e4", "Nf3"]


def test_examples_stop_where_a_game_returns_to_a_position():
    shuffle = Game(moves=("Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6"), white="alice")
    assert [e.move for e in player_examples([shuffle], "alice")] == ["Nf3", "Ng1"]


def test_examples_stop_at_an_illegal_move():
    broken = Game(moves=("e4", "e5", "Ke3", "Nc6", "d4"), white="alice")
    assert [e.move for e in player_examples([broken], "alice")] == ["e4", "Ke3"]


# ---------------------------------------------------------------- scores

def test_scores_of_a_fixed_guess():
    examples = player_examples([GAME], "alice")  # e4, Nf3, Bb5
    evaluation = evaluate(Fixed({"e4": 0.5, "Nf3": 0.25, "d4": 0.125, "c4": 0.125}), examples)
    scores = evaluation.overall
    assert (scores.examples, scores.top1, scores.top3, scores.known) == (3, pytest.approx(1 / 3), pytest.approx(2 / 3), 1.0)
    expected_loss = (-math.log(0.5) - math.log(0.25) - math.log(1e-15)) / 3  # Bb5 was given nothing
    assert scores.log_loss == pytest.approx(expected_loss)


def test_calibration_of_a_fixed_guess():
    examples = player_examples([GAME], "alice")  # e4, Nf3, Bb5
    evaluation = evaluate(Fixed({"e4": 0.5, "Nf3": 0.25, "d4": 0.125, "c4": 0.125}), examples)
    # Its first choice, e4 at 50%, was played once in three.
    assert evaluation.first_choice.bins() == [{"from": 0.5, "to": 0.6, "moves": 3, "said": 0.5,
                                               "played": pytest.approx(1 / 3)}]
    assert evaluation.first_choice.error() == pytest.approx(1 / 6)
    # Every move: e4 at 50% played once in three, Nf3 at 25% once in three, d4 and c4 at 12.5% never.
    every = {b["from"]: (b["moves"], b["said"], b["played"]) for b in evaluation.every_move.bins()}
    assert every == {0.1: (6, 0.125, 0.0), 0.2: (3, 0.25, pytest.approx(1 / 3)), 0.5: (3, 0.5, pytest.approx(1 / 3))}
    assert evaluation.every_move.error() == pytest.approx((0.5 + 0.25 + 0.75) / 12)


def test_calibration_adds_up_and_puts_certainty_in_the_top_bin():
    sure = Calibration.of([(1.0, 1.0), (0.0, 0.0)])
    assert sure.counts[-1] == 1 and sure.counts[0] == 1 and sure.error() == 0.0
    both = sure + Calibration.of([(0.95, 0.0)])
    assert both.counts[-1] == 2 and both.error() == pytest.approx(0.95 / 3)
    assert Calibration().error() == 0.0 and Calibration().bins() == []


def test_uniform_scores_are_what_chance_gives():
    examples = player_examples([Game(moves=("e4",), white="alice")], "alice")
    evaluation = evaluate(UniformPredictor(), examples)
    scores = evaluation.overall
    assert list(evaluation.by_stage) == ["moves 1-5"]  # empty stages are left out
    assert scores.top1 == pytest.approx(1 / 20) and scores.top3 == pytest.approx(3 / 20)
    assert scores.log_loss == pytest.approx(math.log(20))
    assert scores.known == 0.0


def test_scores_are_split_by_stage_of_the_opening():
    long_game = Game(moves=tuple(["Nf3", "Nf6", "Nc3", "Nc6", "e4", "e5", "d4", "d5", "a3", "a6", "b3", "b6",
                                  "Rb1", "Rb8", "g3", "g6", "h3", "h6", "Bb2", "Bb7", "Bg2", "Bg7", "Qc2"]),
                     white="alice")
    by_stage = evaluate(UniformPredictor(), player_examples([long_game], "alice", max_plies=30)).by_stage
    assert [scores.examples for scores in by_stage.values()] == [5, 5, 2]


def test_no_examples_give_empty_scores():
    scores = evaluate(UniformPredictor(), []).overall
    assert scores.examples == 0 and scores.top1 == 0.0


def test_tied_moves_share_their_places():
    tied = {"a": 0.4, "b": 0.15, "c": 0.15, "d": 0.15, "e": 0.15}
    assert top_k_credit(tied, "a", 1) == 1.0
    assert top_k_credit(tied, "b", 3) == pytest.approx(0.5)  # 4 moves share 2 places
    assert top_k_credit(tied, "b", 1) == 0.0
    assert top_k_credit(tied, "z", 3) == 0.0
