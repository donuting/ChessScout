"""models: the uniform and popularity baselines, on small moves tables whose answers are worked out by hand."""
from datetime import datetime, timezone

import chess
import pytest

from chessscout.domain.game import Game
from chessscout.domain.position import position_hash
from chessscout.models.base import Context, CountQuery, Prediction, Predictor, Situation, legal_moves, smoothed
from chessscout.models.baselines import HistoryPredictor, PopularityPredictor, UniformPredictor, count_history
from chessscout.services.evaluation import TableCounts
from chessscout.storage.moves_table import MovesTable, write_games
from tests.conftest import make_games

START = Situation(chess.Board())

OCTOBER = datetime(2026, 10, 5, tzinfo=timezone.utc)
NOVEMBER = datetime(2026, 11, 5, tzinfo=timezone.utc)


def board_after(*moves: str) -> chess.Board:
    board = chess.Board()
    for move in moves:
        board.push_san(move)
    return board


@pytest.fixture
def table_for(tmp_path):
    opened = []

    def make(games):
        folder = str(tmp_path / f"table{len(opened)}")
        write_games(folder, games, 20)
        opened.append(MovesTable(folder))
        return TableCounts(opened[-1])

    yield make
    for table in opened:
        table.close()


@pytest.fixture
def popular(table_for):
    # At the start: e4 in 5 counted games, d4 in 2 (see tests/conftest.py).
    return table_for(make_games())


def test_uniform_gives_every_legal_move_the_same_probability():
    prediction = UniformPredictor().predict(START)
    assert len(prediction.probabilities) == 20
    assert all(p == pytest.approx(0.05) for p in prediction.probabilities.values())
    assert not prediction.known


def test_popularity_counts_with_smoothing(popular):
    prediction = PopularityPredictor(popular).predict(START)
    assert prediction.known
    assert prediction.probabilities["e4"] == pytest.approx(6 / 27)  # (5 + 1) / (7 + 20)
    assert prediction.probabilities["d4"] == pytest.approx(3 / 27)
    assert prediction.probabilities["c4"] == pytest.approx(1 / 27)
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0)
    assert set(prediction.probabilities) == set(legal_moves(chess.Board()))


def test_popularity_without_smoothing_is_the_share_of_games(popular):
    prediction = PopularityPredictor(popular, smoothing=0).predict(START)
    assert prediction.probabilities["e4"] == pytest.approx(5 / 7)
    assert prediction.probabilities["c4"] == 0.0


def test_popularity_guesses_uniformly_where_it_has_no_games(popular):
    prediction = PopularityPredictor(popular).predict(Situation(board_after("a3")))
    assert not prediction.known
    assert all(p == pytest.approx(1 / 20) for p in prediction.probabilities.values())


def test_popularity_only_learns_from_games_before_the_cutoff(table_for):
    table = table_for([Game(moves=("e4",), played_at=OCTOBER), Game(moves=("e4",), played_at=OCTOBER),
                       Game(moves=("d4",), played_at=NOVEMBER), Game(moves=("c4",))])  # no date: left out
    probabilities = PopularityPredictor(table, played_before=datetime(2026, 11, 1, tzinfo=timezone.utc),
                                        smoothing=0).predict(START).probabilities
    assert (probabilities["e4"], probabilities["d4"], probabilities["c4"]) == (1.0, 0.0, 0.0)


def test_popularity_can_compare_players_of_a_similar_rating(table_for):
    table = table_for([Game(moves=("e4",), white_rating=1650), Game(moves=("d4",), white_rating=2100),
                       Game(moves=("d4",), white_rating=2199)])
    predictor = PopularityPredictor(table, rating_band=200, smoothing=0)
    assert predictor.predict(Situation(chess.Board(), Context(rating=1700))).probabilities["e4"] == 1.0
    assert predictor.predict(Situation(chess.Board(), Context(rating=2150))).probabilities["d4"] == 1.0
    no_rating = predictor.predict(Situation(chess.Board(), Context())).probabilities  # every rating counts
    assert no_rating["d4"] == pytest.approx(2 / 3)


def test_popularity_can_keep_to_the_same_time_control(popular):
    predictor = PopularityPredictor(popular, same_time_control=True, smoothing=0)
    at_60 = predictor.predict(Situation(chess.Board(), Context(time_control=60))).probabilities
    assert (at_60["e4"], at_60["d4"]) == (0.5, 0.5)


def test_predict_many_matches_predict_and_keeps_the_order(table_for):
    table = table_for([Game(moves=("e4", "e5"), white_rating=1650, black_rating=1650),
                       Game(moves=("d4", "d5"), white_rating=2100, black_rating=2100)])
    predictor = PopularityPredictor(table, rating_band=200)
    situations = [Situation(chess.Board(), Context(rating=2100)), Situation(board_after("e4"), Context(rating=1650)),
                  Situation(board_after("h4")), Situation(chess.Board(), Context(rating=1650))]
    assert predictor.predict_many(situations) == [predictor.predict(situation) for situation in situations]


def test_rating_band_must_be_positive(popular):
    with pytest.raises(ValueError):
        PopularityPredictor(popular, rating_band=0)


def test_smoothed_with_no_counts_and_no_smoothing_is_uniform():
    assert smoothed({}, ["a", "b"], 0.0) == {"a": 0.5, "b": 0.5}


class FakeCounts:
    """Counts from a dict, recording the queries it is asked."""

    def __init__(self, counts):
        self.counts, self.queries = counts, []

    def count_moves(self, positions, query):
        self.queries.append((set(positions), query))
        return {position: self.counts[position] for position in positions if position in self.counts}


def test_popularity_asks_one_query_per_group_of_similar_situations():
    start = chess.Board()
    fake = FakeCounts({position_hash(start): {"e4": 3, "d4": 1}})
    cutoff = datetime(2026, 11, 1, tzinfo=timezone.utc)
    predictor = PopularityPredictor(fake, played_before=cutoff, rating_band=100, smoothing=0)
    predictions = predictor.predict_many([Situation(chess.Board(), Context(rating=1510)),
                                          Situation(board_after("e4"), Context(rating=1590)),
                                          Situation(chess.Board(), Context(rating=1820))])
    assert [p.known for p in predictions] == [True, False, True]
    assert predictions[0].probabilities["e4"] == 0.75
    assert sorted((q.min_rating, q.max_rating, len(positions)) for positions, q in fake.queries) == [
        (1500, 1599, 2), (1800, 1899, 1)]
    assert all(q.played_before == cutoff for _, q in fake.queries)
    assert fake.queries[0][1] == CountQuery(cutoff, 1500, 1599, None)


# ---------------------------------------------------------------- backing off to a broader prior

class Fixed(Predictor):
    """A prior that gives the same probabilities everywhere."""
    name = "fixed"

    def __init__(self, probabilities, known=True):
        self.probabilities, self.known, self.calls = probabilities, known, 0

    def predict(self, situation):
        return self.predict_many([situation])[0]

    def predict_many(self, situations):
        self.calls += 1
        return [Prediction({m: self.probabilities.get(m, 0.0) for m in legal_moves(s.board)}, self.known)
                for s in situations]


def test_a_narrow_count_with_no_games_backs_off_to_its_prior(table_for):
    table = table_for([Game(moves=("e4",), white_rating=1650), Game(moves=("d4",), white_rating=2100)])
    everyone = PopularityPredictor(table, smoothing=0)
    similar = PopularityPredictor(table, rating_band=200, prior=everyone, strength=2)
    at_1900 = similar.predict(Situation(chess.Board(), Context(rating=1900)))  # nobody in 1800-1999
    assert at_1900.known
    assert (at_1900.probabilities["e4"], at_1900.probabilities["d4"]) == (0.5, 0.5)
    at_1650 = similar.predict(Situation(chess.Board(), Context(rating=1650))).probabilities
    assert at_1650["e4"] == pytest.approx((1 + 2 * 0.5) / 3)  # one game of its own, two of the prior's
    assert sum(at_1650.values()) == pytest.approx(1.0)


def test_history_counts_the_players_own_choices():
    after_e4 = board_after("e4")
    history = count_history([(chess.Board(), "e4"), (chess.Board(), "e4"), (chess.Board(), "d4"), (after_e4, "c5")])
    assert history[position_hash(chess.Board())] == {"e4": 2, "d4": 1}
    assert history[position_hash(after_e4)] == {"c5": 1}


def test_history_alone_smooths_like_popularity():
    history = count_history([(chess.Board(), "e4")] * 3)
    prediction = HistoryPredictor(history).predict(START)
    assert prediction.known and prediction.probabilities["e4"] == pytest.approx(4 / 23)
    unseen = HistoryPredictor(history).predict(Situation(board_after("d4")))
    assert not unseen.known and unseen.probabilities["d5"] == pytest.approx(1 / 20)


def test_history_leans_on_its_prior_when_it_has_few_games():
    history = count_history([(chess.Board(), "d4")])
    prior = Fixed({"e4": 1.0})
    few = HistoryPredictor(history, prior=prior, strength=4).predict(START).probabilities
    assert (few["e4"], few["d4"]) == (pytest.approx(0.8), pytest.approx(0.2))  # 4 prior games against 1 of its own
    many = HistoryPredictor(count_history([(chess.Board(), "d4")] * 36), prior=prior, strength=4).predict(START)
    assert many.probabilities["d4"] == pytest.approx(0.9)


def test_history_uses_the_prior_where_the_player_has_never_been():
    prior = Fixed({"d5": 1.0}, known=False)
    prediction = HistoryPredictor({}, prior=prior).predict(Situation(board_after("d4")))
    assert prediction.probabilities["d5"] == 1.0 and not prediction.known


def test_the_prior_is_asked_once_for_all_situations():
    prior = Fixed({"e4": 1.0})
    HistoryPredictor({}, prior=prior).predict_many([START, START, Situation(board_after("e4"))])
    assert prior.calls == 1


def test_cached_predictor_asks_its_predictor_once_per_situation():
    from chessscout.models.base import CachedPredictor
    asked = []

    class Counting(Predictor):
        name = "counting"

        def predict(self, situation):
            asked.append(situation)
            return UniformPredictor().predict(situation)

    cached = CachedPredictor(Counting())
    other = Situation(board_after("e4"))
    first = cached.predict_many([START, other, START])
    again = cached.predict_many([other, START])
    assert asked == [START, other]
    assert again == [first[1], first[0]] and cached.name == "counting"
    # A different situation in the same position is asked about again: they are told apart by identity.
    cached.predict(Situation(chess.Board()))
    assert len(asked) == 3
