"""services.evaluation_report: running the baselines on every player, pooling, and the bootstrap range."""
from datetime import datetime, timedelta, timezone

import pytest

from chessscout.domain.game import Game
from chessscout.services.evaluation import Calibration, Evaluation, Scores
from chessscout.services.evaluation_players import PlayerPick, player_data
from chessscout.services.evaluation_report import (PlayerResult, difference, pooled, pooled_calibration, pooled_for,
                                                   run_baselines, summary)

START = datetime(2026, 10, 1, tzinfo=timezone.utc)


def data_for(name, band, moves):
    games = [Game(moves=line, white=name, played_at=START + timedelta(days=i)) for i, line in enumerate(moves)]
    return player_data(PlayerPick(name, band, 1500, 10), games, validation=0.2, test=0.2)


class NoCounts:
    def count_moves(self, positions, query):
        return {}


def result(band, scores_by_predictor):
    data = data_for("x", band, [("e4",)] * 5)
    return PlayerResult(data, {name: Evaluation(name, s, {}) for name, s in scores_by_predictor.items()})


def test_calibration_pools_over_players_and_is_in_the_summary():
    def calibrated(pairs):
        data = data_for("x", "under 1200", [("e4",)] * 5)
        calibration = Calibration.of(pairs)
        return PlayerResult(data, {"p": Evaluation("p", Scores(len(pairs), 0.0, 0.0, 0.0, 1.0), {}, calibration,
                                                   calibration)})

    results = [calibrated([(0.8, 1.0)]), calibrated([(0.8, 0.0), (0.3, 0.0)])]
    pooled_first = pooled_calibration(results, "p")
    assert pooled_first.counts[8] == 2 and pooled_first.counts[3] == 1
    assert pooled_first.error() == pytest.approx((abs(1.6 - 1.0) + 0.3) / 3)
    saved = summary(results)["calibration"]["p"]
    assert saved["first_choice"]["error"] == pytest.approx(pooled_first.error())
    assert [b["moves"] for b in saved["every_move"]["bins"]] == [1, 2]


def test_pooled_weights_groups_by_their_moves():
    scores = pooled([Scores(1, 1.0, 1.0, 0.0, 1.0), Scores(3, 0.0, 0.0, 2.0, 0.0), Scores(0, 0.5, 0.5, 9.0, 0.5)])
    assert scores == Scores(4, 0.25, 0.25, 1.5, 0.25)
    assert pooled([]).examples == 0


def test_run_baselines_scores_every_baseline_on_the_test_moves():
    consistent = data_for("alice", "under 1200", [("e4", "e5", "Nf3")] * 10)
    results = run_baselines([consistent], NoCounts())
    evaluations = results[0].evaluations
    assert list(evaluations) == ["uniform", "popularity", "popularity, similar rating", "player history alone",
                                 "player history + popularity"]
    assert evaluations["player history + popularity"].overall.examples == 4  # 2 test games, 2 moves each
    assert evaluations["player history + popularity"].overall.top1 == 1.0  # she always plays the same
    assert evaluations["uniform"].overall.top1 < 0.1
    validation = run_baselines([consistent], NoCounts(), for_test=False)
    assert validation[0].evaluations["uniform"].overall.examples == 4


def test_difference_is_exact_when_every_player_agrees():
    results = [result("a", {"better": Scores(10, 0.6, 0.8, 1.0, 1.0), "base": Scores(10, 0.4, 0.7, 2.0, 1.0)})
               for _ in range(5)]
    interval = difference(results, "better", "base", "top1", rounds=200)
    assert (interval.value, interval.low, interval.high) == (pytest.approx(0.2), pytest.approx(0.2), pytest.approx(0.2))


def test_difference_range_widens_when_players_disagree():
    results = [result("a", {"better": Scores(10, top1, 0.0, 0.0, 0.0), "base": Scores(10, 0.4, 0.0, 0.0, 0.0)})
               for top1 in (0.2, 0.4, 0.6, 0.8, 1.0)]
    interval = difference(results, "better", "base", "top1", rounds=500)
    assert interval.value == pytest.approx(0.2)
    assert interval.low < 0.2 < interval.high
    assert difference(results, "better", "base", "top1", rounds=500) == interval  # the same seed, the same range


def test_summary_groups_by_stage_and_band():
    results = run_baselines([data_for("alice", "under 1200", [("e4", "e5", "Nf3")] * 10),
                             data_for("bob", "2400+", [("d4", "d5", "c4")] * 10)], NoCounts())
    s = summary(results)
    assert (s["players"], s["moves"]) == (2, 8)
    assert list(s["by_band"]) == ["under 1200", "2400+"]
    assert list(s["by_stage"]) == ["moves 1-5"]
    assert s["overall"]["popularity"]["examples"] == 8
    assert pooled_for(results, "uniform", "moves 6-10").examples == 0
