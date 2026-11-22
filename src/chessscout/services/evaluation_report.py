"""
Running the baselines on every test player, and summing up the results.

Scores are pooled over all the moves predicted, so a player with more moves counts for more.
How sure are we of a difference between two predictors? The moves of one player aren't
independent of each other, so the uncertainty comes from resampling players, not moves: draw as
many players as there are, with repeats, recompute, and repeat many times (a bootstrap). The
middle 95% of the results is the range given.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Mapping, Optional, Sequence

from chessscout.models.base import MoveCounts, Predictor
from chessscout.services.evaluation import Calibration, Evaluation, Scores, evaluate
from chessscout.services.evaluation_players import NETWORK_STRENGTH, PlayerData, baseline_predictors

METRICS = ("top1", "top3", "log_loss", "known")


@dataclass(frozen=True)
class PlayerResult:
    data: PlayerData
    evaluations: Mapping[str, Evaluation]  # by predictor name


def run_baselines(players: Iterable[PlayerData], counts: MoveCounts, for_test: bool = True,
                  on_player: Optional[Callable[[PlayerData], None]] = None, network: Optional[Predictor] = None,
                  network_strength: float = NETWORK_STRENGTH) -> list[PlayerResult]:
    """
    Score every baseline on each player's test moves (or validation moves, if for_test is False),
    each learning only from what came before them. A network is scored too, if given (see
    baseline_predictors).
    """
    results = []
    for data in players:
        examples = data.test if for_test else data.validation
        evaluations = {p.name: evaluate(p, examples) for p in baseline_predictors(counts, data, for_test, network, network_strength)}
        results.append(PlayerResult(data, evaluations))
        if on_player is not None:
            on_player(data)
    return results


def pooled(scores: Iterable[Scores]) -> Scores:
    """Return the scores of several groups of moves as if they were one group."""
    scores = [s for s in scores if s.examples]
    count = sum(s.examples for s in scores)
    if not count:
        return Scores(0, 0.0, 0.0, 0.0, 0.0)
    return Scores(count, *(sum(getattr(s, m) * s.examples for s in scores) / count for m in METRICS))


def pooled_for(results: Sequence[PlayerResult], predictor: str, stage: Optional[str] = None) -> Scores:
    """Return a predictor's pooled scores over the players, overall or for one stage of the opening."""
    return pooled(r.evaluations[predictor].overall if stage is None
                  else r.evaluations[predictor].by_stage.get(stage, Scores(0, 0.0, 0.0, 0.0, 0.0))
                  for r in results)


def pooled_calibration(results: Sequence[PlayerResult], predictor: str, view: str = "first_choice") -> Calibration:
    """Return a predictor's calibration over the players: view is "first_choice" or "every_move"."""
    total = Calibration()
    for r in results:
        total = total + getattr(r.evaluations[predictor], view)
    return total


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float


def difference(results: Sequence[PlayerResult], better: str, baseline: str, metric: str,
               rounds: int = 2000, seed: int = 0) -> Interval:
    """
    Return how much better's pooled metric differs from baseline's, with a 95% range from
    resampling players.
    """
    def diff(sample: Sequence[PlayerResult]) -> float:
        return getattr(pooled_for(sample, better), metric) - getattr(pooled_for(sample, baseline), metric)

    rng = random.Random(seed)
    draws = sorted(diff([rng.choice(results) for _ in results]) for _ in range(rounds))
    return Interval(diff(results), draws[int(0.025 * rounds)], draws[int(0.975 * rounds) - 1])


def summary(results: Sequence[PlayerResult]) -> dict:
    """Return the results as plain data, for saving as JSON."""
    predictors = list(results[0].evaluations) if results else []
    stages = list(dict.fromkeys(s for r in results for e in r.evaluations.values() for s in e.by_stage))
    bands = list(dict.fromkeys(r.data.pick.band for r in results))
    return {
        "players": len(results),
        "moves": pooled_for(results, predictors[0]).examples if predictors else 0,
        "overall": {p: asdict(pooled_for(results, p)) for p in predictors},
        "by_stage": {s: {p: asdict(pooled_for(results, p, s)) for p in predictors} for s in stages},
        "by_band": {b: {p: asdict(pooled_for([r for r in results if r.data.pick.band == b], p)) for p in predictors}
                    for b in bands},
        "calibration": {p: {view: {"error": c.error(), "bins": c.bins()}
                            for view in ("first_choice", "every_move")
                            for c in [pooled_calibration(results, p, view)]}
                        for p in predictors},
    }
