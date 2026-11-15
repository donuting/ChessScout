"""
Baseline predictors: the simplest ways to guess a move, which later models have to beat.

- UniformPredictor: every legal move is equally likely. The floor.
- PopularityPredictor: moves are as likely as they were popular in other people's games.
- HistoryPredictor: moves are as likely as this player chose them before.

Either can be given a broader predictor as its prior: with few games of its own it leans on the
prior, and with many it trusts its own counts. Chaining them, each level of detail backs off to
the one below: this player -> players of a similar rating -> everyone.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from typing import Iterable, Mapping, Optional, Sequence

import chess

from chessscout.domain.position import position_hash
from chessscout.models.base import (CountQuery, MoveCounts, Prediction, Predictor, Situation, legal_moves, smoothed,
                                    toward, uniform)


class UniformPredictor(Predictor):
    """Every legal move is equally likely. It never has data, so it is never 'known'."""

    name = "uniform"

    def predict(self, situation: Situation) -> Prediction:
        return Prediction(uniform(legal_moves(situation.board)), known=False)


class PopularityPredictor(Predictor):
    """
    Moves are as likely as they were popular: how often counted games played each one from the
    same position, with additive smoothing so unplayed legal moves keep a little probability.

    - counts: Where the games are counted, usually the moves table.
    - played_before: Only count games played before this time. Set it to the start of the games
      being predicted, so the predictor never learns from the future.
    - rating_band: If given, only count moves by players in the same band of this width as the
      player to move (e.g. 200: a 1650 player is compared with 1600-1799).
    - same_time_control: Only count games at the time control being predicted.
    - smoothing: Added to every legal move's count, when there is no prior.
    - prior, strength: A broader predictor to lean on, as if it had been seen in `strength`
      extra games. Used instead of smoothing.

    A position with no counted games gets the prior's prediction, or else a uniform guess,
    marked not known.
    """

    def __init__(self, counts: MoveCounts, played_before: Optional[datetime] = None,
                 rating_band: Optional[int] = None, same_time_control: bool = False,
                 smoothing: float = 1.0, prior: Optional[Predictor] = None, strength: float = 10.0,
                 name: str = "popularity") -> None:
        if rating_band is not None and rating_band < 1:
            raise ValueError("rating_band must be at least 1")
        self._counts = counts
        self._query = CountQuery(played_before=played_before)
        self._rating_band = rating_band
        self._same_time_control = same_time_control
        self._smoothing = smoothing
        self._prior = prior
        self._strength = strength
        self.name = name

    def predict(self, situation: Situation) -> Prediction:
        return self.predict_many([situation])[0]

    def predict_many(self, situations: Sequence[Situation]) -> list[Prediction]:
        # Situations that share a query are counted together, in one lookup.
        groups: dict[CountQuery, list[int]] = defaultdict(list)
        for i, situation in enumerate(situations):
            groups[self._query_for(situation)].append(i)
        hashes = [position_hash(situation.board) for situation in situations]
        counts: dict[int, Mapping[str, int]] = {}
        for query, members in groups.items():
            found = self._counts.count_moves({hashes[i] for i in members}, query)
            for i in members:
                counts[i] = found.get(hashes[i], {})
        return _combine(situations, [counts[i] for i in range(len(situations))], self._prior, self._strength,
                        self._smoothing)

    def _query_for(self, situation: Situation) -> CountQuery:
        query = self._query
        context = situation.context
        if self._rating_band is not None and context.rating is not None:
            low = context.rating // self._rating_band * self._rating_band
            query = replace(query, min_rating=low, max_rating=low + self._rating_band - 1)
        if self._same_time_control and context.time_control is not None:
            query = replace(query, time_control=context.time_control)
        return query


PositionCounts = Mapping[int, Mapping[str, int]]


def count_history(moves: Iterable[tuple[chess.Board, str]]) -> dict[int, Counter[str]]:
    """Return how often each move was chosen in each position (by hash), from (board, move) pairs."""
    history: dict[int, Counter[str]] = defaultdict(Counter)
    for board, move in moves:
        history[position_hash(board)][move] += 1
    return dict(history)


class HistoryPredictor(Predictor):
    """
    Moves are as likely as the player chose them before in the same position: history is what
    count_history returns for their earlier games. With a prior (e.g. popularity), positions the
    player has rarely reached lean on it; without one, counts are smoothed like popularity's.
    """

    def __init__(self, history: PositionCounts, prior: Optional[Predictor] = None, strength: float = 10.0,
                 smoothing: float = 1.0, name: str = "history") -> None:
        self._history = history
        self._prior = prior
        self._strength = strength
        self._smoothing = smoothing
        self.name = name

    def predict(self, situation: Situation) -> Prediction:
        return self.predict_many([situation])[0]

    def predict_many(self, situations: Sequence[Situation]) -> list[Prediction]:
        counts = [self._history.get(position_hash(situation.board), {}) for situation in situations]
        return _combine(situations, counts, self._prior, self._strength, self._smoothing)


def _combine(situations: Sequence[Situation], counts: Sequence[Mapping[str, int]], prior: Optional[Predictor],
             strength: float, smoothing: float) -> list[Prediction]:
    """Return predictions from each situation's counts, leaning on the prior if there is one."""
    priors = prior.predict_many(situations) if prior is not None else [None] * len(situations)
    predictions = []
    for situation, here, from_prior in zip(situations, counts, priors):
        moves = legal_moves(situation.board)
        known = any(move in here for move in moves)
        if from_prior is not None:
            predictions.append(Prediction(toward(here, moves, from_prior.probabilities, strength),
                                          known or from_prior.known))
        else:
            predictions.append(Prediction(smoothed(here, moves, smoothing) if known else uniform(moves), known))
    return predictions
