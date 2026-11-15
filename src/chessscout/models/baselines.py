"""
Baseline predictors: the simplest ways to guess a move, which later models have to beat.

- UniformPredictor: every legal move is equally likely. The floor.
- PopularityPredictor: moves are as likely as they were popular in other people's games.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from typing import Optional, Sequence

from chessscout.domain.position import position_hash
from chessscout.models.base import (CountQuery, MoveCounts, Prediction, Predictor, Situation, legal_moves, smoothed,
                                    uniform)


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
    - smoothing: Added to every legal move's count.

    A position with no counted games gets a uniform guess, marked not known.
    """

    def __init__(self, counts: MoveCounts, played_before: Optional[datetime] = None,
                 rating_band: Optional[int] = None, same_time_control: bool = False,
                 smoothing: float = 1.0, name: str = "popularity") -> None:
        if rating_band is not None and rating_band < 1:
            raise ValueError("rating_band must be at least 1")
        self._counts = counts
        self._query = CountQuery(played_before=played_before)
        self._rating_band = rating_band
        self._same_time_control = same_time_control
        self._smoothing = smoothing
        self.name = name

    def predict(self, situation: Situation) -> Prediction:
        return self.predict_many([situation])[0]

    def predict_many(self, situations: Sequence[Situation]) -> list[Prediction]:
        # Situations that share a query are counted together, in one lookup.
        groups: dict[CountQuery, list[int]] = defaultdict(list)
        for i, situation in enumerate(situations):
            groups[self._query_for(situation)].append(i)
        hashes = [position_hash(situation.board) for situation in situations]
        predictions: dict[int, Prediction] = {}
        for query, members in groups.items():
            found = self._counts.count_moves({hashes[i] for i in members}, query)
            for i in members:
                counts = found.get(hashes[i], {})
                moves = legal_moves(situations[i].board)
                known = any(move in counts for move in moves)
                probabilities = smoothed(counts, moves, self._smoothing) if known else uniform(moves)
                predictions[i] = Prediction(probabilities, known)
        return [predictions[i] for i in range(len(situations))]

    def _query_for(self, situation: Situation) -> CountQuery:
        query = self._query
        context = situation.context
        if self._rating_band is not None and context.rating is not None:
            low = context.rating // self._rating_band * self._rating_band
            query = replace(query, min_rating=low, max_rating=low + self._rating_band - 1)
        if self._same_time_control and context.time_control is not None:
            query = replace(query, time_control=context.time_control)
        return query
