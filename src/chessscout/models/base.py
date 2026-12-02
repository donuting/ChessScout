"""
The interface every move predictor implements, so they can all be scored by the same code.

A predictor is given a position and who is to move in it, and returns a probability for every
legal move. Probabilities, not just a best guess, because a scout needs to say how sure it is.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Collection, Mapping, Optional, Protocol, Sequence

import chess


@dataclass(frozen=True)
class Context:
    """Who is to move, and in what kind of game. Anything unknown is None."""
    player: Optional[str] = None
    rating: Optional[int] = None
    time_control: Optional[int] = None  # starting time per player, in seconds
    played_at: Optional[datetime] = None
    opponent_rating: Optional[int] = None
    increment: Optional[int] = None  # seconds added per move


@dataclass(frozen=True)
class Prediction:
    """
    A probability for each legal move, by SAN, adding up to 1.

    known is False when the predictor had nothing to go on and fell back to a guess, so
    evaluation can report how often each predictor had data.
    """
    probabilities: Mapping[str, float]
    known: bool


@dataclass(frozen=True, eq=False)
class Situation:
    """A position to predict a move in. The board must not be changed afterwards."""
    board: chess.Board
    context: Context = Context()


class Predictor(ABC):
    """Predicts the move played in a situation."""

    name: str = "predictor"

    @abstractmethod
    def predict(self, situation: Situation) -> Prediction:
        """Return a probability for each legal move in the situation."""

    def predict_many(self, situations: Sequence[Situation]) -> list[Prediction]:
        """
        Return a prediction for each situation, in order. Predictors that can answer many at once
        more cheaply, such as one that queries a table, override this.
        """
        return [self.predict(situation) for situation in situations]


class BatchPredictor(Predictor):
    """
    A predictor that works on many situations at once: it implements predict_many, and a single
    prediction is a batch of one.
    """

    def predict(self, situation: Situation) -> Prediction:
        return self.predict_many([situation])[0]

    @abstractmethod
    def predict_many(self, situations: Sequence[Situation]) -> list[Prediction]:
        """Return a prediction for each situation, in order."""


class CachedPredictor(BatchPredictor):
    """
    Another predictor's predictions, remembered by situation, so a prior that several predictors
    lean on is only worked out once. Situations are told apart by identity, not by position.
    """

    def __init__(self, inner: Predictor) -> None:
        self._inner = inner
        self._memo: dict[Situation, Prediction] = {}
        self.name = inner.name

    def predict_many(self, situations: Sequence[Situation]) -> list[Prediction]:
        todo = list(dict.fromkeys(s for s in situations if s not in self._memo))
        if todo:
            self._memo.update(zip(todo, self._inner.predict_many(todo)))
        return [self._memo[s] for s in situations]


@dataclass(frozen=True)
class CountQuery:
    """Which games to count moves from. Anything left as None counts every game."""
    played_before: Optional[datetime] = None
    min_rating: Optional[int] = None  # of the player to move
    max_rating: Optional[int] = None
    time_control: Optional[int] = None


class MoveCounts(Protocol):
    """
    Somewhere to count how often each move was played from a position. Models don't read
    storage themselves; services hand them something that does (the moves table, or a fake in
    tests).
    """

    def count_moves(self, positions: Collection[int], query: CountQuery) -> Mapping[int, Mapping[str, int]]:
        """Return, for each position hash that has any, how many counted games played each move."""
        ...


def legal_moves(board: chess.Board) -> list[str]:
    """Return the legal moves in SAN, in a fixed order."""
    return sorted(board.san(move) for move in board.legal_moves)


def uniform(moves: Sequence[str]) -> dict[str, float]:
    """Return equal probabilities for moves."""
    return {move: 1 / len(moves) for move in moves} if moves else {}


def smoothed(counts: Mapping[str, int], moves: Sequence[str], smoothing: float) -> dict[str, float]:
    """
    Return probabilities for moves from how often each was played, adding smoothing to every
    count first, so no legal move gets probability 0 (additive or "Laplace" smoothing). With no
    counts at all, every move is equally likely.

    >>> smoothed({"e4": 3, "d4": 1}, ["d4", "e4", "c4"], 1.0)
    {'d4': 0.2857142857142857, 'e4': 0.5714285714285714, 'c4': 0.14285714285714285}
    """
    total = sum(counts.get(move, 0) for move in moves) + smoothing * len(moves)
    if total <= 0:
        return uniform(moves)
    return {move: (counts.get(move, 0) + smoothing) / total for move in moves}


def toward(counts: Mapping[str, int], moves: Sequence[str], prior: Mapping[str, float], strength: float) -> dict[str, float]:
    """
    Return probabilities for moves from how often each was played, pulled towards a broader
    prior as if it had been seen in `strength` extra games (a Dirichlet prior, for those who
    know the term). Few games here: close to the prior. Many games: close to the counts.

    >>> toward({"e4": 3}, ["e4", "d4"], {"e4": 0.5, "d4": 0.5}, 2.0)
    {'e4': 0.8, 'd4': 0.2}
    >>> toward({}, ["e4", "d4"], {"e4": 0.9, "d4": 0.1}, 2.0)
    {'e4': 0.9, 'd4': 0.1}
    """
    total = sum(counts.get(move, 0) for move in moves) + strength
    if total <= 0:
        return {move: prior.get(move, 0.0) for move in moves}
    return {move: (counts.get(move, 0) + strength * prior.get(move, 0.0)) / total for move in moves}
