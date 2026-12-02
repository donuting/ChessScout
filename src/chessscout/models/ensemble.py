"""
Two predictors' probabilities mixed into one.

Two predictors that are good at different moves can do better together than either alone. In
the comparison with Maia-2 (docs/writeup.md), the fine-tuned network knows the player's first
moves and Maia-2 knows the positions that follow, and a blend of the two beat both.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

from chessscout.models.base import BatchPredictor, Prediction, Predictor, Situation

MODES = ("geometric", "linear")
FLOOR = 1e-12  # the smallest probability taken a logarithm of, so a 0 can't wipe out a move


def blend(first: Mapping[str, float], second: Mapping[str, float], weight: float,
          mode: str = "geometric") -> dict[str, float]:
    """
    Return the moves' probabilities mixed, with weight on first and 1 - weight on second.

    - linear: weight × first + (1 - weight) × second, an average of the two.
    - geometric: first^weight × second^(1 - weight), scaled to add up to 1 (a "product of
      experts"). A move both like does well; a move one of them thinks unlikely is held back.

    >>> blend({"e4": 0.8, "d4": 0.2}, {"e4": 0.2, "d4": 0.8}, 0.5, "linear")
    {'e4': 0.5, 'd4': 0.5}
    >>> p = blend({"e4": 0.9, "d4": 0.1}, {"e4": 0.5, "d4": 0.5}, 0.5)
    >>> round(p["e4"], 3), round(p["d4"], 3)
    (0.75, 0.25)
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not 0 <= weight <= 1:
        raise ValueError("weight must be from 0 to 1")
    moves = list(first)
    if mode == "linear":
        mixed = {m: weight * first[m] + (1 - weight) * second.get(m, 0.0) for m in moves}
    else:
        logs = {m: weight * math.log(max(first[m], FLOOR)) + (1 - weight) * math.log(max(second.get(m, 0.0), FLOOR))
                for m in moves}
        top = max(logs.values(), default=0.0)
        mixed = {m: math.exp(value - top) for m, value in logs.items()}
    total = sum(mixed.values())
    return {m: value / total for m, value in mixed.items()} if total > 0 else mixed


class BlendPredictor(BatchPredictor):
    """Two predictors' probabilities blended (see blend). Known if either was."""

    def __init__(self, first: Predictor, second: Predictor, weight: float, mode: str = "geometric",
                 name: str = "") -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self._first, self._second, self.weight, self.mode = first, second, weight, mode
        self.name = name or f"{mode} blend w{weight:g}"

    def predict_many(self, situations: Sequence[Situation]) -> list[Prediction]:
        return [Prediction(blend(a.probabilities, b.probabilities, self.weight, self.mode), a.known or b.known)
                for a, b in zip(self._first.predict_many(situations), self._second.predict_many(situations))]
