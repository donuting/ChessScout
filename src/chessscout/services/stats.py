"""
GameStats counts games and their results, kept separately for every time control.

It is used both for positions (games that reached a position) and for moves (games that played
a move from a position). It only holds counts and derives rates from them.
"""
from __future__ import annotations

from typing import Optional

from chessscout.domain.game import Result


class GameStats:
    """Game counts and results per time control. Games with no known time control are None."""
    _plays: dict[Optional[int], int]
    _wins: dict[Optional[int], dict[Result, int]]

    def __init__(self) -> None:
        self._plays = {}
        self._wins = {}

    def record_game(self, tc: Optional[int], result: Optional[Result]) -> None:
        """
        Count one game with time control tc and the given result. A game with no result still
        counts as a play, but not as a win for anybody.
        """
        self._plays[tc] = self._plays.get(tc, 0) + 1
        if result is not None:
            wins = self._wins.setdefault(tc, {})
            wins[result] = wins.get(result, 0) + 1

    @property
    def time_controls(self) -> list[int]:
        """Return the (sorted) known time controls that at least one counted game used."""
        return sorted(tc for tc in self._plays if tc is not None)

    def get_plays(self, tc: Optional[int]) -> int:
        """Return how many games were counted with the given time control (0 if none)."""
        return self._plays.get(tc, 0)

    def get_winrate(self, result: Result, tc: Optional[int]) -> float:
        """
        Return the fraction of counted games, for the given time control, with this result.
        Return 0.0 if there are no games for the time control.
        """
        plays = self.get_plays(tc)
        if plays == 0:
            return 0.0
        return self._wins.get(tc, {}).get(result, 0) / plays
