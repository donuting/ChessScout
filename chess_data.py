"""
ChessData stores the game statistics for one position (a sequence of moves).

It only holds counts and derives rates from them. It does no I/O and no formatting;
see views.py for turning these numbers into text.
"""
from __future__ import annotations

from typing import Optional

# The game outcomes that get their own win rate. Anything else (e.g. unfinished games,
# recorded as "N/A") still counts as a play, but not as a win for anybody.
WINNERS = ("white", "black", "draw")


class ChessData:
    """
    Statistics for a single position, kept separately for every time control.

    Instance Attributes:
    - name: The opening's name, or None if this sequence is not a documented opening
    - move_sequence: The moves played to reach this position
    """
    name: Optional[str]
    move_sequence: list[str]
    _plays: dict[int, int]
    _wins: dict[int, dict[str, int]]
    _parent: Optional[ChessData]

    def __init__(self, move_sequence: list[str], name: Optional[str] = None,
                 parent: Optional[ChessData] = None) -> None:
        """
        Create empty statistics for the given move sequence.

        parent is the data of the position one move earlier. A move's play rate is defined
        relative to it (how often was this move chosen from there?), so it is needed to
        compute get_playrate. The starting position has no parent.
        """
        self.name = name
        self.move_sequence = list(move_sequence)
        self._parent = parent
        self._plays = {}
        self._wins = {}

    def record_game(self, tc: int, winner: str) -> None:
        """Count one game that reached this position, with time control tc and the given winner."""
        self._plays[tc] = self._plays.get(tc, 0) + 1
        if winner in WINNERS:
            wins = self._wins.setdefault(tc, {})
            wins[winner] = wins.get(winner, 0) + 1

    @property
    def time_controls(self) -> list[int]:
        """Return the (sorted) time controls that at least one game reaching this position used."""
        return sorted(self._plays)

    def get_plays(self, tc: int) -> int:
        """Return how many games reached this position with the given time control (0 if none)."""
        return self._plays.get(tc, 0)

    def get_playrate(self, tc: int) -> float:
        """
        Return the fraction of games that, having reached the previous position, then played
        into this one, for the given time control.

        Return 0.0 if there is no data (this also covers the previous position having no games,
        so nothing here divides by zero). The starting position has a play rate of 1.0 if any
        games exist.
        """
        plays = self.get_plays(tc)
        reached_previous = self._parent.get_plays(tc) if self._parent else plays
        return plays / reached_previous if reached_previous > 0 else 0.0

    def get_winrate(self, winner: str, tc: int) -> float:
        """
        Return the fraction of games at this position, for the given time control, won by winner
        (yes, "draw" counts as a winner here).

        Return 0.0 if there are no games for the time control, or winner is not one of WINNERS.
        """
        plays = self.get_plays(tc)
        if plays == 0:
            return 0.0
        return self._wins.get(tc, {}).get(winner, 0) / plays
