"""
GameStats counts games and their results, kept separately for every time control.

It is used both for positions (games that reached a position) and for moves (games that played
a move from a position). It only holds counts and derives rates from them. It does no I/O and
no formatting; see views.py for turning these numbers into text.
"""
from __future__ import annotations

# The game outcomes that get their own win rate. Anything else (e.g. unfinished games,
# recorded as "N/A") still counts as a play, but not as a win for anybody.
WINNERS = ("white", "black", "draw")


class GameStats:
    """Game counts and results per time control."""
    _plays: dict[int, int]
    _wins: dict[int, dict[str, int]]

    def __init__(self) -> None:
        self._plays = {}
        self._wins = {}

    def record_game(self, tc: int, winner: str) -> None:
        """Count one game with time control tc and the given winner."""
        self._plays[tc] = self._plays.get(tc, 0) + 1
        if winner in WINNERS:
            wins = self._wins.setdefault(tc, {})
            wins[winner] = wins.get(winner, 0) + 1

    @property
    def time_controls(self) -> list[int]:
        """Return the (sorted) time controls that at least one counted game used."""
        return sorted(self._plays)

    def get_plays(self, tc: int) -> int:
        """Return how many games were counted with the given time control (0 if none)."""
        return self._plays.get(tc, 0)

    def get_winrate(self, winner: str, tc: int) -> float:
        """
        Return the fraction of counted games, for the given time control, won by winner
        (yes, "draw" counts as a winner here).

        Return 0.0 if there are no games for the time control, or winner is not one of WINNERS.
        """
        plays = self.get_plays(tc)
        if plays == 0:
            return 0.0
        return self._wins.get(tc, {}).get(winner, 0) / plays
