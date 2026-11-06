"""
A graph of chess positions, joined by the moves played between them.

The same position can be reached by different move orders (1. d4 Nf6 2. c4 and 1. c4 Nf6 2. d4),
so a position can have several incoming moves. That makes this a graph rather than a tree, and
it can even contain cycles when pieces shuffle back and forth, so walking it must not assume
that it ends. A position has no single parent: anything that needs "the way back" has to
remember the route it took (see Traverser).

This module is only the data structure. Building one from games lives in graph_builder.py and
turning one into text lives in views.py.
"""
from __future__ import annotations

from typing import Optional

from chessscout.services.stats import GameStats


class Position:
    """
    One chess position.

    Instance Attributes:
    - key: Identifies the position (see graph_builder.position_key)
    - name: The opening's name, or None if this is not a documented opening
    - stats: The games that reached this position, by any move order
    - incoming: How many different moves lead here. More than 1 means move orders merge here.
    """
    key: str
    name: Optional[str]
    stats: GameStats
    incoming: int
    _moves: dict[str, MoveEdge]

    def __init__(self, key: str, name: Optional[str] = None) -> None:
        self.key = key
        self.name = name
        self.stats = GameStats()
        self.incoming = 0
        self._moves = {}

    @property
    def moves(self) -> list[MoveEdge]:
        """Return the moves played from this position, in the order they were first seen."""
        return list(self._moves.values())

    def get_move(self, san: str) -> Optional[MoveEdge]:
        """Return the move with this algebraic notation, or None if it was never played from here."""
        return self._moves.get(san)

    def add_move(self, san: str, target: Position) -> MoveEdge:
        """
        Add and return the move san, leading to target. If the move already exists, it is
        returned unchanged and target is ignored.
        """
        existing = self._moves.get(san)
        if existing is not None:
            return existing
        edge = MoveEdge(san, self, target)
        self._moves[san] = edge
        target.incoming += 1
        return edge


class MoveEdge:
    """
    A move played from one position to another.

    Instance Attributes:
    - san: The move in standard algebraic notation
    - source: The position the move was played from
    - target: The position the move leads to
    - stats: The games that played this move from source
    """
    san: str
    source: Position
    target: Position
    stats: GameStats

    def __init__(self, san: str, source: Position, target: Position) -> None:
        self.san = san
        self.source = source
        self.target = target
        self.stats = GameStats()

    def get_playrate(self, tc: int) -> float:
        """
        Return the fraction of games at source, for the given time control, that played this
        move. Return 0.0 if source has no games for it, so nothing here divides by zero.
        """
        reached_source = self.source.stats.get_plays(tc)
        return self.stats.get_plays(tc) / reached_source if reached_source > 0 else 0.0
