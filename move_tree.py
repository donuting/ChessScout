"""
A doubly-linked tree of chess moves. Every node holds the statistics (ChessData) for the
sequence of moves leading to it.

The root of a MoveTree is the starting board (no moves): its move is "" and it has no parent.
This module is only the data structure. Building a tree from games lives in tree_builder.py
and turning one into text lives in views.py.
"""
from __future__ import annotations

from typing import Optional

from chess_data import ChessData


class MoveTree:
    """A Tree of Chess Moves. Legality is not checked."""
    move: str
    data: ChessData
    parent: Optional[MoveTree]
    _children: dict[str, MoveTree]

    def __init__(self, move: str, data: ChessData, parent: Optional[MoveTree] = None) -> None:
        self.move = move
        self.data = data
        self.parent = parent
        self._children = {}

    @property
    def next_moves(self) -> list[MoveTree]:
        """Return the child nodes (one per distinct next move), in the order they were added."""
        return list(self._children.values())

    def get_child(self, move: str) -> Optional[MoveTree]:
        """Return the child reached by playing move, or None if there is none."""
        return self._children.get(move)

    def add_child(self, move: str, data: ChessData) -> MoveTree:
        """
        Add and return a new child for move. If a child for this move already exists, it is
        returned unchanged and data is ignored.
        """
        existing = self._children.get(move)
        if existing is not None:
            return existing
        child = MoveTree(move, data, self)
        self._children[move] = child
        return child

    def get_path(self) -> list[str]:
        """Return the sequence of moves to get to this node (empty for the root)."""
        path: list[str] = []
        node = self
        while node.parent is not None:
            path.append(node.move)
            node = node.parent
        path.reverse()
        return path
