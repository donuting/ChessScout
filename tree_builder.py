"""
Build a MoveTree from games.

The tree follows the games that were actually played: a position is in the tree if at least
one game reached it. Opening names (from the ECO database) are attached to positions that
match a documented opening, but they don't decide what is in the tree.

Statistics are counted while walking each game down the tree once, so building costs about
(number of games) x (max_plies) no matter how large the tree gets.
"""
from typing import Mapping, Optional

import pandas as pd

from chess_data import ChessData
from move_tree import MoveTree


def build_tree(games: pd.DataFrame, openings: Optional[Mapping[tuple[str, ...], str]] = None,
               max_plies: int = 5, include_unplayed_openings: bool = False) -> MoveTree:
    """
    Return the root MoveTree for the given games, going at most max_plies moves deep
    (a "ply" is one player's move, so 1. e4 e5 is two plies).

    games needs the columns 'moves' (a list of moves), 'time_control' and 'winner'.

    openings maps move sequences to opening names, used to name the matching positions.

    If include_unplayed_openings is True, documented opening lines that no game played are
    also added (with zero plays) so that they can still be browsed.
    """
    names = openings if openings is not None else {}
    root = MoveTree("", ChessData([]))

    for moves, tc, winner in zip(games['moves'].tolist(), games['time_control'].tolist(),
                                 games['winner'].tolist()):
        if not isinstance(moves, list):  # a game with no readable moves
            continue
        node = root
        node.data.record_game(tc, winner)
        for move in moves[:max_plies]:
            node = _child(node, move, names)
            node.data.record_game(tc, winner)

    if include_unplayed_openings:
        for sequence in names:
            if len(sequence) <= max_plies:
                node = root
                for move in sequence:
                    node = _child(node, move, names)

    return root


def _child(node: MoveTree, move: str, names: Mapping[tuple[str, ...], str]) -> MoveTree:
    """Return node's child for move, creating it (named, if it is a documented opening) if needed."""
    child = node.get_child(move)
    if child is None:
        sequence = node.get_path() + [move]
        child = node.add_child(move, ChessData(sequence, names.get(tuple(sequence)), node.data))
    return child
