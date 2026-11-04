"""
Build a position graph from games.

The graph follows the games that were actually played: a position is in the graph if at least
one game reached it. Opening names (from the ECO database) are attached to positions that match
a documented opening, but they don't decide what is in the graph.

Statistics are counted while walking each game through the graph once. A board is only set up
the first time a move is seen from a position, so building costs about
(number of games) x (max_plies) dictionary lookups, plus one board update per distinct move.
"""
from typing import Mapping, Optional

import chess
import pandas as pd

from chessscout.position_graph import Position


def position_key(board: chess.Board) -> str:
    """
    Return a string identifying the board's position: piece placement, side to move, castling
    rights and any legal en passant capture. These decide which moves are possible. Move counters
    are left out, so the same position reached by different move orders has the same key.

    >>> position_key(chess.Board())
    'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -'
    """
    return board.epd(en_passant="legal")


def index_openings_by_position(openings: Mapping[tuple[str, ...], str]) -> dict[str, str]:
    """
    Return opening names keyed by position instead of by move sequence, so that an opening is
    recognised however it was reached.

    If several lines reach the same position, the name of the shortest line is used (the first
    one given, if tied). A line with an illegal move can't be placed on a board, so it is skipped.
    """
    names: dict[str, str] = {}
    for sequence in sorted(openings, key=len):
        board = chess.Board()
        try:
            for move in sequence:
                board.push_san(move)
        except ValueError:
            continue
        names.setdefault(position_key(board), openings[sequence])
    return names


def build_graph(games: pd.DataFrame, openings: Optional[Mapping[tuple[str, ...], str]] = None,
                max_plies: int = 5) -> Position:
    """
    Return the starting Position of the graph for the given games, following each game for at
    most max_plies moves (a "ply" is one player's move, so 1. e4 e5 is two plies).

    games needs the columns 'moves' (a list of moves), 'time_control' and 'winner'.

    openings maps move sequences to opening names, used to name the matching positions.
    """
    names = index_openings_by_position(openings) if openings else {}
    start_key = position_key(chess.Board())
    root = Position(start_key, names.get(start_key))
    positions = {start_key: root}

    for moves, tc, winner in zip(games['moves'].tolist(), games['time_control'].tolist(),
                                 games['winner'].tolist()):
        if isinstance(moves, list):  # otherwise a game with no readable moves
            _record_game(root, moves[:max_plies], tc, winner, positions, names)
    return root


def _record_game(root: Position, moves: list[str], tc: int, winner: str,
                 positions: dict[str, Position], names: Mapping[str, str]) -> None:
    """
    Walk one game through the graph, counting it on every position and move it passes.

    Each game counts at most once per position: the walk ends if the game returns to a position
    it already visited. So the play rates of the moves from a position can never add up to more
    than 100%. The walk also ends at an illegal move, keeping what was counted before it.
    """
    root.stats.record_game(tc, winner)
    visited = {root.key}
    node = root
    for san in moves:
        edge = node.get_move(san)
        target = edge.target if edge is not None else _position_after(node, san, positions, names)
        if target is None or target.key in visited:
            return
        if edge is None:
            edge = node.add_move(san, target)
        visited.add(target.key)
        edge.stats.record_game(tc, winner)
        target.stats.record_game(tc, winner)
        node = target


def _position_after(node: Position, san: str, positions: dict[str, Position],
                    names: Mapping[str, str]) -> Optional[Position]:
    """
    Return the position after playing san from node, creating it if it is new.
    Return None if the move is illegal there.
    """
    board = chess.Board()
    board.set_epd(node.key)
    try:
        board.push_san(san)
    except ValueError:
        return None
    key = position_key(board)
    target = positions.get(key)
    if target is None:
        target = Position(key, names.get(key))
        positions[key] = target
    return target
