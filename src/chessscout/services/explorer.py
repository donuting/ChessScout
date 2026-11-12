"""Exploring how positions were played: the questions any interface can ask of the graph."""
from typing import Optional

from chessscout.ingest.openings import get_openings
from chessscout.services.position_graph import MoveEdge, Position

MOVE_VIEWS = ('asc', 'desc', 'played')


def list_moves(position: Position, tc: int, view: Optional[str] = None) -> list[MoveEdge]:
    """
    Return the moves played from position, for the given time control.

    view is one of MOVE_VIEWS: sorted by playrate ('asc' or 'desc'), or only the moves with games
    at this time control ('played'). With no view, moves are in the order they were first seen.
    """
    moves = position.moves
    if view == 'asc':
        return sorted(moves, key=lambda edge: edge.get_playrate(tc))
    if view == 'desc':
        return sorted(moves, key=lambda edge: edge.get_playrate(tc), reverse=True)
    if view == 'played':
        return [edge for edge in moves if edge.stats.get_plays(tc) > 0]
    return moves


def available_time_controls(position: Position) -> list[int]:
    """Return the time controls of the games at position that a user can choose between."""
    return [tc for tc in position.stats.time_controls if tc > 0]


def opening_names(max_plies: int) -> dict[tuple[str, ...], str]:
    """
    Return the bundled opening names for lines up to max_plies long, by move sequence.
    Raise FileNotFoundError if the bundled files are missing.
    """
    return get_openings(max_moves=max_plies)
