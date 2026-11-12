"""
The view layer: every piece of text the CLI shows is built here.

All functions are pure. They take data and return a string, and never print, so they can be
tested directly. The Traverser (the controller) decides what to show and prints the result.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

from chessscout.display_config import (PADDING_COMMAND, PADDING_NAME, PADDING_NEXT_MOVE, PADDING_RATES,
                                       PADDING_STATS)
from chessscout.position_graph import MoveEdge, Position
from chessscout.stats import WINNERS

UNNAMED = "(None)"
NOT_AN_OPENING = "Not an opening"
SEEN_ABOVE = " (transposition, see above)"

# (usage, description) for every command. Traverser.COMMANDS must be covered by this table;
# tests/test_views.py checks that the two do not drift apart.
HELP_ENTRIES: list[tuple[str, str]] = [
    ("ls [asc|desc|played]", "List common moves from the current position. Optional filters based on playrate."),
    ("cd (move)", "Move to the position after a specified move. Chain moves with '/', e.g. cd e4/e5"),
    ("cd ..", "Move back to the previous position"),
    ("cd ~", "Move back to the starting position"),
    ("stats [tc]", "Display winrate and playrate for this position (alias: info)"),
    ("help", "Display the help menu"),
    ("settc (tc)", "Set the global time control"),
    ("timecontrols", "Display the time controls available"),
    ("tree [depth]", "Display the moves from here, optionally limited to depth levels"),
    ("exit", "Leave the explorer (alias: quit)"),
]


def percentify(val: float, dp: int = 2) -> str:
    """
    Return the value as a string percentage, rounded to dp decimal points.

    >>> percentify(0.7321, 2)
    '73.21%'
    """
    return f"{round(val * 100, dp)}%"


def format_path(path: Sequence[str]) -> str:
    """
    Return the moves as a filesystem-style path, as shown in the prompt.

    >>> format_path([])
    '/'
    >>> format_path(['e4', 'e5'])
    '/e4/e5'
    """
    return "/" + "/".join(path)


def format_stats(position: Position, tc: int, route: Sequence[MoveEdge] = ()) -> str:
    """
    Return the statistics of a position for the given time control, as a printable block.

    route is the moves taken to get here; the last one is what the play rate is reported for.
    """
    data = position.stats
    lines = [
        position.name if position.name else NOT_AN_OPENING,
        f"Move sequence: {[edge.san for edge in route]}",
        f"Chosen Timecontrol: {tc}",
    ]
    if data.get_plays(tc) == 0:
        lines.append(f"<NO DATA FOR TC {tc} SECONDS>")
        return "\n".join(lines)

    lines.append(f"{'GAME RESULT':>{PADDING_STATS}}{'PERCENT':>{PADDING_STATS}}")
    for winner in WINNERS:
        percent = percentify(data.get_winrate(winner, tc), 2)
        lines.append(f"{winner:>{PADDING_STATS}}{percent:>{PADDING_STATS}}")

    lines.append(f"PLAYS: {data.get_plays(tc)}")
    if route:  # the starting position has no previous move to compare against
        lines.append(f"Players played this {percentify(route[-1].get_playrate(tc), 2)} "
                     f"of the time after the previous move.")
    if position.incoming > 1:
        lines.append(f"Transposition: {position.incoming} different moves lead here, "
                     f"and these numbers combine them.")
    return "\n".join(lines)


def format_move_table(moves: Sequence[MoveEdge], tc: int) -> str:
    """Return a table with one row of statistics per move, for the given time control."""
    if not moves:
        return "There's no more moves to list..."

    lines = [f"{'NEXT MOVE':<{PADDING_NEXT_MOVE}}"
             f"{'PLAYRATE':<{PADDING_RATES}}"
             f"{'WHITE WIN':<{PADDING_RATES}}"
             f"{'BLACK WIN':<{PADDING_RATES}}"
             f"{'DRAW':<{PADDING_RATES}}"
             f"{'NAME':<{PADDING_NAME}}".rstrip()]
    for edge in moves:
        data = edge.stats
        name = edge.target.name
        row = (f"{edge.san:<{PADDING_NEXT_MOVE}}"
               f"{percentify(edge.get_playrate(tc), 2):<{PADDING_RATES}}"
               f"{percentify(data.get_winrate('white', tc), 2):<{PADDING_RATES}}"
               f"{percentify(data.get_winrate('black', tc), 2):<{PADDING_RATES}}"
               f"{percentify(data.get_winrate('draw', tc), 2):<{PADDING_RATES}}"
               f"{name if name else UNNAMED:<{PADDING_NAME}}")
        lines.append(row.rstrip())
    return "\n".join(lines)


def format_tree(position: Position, max_depth: Optional[int] = None, move: Optional[str] = None) -> str:
    """
    Return the moves below position as an indented outline (position itself first, labelled with
    the move that reached it, if any).

    If max_depth is given, only that many levels below position are shown, and cut-off branches
    are marked with "...".

    Each position's moves are written out once. If a position comes up again, through another
    move order, it is marked instead. That also keeps the output finite if the graph has a cycle.
    """
    lines: list[str] = []
    _tree_lines(position, move, 0, max_depth, set(), lines)
    return "\n".join(lines)


def _tree_lines(position: Position, move: Optional[str], depth: int, max_depth: Optional[int],
                expanded: set[str], lines: list[str]) -> None:
    """Append the lines for position and what follows it; depth is its indentation level."""
    moves = position.moves
    already_written = bool(moves) and position.key in expanded
    if move is None:
        lines.append('(Root)')  # the starting position is not a move, so it is not drawn like one
    else:
        line = '    ' * depth + '╚══ ' + move
        if position.name:
            line += ' | ' + position.name
        lines.append(line + (SEEN_ABOVE if already_written else ''))

    if already_written:
        return
    if max_depth is not None and depth >= max_depth:
        if moves:
            lines.append('    ' * (depth + 1) + '...')
        return
    expanded.add(position.key)
    for edge in moves:
        _tree_lines(edge.target, edge.san, depth + 1, max_depth, expanded, lines)


def format_help() -> str:
    """Return the help menu."""
    lines = ["Note: tc means time control (game duration in seconds). [] is optional parameter. () is required.",
             "Commands:"]
    for usage, description in HELP_ENTRIES:
        lines.append(f"  {usage:<{PADDING_COMMAND}}- {description}")
    return "\n".join(lines)


def format_timecontrols(time_controls: Iterable[int]) -> str:
    """
    Return the list of available time controls.

    >>> format_timecontrols([60, 180])
    'Time controls available: 60 sec, 180 sec'
    >>> format_timecontrols([])
    'No time controls available.'
    """
    available = sorted(time_controls)
    if not available:
        return "No time controls available."
    return "Time controls available: " + ", ".join(f"{tc} sec" for tc in available)
