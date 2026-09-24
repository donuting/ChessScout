"""
The view layer: every piece of text the CLI shows is built here.

All functions are pure. They take data and return a string, and never print, so they can be
tested directly. The Traverser (the controller) decides what to show and prints the result.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

from chess_data import ChessData, WINNERS
from display_config import PADDING_STATS, PADDING_RATES, PADDING_NEXT_MOVE, PADDING_NAME, PADDING_COMMAND
from move_tree import MoveTree

UNNAMED = "(None)"
NOT_AN_OPENING = "Not an opening"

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
    ("tree [depth]", "Display the move tree constructed, optionally limited to depth levels"),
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


def format_stats(data: ChessData, tc: int) -> str:
    """Return the statistics of a position for the given time control, as a printable block."""
    lines = [
        data.name if data.name else NOT_AN_OPENING,
        f"Move sequence: {data.move_sequence}",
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
    if data.move_sequence:  # the starting position has no previous move to compare against
        lines.append(f"Players played this {percentify(data.get_playrate(tc), 2)} "
                     f"of the time after the previous move.")
    return "\n".join(lines)


def format_move_table(moves: Sequence[MoveTree], tc: int) -> str:
    """Return a table with one row of statistics per move, for the given time control."""
    if not moves:
        return "There's no more moves to list..."

    lines = [f"{'NEXT MOVE':<{PADDING_NEXT_MOVE}}"
             f"{'PLAYRATE':<{PADDING_RATES}}"
             f"{'WHITE WIN':<{PADDING_RATES}}"
             f"{'BLACK WIN':<{PADDING_RATES}}"
             f"{'DRAW':<{PADDING_RATES}}"
             f"{'NAME':<{PADDING_NAME}}".rstrip()]
    for node in moves:
        data = node.data
        row = (f"{node.move:<{PADDING_NEXT_MOVE}}"
               f"{percentify(data.get_playrate(tc), 2):<{PADDING_RATES}}"
               f"{percentify(data.get_winrate('white', tc), 2):<{PADDING_RATES}}"
               f"{percentify(data.get_winrate('black', tc), 2):<{PADDING_RATES}}"
               f"{percentify(data.get_winrate('draw', tc), 2):<{PADDING_RATES}}"
               f"{data.name if data.name else UNNAMED:<{PADDING_NAME}}")
        lines.append(row.rstrip())
    return "\n".join(lines)


def format_tree(node: MoveTree, max_depth: Optional[int] = None) -> str:
    """
    Return the tree below node as an indented outline (node itself first, then descendants).

    If max_depth is given, only that many levels below node are shown, and cut-off branches
    are marked with "...".
    """
    lines: list[str] = []
    _tree_lines(node, 0, max_depth, lines)
    return "\n".join(lines)


def _tree_lines(node: MoveTree, depth: int, max_depth: Optional[int], lines: list[str]) -> None:
    """Append the lines for node and its descendants to lines; depth is node's indentation level."""
    if node.move == '':
        lines.append('(Root)')  # the true root is not a move, so it is not drawn like one
    else:
        line = '    ' * depth + '╚══ ' + node.move
        if node.data.name:
            line += ' | ' + node.data.name
        lines.append(line)

    children = node.next_moves
    if max_depth is not None and depth >= max_depth:
        if children:
            lines.append('    ' * (depth + 1) + '...')
        return
    for child in children:
        _tree_lines(child, depth + 1, max_depth, lines)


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
