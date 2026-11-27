"""
Exploring how positions were played: the questions any interface can ask, answered from the
moves table.

A line is the moves played from the starting position, e.g. ("e4", "e5"). Different lines can
reach the same position; the answers are about the position, combining every line that got there.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Optional, Sequence

import chess

from chessscout.domain.position import position_hash
from chessscout.ingest.openings import get_openings
from chessscout.storage.moves_table import MoveFilter, MovesTable, Outcomes

MOVE_VIEWS = ('asc', 'desc', 'played')

Line = tuple[str, ...]


@dataclass(frozen=True)
class MoveReport:
    """A move played from a position, at one time control."""
    move: str
    outcomes: Outcomes  # the games at this time control that played it
    playrate: float  # their share of the games at the position, at this time control
    name: Optional[str]  # the opening's name for the position it leads to


@dataclass(frozen=True)
class PositionReport:
    """A position, at one time control."""
    line: Line
    name: Optional[str]
    outcomes: Outcomes  # the games at this time control that reached it, by any line
    playrate: Optional[float]  # how often the line's last move was chosen; None at the start
    incoming: int  # how many different moves lead here, in any game


@dataclass(frozen=True)
class TreeNode:
    """
    A position in the tree of moves played, reached by move (None at the top).

    - seen_above: the position's moves were already written out higher up the tree
    - cut: it has moves, but the depth limit stopped before them
    """
    move: Optional[str]
    name: Optional[str]
    children: tuple[TreeNode, ...] = ()
    seen_above: bool = False
    cut: bool = False


class Explorer:
    """Answers questions about the games in a moves table, followed for at most max_plies moves."""

    def __init__(self, table: MovesTable, max_plies: int,
                 names: Optional[Mapping[tuple[str, ...], str]] = None) -> None:
        self._table = table
        self._where = MoveFilter(max_plies=max_plies)
        self._names = opening_names_by_hash(names) if names else {}

    def close(self) -> None:
        self._table.close()

    def __enter__(self) -> Explorer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def time_controls(self) -> list[int]:
        """Return the time controls of the games that a user can choose between."""
        return [tc for tc in self._table.time_controls() if tc > 0]

    def most_common_time_control(self) -> Optional[int]:
        return self._table.most_common_time_control()

    def can_play(self, line: Line, move: str) -> bool:
        """Return whether any game played move after line."""
        return move in self._moves_played(line_hash(line))

    def position(self, line: Line, tc: int) -> PositionReport:
        """Return what happened in the games that reached the position after line, at time control tc."""
        current = line_hash(line)
        playrate = None
        if line:
            previous = line_hash(line[:-1])
            playrate = _share(self._games_with_move(previous, line[-1], tc), self._games_at(previous, tc))
        return PositionReport(line, self._names.get(current), self._table.position_outcomes(current, self._at(tc)),
                              playrate, self._table.incoming_moves(current, self._where))

    def moves(self, line: Line, tc: int, view: Optional[str] = None) -> list[MoveReport]:
        """
        Return the moves played after line, at time control tc.

        Every move any game played is listed, most played first, even with no games at this time
        control. view is one of MOVE_VIEWS: sorted by playrate ('asc' or 'desc'), or only the moves
        with games at this time control ('played').
        """
        current = line_hash(line)
        at_tc = {entry.move: entry.outcomes for entry in self._table.move_outcomes(current, self._at(tc))}
        games_here = self._games_at(current, tc)
        board = line_board(line)
        reports = []
        for move in self._moves_played(current):
            outcomes = at_tc.get(move, Outcomes(0, 0, 0, 0))
            reports.append(MoveReport(move, outcomes, _share(outcomes.games, games_here),
                                      self._names.get(_hash_after(board, move))))
        if view == 'asc':
            return sorted(reports, key=lambda report: report.playrate)
        if view == 'desc':
            return sorted(reports, key=lambda report: report.playrate, reverse=True)
        if view == 'played':
            return [report for report in reports if report.outcomes.games > 0]
        return reports

    def tree(self, line: Line, max_depth: Optional[int] = None) -> TreeNode:
        """
        Return the moves played from the position after line, as a tree, at most max_depth levels deep.

        Each position's moves are written out once. If a position comes up again through another
        move order, it is marked instead. That also keeps the tree finite if games form a cycle.
        """
        expanded: set[int] = set()
        moves_at = self._moves_within(line_board(line), max_depth)

        def build(board: chess.Board, move: Optional[str], depth: int) -> TreeNode:
            current = position_hash(board)
            name = self._names.get(current)
            moves = moves_at.get(current, [])
            if moves and current in expanded:
                return TreeNode(move, name, seen_above=True)
            if max_depth is not None and depth >= max_depth:
                return TreeNode(move, name, cut=bool(moves))
            expanded.add(current)
            children = []
            for next_move in moves:
                children.append(build(_after(board, next_move), next_move, depth + 1))
            return TreeNode(move, name, tuple(children))

        return build(line_board(line), line[-1] if line else None, 0)

    def _moves_within(self, board: chess.Board, max_depth: Optional[int]) -> dict[int, list[str]]:
        """
        Return the moves played from every position within max_depth moves of board, by position.
        One query per level instead of one per position: on 100,000 games that made a depth-2
        tree several times faster.
        """
        moves_at: dict[int, list[str]] = {}
        level = {position_hash(board): board}
        depth = 0
        while level:
            found = self._table.moves_from(level, self._where)
            for position in level:
                moves_at[position] = [entry.move for entry in found.get(position, [])]
            if max_depth is not None and depth >= max_depth:
                break
            next_level: dict[int, chess.Board] = {}
            for position, parent in level.items():
                for move in moves_at[position]:
                    child = _after(parent, move)
                    key = position_hash(child)
                    if key not in moves_at and key not in next_level:
                        next_level[key] = child
            level = next_level
            depth += 1
        return moves_at

    def _at(self, tc: int) -> MoveFilter:
        return replace(self._where, time_controls=[tc])

    def _moves_played(self, position: int) -> list[str]:
        return [entry.move for entry in self._table.move_outcomes(position, self._where)]

    def _games_at(self, position: int, tc: int) -> int:
        return self._table.position_outcomes(position, self._at(tc)).games

    def _games_with_move(self, position: int, move: str, tc: int) -> int:
        for entry in self._table.move_outcomes(position, self._at(tc)):
            if entry.move == move:
                return entry.outcomes.games
        return 0


def open_explorer(root: str, max_plies: int, names: Optional[Mapping[tuple[str, ...], str]] = None) -> Explorer:
    """Return an Explorer over the moves table at root."""
    return Explorer(MovesTable(root), max_plies, names)


def has_table(root: str) -> bool:
    """Return whether root holds a moves table."""
    with MovesTable(root) as table:
        return table.has_data()


def opening_names(max_plies: int) -> dict[tuple[str, ...], str]:
    """
    Return the bundled opening names for lines up to max_plies long, by move sequence.
    Raise FileNotFoundError if the bundled files are missing.
    """
    return get_openings(max_moves=max_plies)


def opening_names_by_hash(openings: Mapping[tuple[str, ...], str]) -> dict[int, str]:
    """
    Return opening names keyed by position instead of by move sequence, so that an opening is
    recognised however it was reached.

    If several lines reach the same position, the name of the shortest line is used (the first
    one given, if tied). A line with an illegal move can't be placed on a board, so it is skipped.
    """
    names: dict[int, str] = {}
    for sequence in sorted(openings, key=len):
        try:
            board = line_board(sequence)
        except ValueError:
            continue
        names.setdefault(position_hash(board), openings[sequence])
    return names


def line_board(line: Sequence[str]) -> chess.Board:
    """Return the board after playing line. Raise ValueError if a move is illegal."""
    board = chess.Board()
    for move in line:
        board.push_san(move)
    return board


def line_hash(line: Sequence[str]) -> int:
    """Return the hash of the position after playing line."""
    return position_hash(line_board(line))


def _after(board: chess.Board, move: str) -> chess.Board:
    """Return a new board with move (in SAN) played after board, which is left as it was."""
    child = board.copy(stack=False)
    child.push_san(move)
    return child


def _hash_after(board: chess.Board, move: str) -> int:
    return position_hash(_after(board, move))


def _share(part: int, whole: int) -> float:
    return part / whole if whole > 0 else 0.0
