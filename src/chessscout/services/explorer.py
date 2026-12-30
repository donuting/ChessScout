"""Opening names, and checking for a moves table: what interfaces need from ingest and storage."""
from __future__ import annotations

from typing import Mapping, Sequence

import chess

from chessscout.domain.position import position_hash
from chessscout.ingest.openings import get_openings
from chessscout.storage.moves_table import MovesTable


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
