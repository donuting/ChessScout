"""
Exporting training examples for a move-prediction network from a moves table.

The moves table stores position hashes, which a network can't learn from, so each game is
replayed to get its boards back. Every counted move becomes an example: the position it was
played from (see models.encoding), the rating of the player who played it, and the move.

Some games are held back for validation, so training can be checked on positions the network
hasn't seen. They are chosen by game, not by position: positions from one game are alike, and
splitting a game between the two would make validation look better than it is.

Which games may be used is up to the caller. For the Phase 2 test players, the September
population sample is safe as a whole: evaluation leaves out any player whose validation games
start before the sample ends (evaluation_players.after_population), so none of the games here
were played after a game the network will be scored on.
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Optional

import chess

from chessscout.models.encoding import board_fields
from chessscout.storage.moves_table import GameMoves, MoveFilter, MovesTable
from chessscout.storage.training_examples import ExampleWriter, Row

DEFAULT_VALIDATION_SHARE = 0.05
TRAIN_FILE = os.path.join("train", "examples.parquet")
VALIDATION_FILE = os.path.join("validation", "examples.parquet")


class ExportExistsError(Exception):
    """Raised when asked to export to a folder that already holds data."""


@dataclass(frozen=True)
class ExportReport:
    games: int
    train_examples: int
    validation_examples: int
    validation_games: int
    skipped_moves: int  # moves that couldn't be replayed; games end before them
    seconds: float
    bytes: int


def is_validation_game(game_id: str, share: float) -> bool:
    """
    Return whether the game is held back for validation. Decided by a hash of its id, so the
    same games are chosen every time, on any machine.

    >>> is_validation_game("abcdefgh", 0.0), is_validation_game("abcdefgh", 1.0)
    (False, True)
    """
    digest = hashlib.blake2b(game_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % 10_000 < round(share * 10_000)


def game_examples(game: GameMoves) -> tuple[list[Row], int]:
    """
    Return the examples in a game, and how many of its moves couldn't be played (a move that
    isn't legal ends the game there, as in the moves table).
    """
    board = chess.Board()
    rows: list[Row] = []
    for ply, (san, rating) in enumerate(zip(game.moves, game.ratings)):
        try:
            move = board.parse_san(san)
        except ValueError:
            return rows, len(game.moves) - ply
        f = board_fields(board)
        rows.append((f.pawns, f.knights, f.bishops, f.rooks, f.queens, f.kings, f.white, f.black,
                     f.white_to_move, f.castling, f.en_passant, rating, game.time_control, ply, move.uci()))
        board.push(move)
    return rows, 0


def export_training_data(population: str, out: str, validation_share: float = DEFAULT_VALIDATION_SHARE,
                         played_before: Optional[datetime] = None, max_games: Optional[int] = None,
                         buckets: int = 16) -> ExportReport:
    """
    Write an example for every counted move in the moves table at population to out/train and
    out/validation, holding back about validation_share of the games for validation. Only games
    started before played_before are used, if given, and at most max_games games.
    """
    if not 0 <= validation_share <= 1:
        raise ValueError("validation_share must be between 0 and 1")
    if os.path.isdir(out) and os.listdir(out):
        raise ExportExistsError(f"{out} already has data. Choose another folder.")
    start = time.perf_counter()
    games = validation_games = skipped = 0
    train_path, validation_path = os.path.join(out, TRAIN_FILE), os.path.join(out, VALIDATION_FILE)
    with MovesTable(population) as table, ExampleWriter(train_path) as train, \
            ExampleWriter(validation_path) as validation:
        for game in _limited(table.games(MoveFilter(played_before=played_before), buckets), max_games):
            games += 1
            held_back = is_validation_game(game.game_id, validation_share)
            validation_games += held_back
            rows, unplayable = game_examples(game)
            skipped += unplayable
            writer = validation if held_back else train
            for row in rows:
                writer.add(row)
    size = sum(os.path.getsize(path) for path in (train_path, validation_path))
    return ExportReport(games, train.rows, validation.rows, validation_games, skipped,
                        time.perf_counter() - start, size)


def _limited(games: Iterable[GameMoves], max_games: Optional[int]) -> Iterable[GameMoves]:
    for count, game in enumerate(games):
        if max_games is not None and count >= max_games:
            return
        yield game
