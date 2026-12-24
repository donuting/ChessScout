"""Building the moves table from .pgn files, optionally with several processes."""
from __future__ import annotations

import itertools
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

import pyarrow as pa

from chessscout.ingest.pgn import read_pgn, read_pgn_text, split_pgn, split_pgn_text
from chessscout.storage.moves_table import (BATCH_ROWS, DEFAULT_MAX_PLIES, HashCache, Row, compact, rows_for_game,
                                            rows_to_table, write_games, write_rows)

GAMES_PER_CHUNK = 2_000

__all__ = ["BATCH_ROWS", "DEFAULT_MAX_PLIES", "GAMES_PER_CHUNK", "BuildReport", "TableExistsError",
           "build_moves_table"]


class TableExistsError(Exception):
    """Raised when asked to build a table where one already is, without appending."""


@dataclass(frozen=True)
class BuildReport:
    games: int
    rows: int
    seconds: float
    cache_hit_rate: Optional[float]  # None when built with several processes


def build_moves_table(paths: Iterable[str], root: str, max_plies: int = DEFAULT_MAX_PLIES,
                      max_games: Optional[int] = None, workers: int = 1, append: bool = False,
                      allow_truncated: bool = False, compact_after: bool = True) -> BuildReport:
    """
    Read the games in paths (.pgn or .pgn.zst) into the moves table at root, following each game
    for at most max_plies moves, and stopping after max_games games if given.

    With workers above 1, games are parsed in that many processes; the result is the same.
    Refuses to add to an existing table unless append is True. Afterwards, each month is merged
    into one sorted file for fast lookups, unless compact_after is False. That needs free disk
    space about the size of the largest month.
    """
    paths = list(paths)
    if not append and os.path.isdir(root) and os.listdir(root):
        raise TableExistsError(f"{root} already has data. Choose another folder, or append to it.")
    start = time.perf_counter()
    if workers <= 1:
        games, rows, cache = _build_serial(paths, root, max_plies, max_games, allow_truncated)
        total = cache.hits + cache.misses
        hit_rate = cache.hits / total if total else None
    else:
        games, rows = _build_parallel(paths, root, max_plies, max_games, workers, allow_truncated)
        hit_rate = None
    if compact_after and os.path.isdir(root):
        compact(root)
    return BuildReport(games, rows, time.perf_counter() - start, hit_rate)


def _build_serial(paths: list[str], root: str, max_plies: int, max_games: Optional[int],
                  allow_truncated: bool) -> tuple[int, int, HashCache]:
    cache = HashCache()
    games = itertools.islice(read_pgn(paths, max_plies, allow_truncated), max_games)
    result = write_games(root, games, max_plies, cache, BATCH_ROWS)
    return result.games, result.rows, cache


def _chunks(paths: list[str], max_games: Optional[int], allow_truncated: bool) -> Iterator[str]:
    """Yield PGN text in pieces of whole games, stopping once max_games games have been handed out."""
    remaining = max_games
    for path in paths:
        for count, chunk in split_pgn(path, GAMES_PER_CHUNK, allow_truncated):
            if remaining is not None:
                if remaining <= 0:
                    return
                if count > remaining:
                    count, chunk = next(split_pgn_text(chunk, remaining))
                remaining -= count
            yield chunk


_worker_cache: Optional[HashCache] = None


def _parse_chunk(args: tuple[str, int]) -> tuple[int, pa.Table]:
    """Worker: return the number of games in a chunk of PGN text, and their rows."""
    global _worker_cache
    if _worker_cache is None:
        _worker_cache = HashCache()
    text, max_plies = args
    rows: list[Row] = []
    games = 0
    for game in read_pgn_text(text, max_plies=max_plies):
        games += 1
        rows.extend(rows_for_game(game, max_plies, _worker_cache))
    return games, rows_to_table(rows)


def _build_parallel(paths: list[str], root: str, max_plies: int, max_games: Optional[int], workers: int,
                    allow_truncated: bool) -> tuple[int, int]:
    games = written = 0
    pending: list[pa.Table] = []
    pending_rows = 0
    # Spawn fresh worker processes on every platform. Forking (the Linux default before Python 3.14)
    # copies this process while DuckDB's and Arrow's threads may hold locks, which can deadlock a worker.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        work = ((chunk, max_plies) for chunk in _chunks(paths, max_games, allow_truncated))
        for count, table in pool.map(_parse_chunk, work, chunksize=1):
            games += count
            pending.append(table)
            pending_rows += table.num_rows
            if pending_rows >= BATCH_ROWS:
                write_rows(root, pa.concat_tables(pending))
                written += pending_rows
                pending, pending_rows = [], 0
    if pending:
        write_rows(root, pa.concat_tables(pending))
        written += pending_rows
    return games, written
