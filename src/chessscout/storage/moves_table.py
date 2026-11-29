"""
The moves table: one row per position in each game, stored as Parquet files and queried with
DuckDB. See docs/architecture.md for why it looks like this.

Layout: <root>/month=YYYY-MM/part_<uuid>.parquet. Each write adds new files. Rows in each file
are sorted by position_hash, so a lookup by position only reads the row groups whose range of
hashes could contain it. Every file covers the whole range of hashes, though, so a lookup reads
a row group from each file: compact() merges each month into one sorted file, which made
lookups about 5 times faster in our measurements.

Row i of a game is the position after i moves, and the move played from it. The last row of a
game has no move: it is where the game ended, or where we stopped reading it.

Counting rule: a game counts once per position. From the first move that returns a game to a
position it already visited, its rows have is_repeat set and are left out of counts.
"""
from __future__ import annotations

import glob
import hashlib
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Iterator, Optional, Sequence

import chess
import duckdb
import pyarrow as pa

from chessscout.domain.game import Game, Result
from chessscout.domain.position import position_hash
from chessscout.storage.rows import Row, table_from_rows

UNKNOWN_MONTH = "unknown"

# How far a game is followed by default, in plies: well into the opening, where games still meet.
DEFAULT_MAX_PLIES = 20

# How many rows build up before they are written out as a file.
BATCH_ROWS = 1_000_000

SCHEMA = pa.schema([
    ("game_id", pa.string()),
    ("ply", pa.int16()),
    ("position_hash", pa.uint64()),
    ("move", pa.string()),
    ("color", pa.string()),  # the side to move: "white" or "black"
    ("player", pa.string()),
    ("rating", pa.int32()),
    ("time_control", pa.int32()),
    ("increment", pa.int32()),
    ("played_at", pa.timestamp("s", tz="UTC")),
    ("result", pa.string()),
    ("is_repeat", pa.bool_()),
    ("month", pa.string()),
    ("previous_hash", pa.uint64()),  # the position before, so how a position was reached can be counted
])

# Row tuples (storage.rows.Row) are in SCHEMA's column order.


class HashCache:
    """
    Remembers which position each (position hash, move) leads to, so common opening moves don't
    need a board to be set up and hashed again. Cleared when it grows past max_entries.
    """

    def __init__(self, max_entries: int = 2_000_000) -> None:
        self._entries: dict[tuple[int, str], int] = {}
        self._max_entries = max_entries
        self.hits = 0
        self.misses = 0

    def get(self, parent: int, move: str) -> Optional[int]:
        child = self._entries.get((parent, move))
        if child is None:
            self.misses += 1
        else:
            self.hits += 1
        return child

    def put(self, parent: int, move: str, child: int) -> None:
        if len(self._entries) >= self._max_entries:
            self._entries.clear()
        self._entries[(parent, move)] = child


def game_key(game: Game) -> str:
    """
    Return an id for the game: the source's own id, or else one derived from its contents, so
    the same game always gets the same id.
    """
    if game.game_id:
        return game.game_id
    digest = hashlib.blake2b(repr(game).encode("utf-8"), digest_size=8).hexdigest()
    return f"x{digest}"


def rows_for_game(game: Game, max_plies: int, cache: Optional[HashCache] = None) -> list[Row]:
    """
    Return the table rows for a game, following it for at most max_plies moves. A game with an
    illegal move ends just before it.
    """
    moves = game.moves[:max_plies]
    hashes = _position_hashes(moves, cache)
    moves = moves[:len(hashes) - 1]  # the moves that were legal
    month = game.played_at.strftime("%Y-%m") if game.played_at else UNKNOWN_MONTH
    result = game.result.value if game.result else None
    key = game_key(game)

    rows = []
    seen: set[int] = set()
    repeated = False
    for ply, current in enumerate(hashes):
        white_to_move = ply % 2 == 0
        if current in seen:
            repeated = True
        seen.add(current)
        move = moves[ply] if ply < len(moves) else None
        # The move that returns to an earlier position still counts: it was played from here.
        rows.append((
            key, ply, current, move,
            "white" if white_to_move else "black",
            game.white if white_to_move else game.black,
            game.white_rating if white_to_move else game.black_rating,
            game.time_control, game.increment, game.played_at, result,
            repeated, month,
            hashes[ply - 1] if ply > 0 else None,
        ))
    return rows


def _position_hashes(moves: Sequence[str], cache: Optional[HashCache]) -> list[int]:
    """Return the hash of the starting position and of the position after each legal move."""
    board: Optional[chess.Board] = chess.Board()
    hashes = [position_hash(board)]
    for i, move in enumerate(moves):
        if cache is not None:
            child = cache.get(hashes[-1], move)
            if child is not None:
                hashes.append(child)
                board = None  # the board is now behind; set it up again if needed
                continue
        if board is None:
            board = chess.Board()
            for earlier in moves[:i]:
                board.push_san(earlier)
        try:
            board.push_san(move)
        except ValueError:
            break
        child = position_hash(board)
        if cache is not None:
            cache.put(hashes[-1], move, child)
        hashes.append(child)
    return hashes


def rows_to_table(rows: Sequence[Row]) -> pa.Table:
    """Return the rows as an Arrow table with the table's schema."""
    return table_from_rows(rows, SCHEMA)


def write_rows(root: str, table: pa.Table) -> None:
    """Add the rows to the dataset at root, as new files sorted by position_hash."""
    if table.num_rows == 0:
        return
    os.makedirs(root, exist_ok=True)
    con = duckdb.connect()
    try:
        con.register("batch", table)
        con.execute(f"COPY (SELECT * FROM batch ORDER BY position_hash) TO {_quote(root)} "
                    "(FORMAT parquet, PARTITION_BY (month), FILENAME_PATTERN 'part_{uuid}', "
                    "OVERWRITE_OR_IGNORE true)")
    finally:
        con.close()


@dataclass(frozen=True)
class WriteResult:
    games: int
    rows: int


def write_games(root: str, games: Iterable[Game], max_plies: int, cache: Optional[HashCache] = None,
                batch_rows: int = BATCH_ROWS) -> WriteResult:
    """Add the games to the dataset at root, writing a file each time batch_rows rows have built up."""
    cache = cache if cache is not None else HashCache()
    pending: list[Row] = []
    count = written = 0
    for game in games:
        count += 1
        pending.extend(rows_for_game(game, max_plies, cache))
        if len(pending) >= batch_rows:
            write_rows(root, rows_to_table(pending))
            written += len(pending)
            pending = []
    write_rows(root, rows_to_table(pending))
    return WriteResult(count, written + len(pending))


def compact(root: str) -> int:
    """
    Merge each month's files into one file sorted by position_hash. Return how many months
    were merged. Months with a single file are left alone.

    The merged file is written under a name that queries ignore, and only takes its place once
    the old files are gone, so a query never counts a row twice. If this is interrupted between
    those two steps, that month's rows are in the leftover .tmp file until it is renamed.
    """
    merged = 0
    for month_dir in sorted(glob.glob(os.path.join(root, "month=*"))):
        files = sorted(glob.glob(os.path.join(month_dir, "*.parquet")))
        if len(files) <= 1:
            continue
        temporary = os.path.join(month_dir, "compacting.tmp")
        listed = "[" + ", ".join(_quote(path.replace(os.sep, "/")) for path in files) + "]"
        con = duckdb.connect()
        try:
            con.execute(f"COPY (SELECT * EXCLUDE (month) FROM read_parquet({listed}, hive_partitioning = true) "
                        f"ORDER BY position_hash) TO {_quote(temporary)} (FORMAT parquet)")
        finally:
            con.close()
        for path in files:
            os.remove(path)
        os.replace(temporary, os.path.join(month_dir, f"part_{uuid.uuid4()}.parquet"))
        merged += 1
    return merged


@dataclass(frozen=True)
class MoveFilter:
    """
    Which rows a query counts. Every filter left as None counts everything.

    - time_controls: Only games with one of these starting times
    - player: Only positions where this player was to move. Names are compared ignoring case.
    - color: Only positions where this side was to move ("white" or "black")
    - min_rating, max_rating: Only positions where the player to move had a rating in this range
    - months: Only games played in these months ("YYYY-MM")
    - max_plies: Only the first max_plies moves of each game
    - played_before: Only games that started before this time, so a model tested on later
      games never learns from them. Games with no date are left out.

    Filters are hashable when their sequences are tuples, so they can group queries.
    """
    time_controls: Optional[Sequence[int]] = None
    player: Optional[str] = None
    color: Optional[str] = None
    min_rating: Optional[int] = None
    max_rating: Optional[int] = None
    months: Optional[Sequence[str]] = None
    max_plies: Optional[int] = None
    played_before: Optional[datetime] = None


@dataclass(frozen=True)
class Outcomes:
    """How many counted games there were, and how they ended."""
    games: int
    white_wins: int
    black_wins: int
    draws: int

    def rate(self, result: Result) -> float:
        """Return the share of games with this result, or 0.0 if there are none."""
        wins = {Result.WHITE: self.white_wins, Result.BLACK: self.black_wins, Result.DRAW: self.draws}[result]
        return wins / self.games if self.games else 0.0


@dataclass(frozen=True)
class MoveOutcomes:
    """The games that played a move from a position."""
    move: str
    outcomes: Outcomes


@dataclass(frozen=True)
class GameMoves:
    """
    A game's counted moves from the table, in SAN, with the rating of the player making each
    one. Stops where the table stops counting the game (see the counting rule above).
    """
    game_id: str
    moves: list[str]
    ratings: list[Optional[int]]
    time_control: Optional[int]
    played_at: Optional[datetime]


class MovesTable:
    """Queries over the dataset at root."""

    def __init__(self, root: str) -> None:
        self._root = root
        self._con = duckdb.connect()
        self._con.execute("SET parquet_metadata_cache = true")  # saved about 25% per lookup
        self._con.execute("SET enable_progress_bar = false")  # it would mix with the commands' own output

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> MovesTable:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _source(self) -> str:
        pattern = os.path.join(self._root, "**", "*.parquet").replace("\\", "/")
        return f"read_parquet({_quote(pattern)}, hive_partitioning = true)"

    def position_outcomes(self, position: int, where: MoveFilter = MoveFilter()) -> Outcomes:
        """Return the counted games that reached the position."""
        if not self.has_data():
            return Outcomes(0, 0, 0, 0)
        conditions, params = _conditions(where, include_last_ply=True)
        row = self._con.execute(
            f"SELECT {_OUTCOME_COLUMNS} FROM {self._source()} WHERE position_hash = ? AND {conditions}",
            [position, *params]).fetchone()
        return _outcomes(row)

    def move_outcomes(self, position: int, where: MoveFilter = MoveFilter()) -> list[MoveOutcomes]:
        """Return each move played from the position, with the counted games that played it, most played first."""
        if not self.has_data():
            return []
        conditions, params = _conditions(where, include_last_ply=False)
        rows = self._con.execute(
            f"SELECT move, {_OUTCOME_COLUMNS} FROM {self._source()} "
            f"WHERE position_hash = ? AND move IS NOT NULL AND {conditions} "
            "GROUP BY move ORDER BY count(*) DESC, move",
            [position, *params]).fetchall()
        return [MoveOutcomes(row[0], _outcomes(row[1:])) for row in rows]

    def moves_from(self, positions: Iterable[int], where: MoveFilter = MoveFilter()) -> dict[int, list[MoveOutcomes]]:
        """
        Return move_outcomes for many positions in one query, by position. Positions with no
        moves are left out.
        """
        wanted = sorted({int(position) for position in positions})
        if not wanted or not self.has_data():
            return {}
        conditions, params = _conditions(where, include_last_ply=False)
        # The hashes are integers, so writing them into the SQL is safe; as constants, DuckDB can
        # skip the row groups whose range of hashes holds none of them.
        listed = ", ".join(str(position) for position in wanted)
        rows = self._con.execute(
            f"SELECT position_hash, move, {_OUTCOME_COLUMNS} FROM {self._source()} "
            f"WHERE position_hash IN ({listed}) AND move IS NOT NULL AND {conditions} "
            "GROUP BY position_hash, move ORDER BY position_hash, count(*) DESC, move",
            params).fetchall()
        found: dict[int, list[MoveOutcomes]] = {}
        for row in rows:
            found.setdefault(int(row[0]), []).append(MoveOutcomes(row[1], _outcomes(row[2:])))
        return found

    def incoming_moves(self, position: int, where: MoveFilter = MoveFilter()) -> int:
        """
        Return how many different moves led to the position in counted games. More than one means
        different move orders meet here. (Two different moves from one position never lead to the
        same position, so this counts the positions they came from.)
        """
        if not self.has_data():
            return 0
        conditions, params = _conditions(where, include_last_ply=True)
        row = self._con.execute(
            f"SELECT count(DISTINCT previous_hash) FROM {self._source()} WHERE position_hash = ? AND {conditions}",
            [position, *params]).fetchone()
        return int(row[0]) if row else 0

    def most_common_time_control(self) -> Optional[int]:
        """Return the known time control most games used (ties: the smaller one), or None."""
        if not self.has_data():
            return None
        row = self._con.execute(
            f"SELECT time_control FROM {self._source()} WHERE ply = 0 AND time_control > 0 "
            "GROUP BY time_control ORDER BY count(*) DESC, time_control LIMIT 1").fetchone()
        return int(row[0]) if row else None

    def latest_played_at(self) -> Optional[datetime]:
        """Return when the most recent dated game started, or None if no game has a date."""
        if not self.has_data():
            return None
        # As seconds since 1970: returning a time-zone-aware datetime would need the pytz package.
        row = self._con.execute(f"SELECT epoch(max(played_at)) FROM {self._source()}").fetchone()
        if not row or row[0] is None:
            return None
        return datetime.fromtimestamp(float(row[0]), tz=timezone.utc)

    def count_rows(self) -> int:
        """Return how many rows the dataset has, counted or not."""
        if not self.has_data():
            return 0
        row = self._con.execute(f"SELECT count(*) FROM {self._source()}").fetchone()
        return int(row[0]) if row else 0

    def games(self, where: MoveFilter = MoveFilter(), buckets: int = 16) -> Iterator[GameMoves]:
        """
        Yield each game's counted moves, in order, as GameMoves. Games are read in `buckets`
        pieces, chosen by hashing their ids, so only one piece is in memory at a time. Within a
        piece, games come in order of id. Filters on who is to move (player, color, rating) are
        not allowed, as they would leave holes in the games.
        """
        if where.player is not None or where.color is not None or where.min_rating is not None \
                or where.max_rating is not None:
            raise ValueError("games() can't filter by who is to move")
        if not self.has_data():
            return
        conditions, params = _conditions(where, include_last_ply=False)
        for bucket in range(buckets):
            rows = self._con.execute(
                f"SELECT game_id, ply, move, rating, time_control, epoch(played_at) FROM {self._source()} "
                f"WHERE move IS NOT NULL AND {conditions} AND hash(game_id) % ? = ? ORDER BY game_id, ply",
                [*params, buckets, bucket]).fetchall()
            current: Optional[GameMoves] = None
            for game_id, ply, move, rating, time_control, played_at in rows:
                if current is None or current.game_id != game_id:
                    if current is not None:
                        yield current
                    current = GameMoves(game_id, [], [], time_control,
                                        None if played_at is None else datetime.fromtimestamp(float(played_at), tz=timezone.utc))
                if ply != len(current.moves):
                    continue  # a gap can't happen with the allowed filters; skip rather than misplace a move
                current.moves.append(move)
                current.ratings.append(rating)
            if current is not None:
                yield current

    def has_data(self) -> bool:
        """Return whether root holds any table files."""
        return bool(glob.glob(os.path.join(self._root, "**", "*.parquet"), recursive=True))

    def time_controls(self) -> list[int]:
        """Return the known time controls in the dataset, smallest first."""
        if not self.has_data():
            return []
        rows = self._con.execute(f"SELECT DISTINCT time_control FROM {self._source()} "
                                 "WHERE time_control IS NOT NULL ORDER BY 1").fetchall()
        return [int(row[0]) for row in rows]


_OUTCOME_COLUMNS = ("count(*), count(*) FILTER (result = 'white'), count(*) FILTER (result = 'black'), "
                    "count(*) FILTER (result = 'draw')")


def _outcomes(row: Optional[Sequence[object]]) -> Outcomes:
    values = [int(value) if isinstance(value, int) else 0 for value in (row or (0, 0, 0, 0))]
    return Outcomes(*values)


def _conditions(where: MoveFilter, include_last_ply: bool) -> tuple[str, list[object]]:
    """Return the SQL conditions for a filter, and their parameters."""
    conditions, params = ["NOT is_repeat"], []
    if where.max_plies is not None:
        # The position after max_plies moves was reached, but the move played from it is beyond the limit.
        conditions.append("ply <= ?" if include_last_ply else "ply < ?")
        params.append(where.max_plies)
    if where.time_controls is not None:
        conditions.append("list_contains(?, time_control)")
        params.append(list(where.time_controls))
    if where.player is not None:
        conditions.append("lower(player) = lower(?)")
        params.append(where.player)
    if where.color is not None:
        conditions.append("color = ?")
        params.append(where.color)
    if where.min_rating is not None:
        conditions.append("rating >= ?")
        params.append(where.min_rating)
    if where.max_rating is not None:
        conditions.append("rating <= ?")
        params.append(where.max_rating)
    if where.months is not None:
        conditions.append("list_contains(?, month)")
        params.append(list(where.months))
    if where.played_before is not None:
        conditions.append("played_at < ?")
        params.append(where.played_before)
    return " AND ".join(conditions), params


def _quote(text: str) -> str:
    """Return text as a SQL string literal (for file paths, which can't be parameters)."""
    return "'" + text.replace("'", "''") + "'"
