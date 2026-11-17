"""
Training examples for move-prediction models: one row per move played, with the position it
was played from. Saved as Parquet files compressed with zstd.

The position is stored as the masks described in models.encoding, so a model can be trained
without replaying games. Columns are in SCHEMA's order; rows are tuples in that order.
"""
from __future__ import annotations

import glob
import os
from typing import Optional, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([
    ("pawns", pa.uint64()),
    ("knights", pa.uint64()),
    ("bishops", pa.uint64()),
    ("rooks", pa.uint64()),
    ("queens", pa.uint64()),
    ("kings", pa.uint64()),
    ("white", pa.uint64()),
    ("black", pa.uint64()),
    ("white_to_move", pa.bool_()),
    ("castling", pa.uint8()),
    ("en_passant", pa.int8()),  # -1 for none
    ("rating", pa.int16()),  # of the player to move; null if unknown
    ("time_control", pa.int32()),  # starting time in seconds; null if unknown
    ("ply", pa.int8()),  # 0 for White's first move
    ("move", pa.string()),  # the move played, in UCI ("e2e4", "e7e8q")
])

Row = tuple

ROWS_PER_GROUP = 500_000


class ExampleWriter:
    """Writes examples to one Parquet file, a row group at a time."""

    def __init__(self, path: str, rows_per_group: int = ROWS_PER_GROUP) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._writer = pq.ParquetWriter(path, SCHEMA, compression="zstd")
        self._pending: list[Row] = []
        self._rows_per_group = rows_per_group
        self.rows = 0

    def add(self, row: Row) -> None:
        self._pending.append(row)
        if len(self._pending) >= self._rows_per_group:
            self._flush()

    def _flush(self) -> None:
        if self._pending:
            self._writer.write_table(rows_to_table(self._pending))
            self.rows += len(self._pending)
            self._pending = []

    def close(self) -> None:
        self._flush()
        self._writer.close()

    def __enter__(self) -> ExampleWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def rows_to_table(rows: Sequence[Row]) -> pa.Table:
    """Return the rows as an Arrow table with the examples' schema."""
    columns = list(zip(*rows)) if rows else [[] for _ in SCHEMA]
    return pa.Table.from_arrays([pa.array(column, type=field.type) for column, field in zip(columns, SCHEMA)],
                                schema=SCHEMA)


def read_examples(path: str, columns: Optional[Sequence[str]] = None) -> pa.Table:
    """Return the examples in a file, or in every .parquet file in a folder."""
    paths = sorted(glob.glob(os.path.join(path, "*.parquet"))) if os.path.isdir(path) else [path]
    tables = [pq.read_table(p, columns=list(columns) if columns else None) for p in paths]
    if not tables:
        return SCHEMA.empty_table()
    return pa.concat_tables(tables)
