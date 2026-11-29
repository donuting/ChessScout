"""Turning rows of plain Python values into Arrow tables, for the tables this layer writes."""
from typing import Sequence

import pyarrow as pa

# A row is a tuple of values in its schema's column order.
Row = tuple


def table_from_rows(rows: Sequence[Row], schema: pa.Schema) -> pa.Table:
    """
    Return the rows as an Arrow table with the given schema, a column at a time.

    >>> table_from_rows([(1, "e4"), (2, None)], pa.schema([("ply", pa.int16()), ("move", pa.string())])).to_pydict()
    {'ply': [1, 2], 'move': ['e4', None]}
    """
    columns = list(zip(*rows)) if rows else [[] for _ in schema]
    return pa.Table.from_arrays([pa.array(column, type=field.type) for column, field in zip(columns, schema)],
                                schema=schema)
