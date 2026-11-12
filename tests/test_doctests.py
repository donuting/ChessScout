"""Run the examples in the modules' docstrings as part of the suite."""
import doctest

import pytest

from chessscout.domain import position
from chessscout.ingest import lichess, openings, pgn
from chessscout.interfaces.cli import shell, views


@pytest.mark.parametrize("module", [lichess, openings, pgn, position, shell, views])
def test_docstring_examples(module):
    result = doctest.testmod(module)
    assert result.failed == 0
    assert result.attempted > 0
