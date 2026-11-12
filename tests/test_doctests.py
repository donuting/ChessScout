"""Run the examples in the modules' docstrings as part of the suite."""
import doctest

import pytest

from chessscout import game_reader, graph_builder, lichess_api, openings_reader, traverser, views


@pytest.mark.parametrize("module", [game_reader, graph_builder, lichess_api, openings_reader, traverser, views])
def test_docstring_examples(module):
    result = doctest.testmod(module)
    assert result.failed == 0
    assert result.attempted > 0
