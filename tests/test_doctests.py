"""Run the examples in the modules' docstrings as part of the suite."""
import doctest

import pytest

import game_reader
import lichess_api
import openings_reader
import traverser
import views


@pytest.mark.parametrize("module", [game_reader, lichess_api, openings_reader, traverser, views])
def test_docstring_examples(module):
    result = doctest.testmod(module)
    assert result.failed == 0
    assert result.attempted > 0
