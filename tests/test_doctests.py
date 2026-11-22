"""Run the examples in the modules' docstrings as part of the suite."""
import doctest

import pytest

from chessscout.domain import position
from chessscout.ingest import lichess, openings, pgn
from chessscout.interfaces.cli import shell, views
from chessscout.models import base, encoding
from chessscout.services import evaluation, evaluation_players, learning_curve, scouting, training_data


@pytest.mark.parametrize("module", [base, encoding, evaluation, evaluation_players, learning_curve, lichess, openings, pgn, position, scouting, shell, training_data, views])
def test_docstring_examples(module):
    result = doctest.testmod(module)
    assert result.failed == 0
    assert result.attempted > 0
