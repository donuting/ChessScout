"""Run the examples in the modules' docstrings as part of the suite."""
import doctest

import pytest

from chessscout.domain import game, position
from chessscout.ingest import lichess, openings, pgn
from chessscout.interfaces.cli import shell, views
from chessscout.models import base, encoding, ensemble, maia
from chessscout.services import evaluation, evaluation_players, learning_curve, report_jobs, scouting, training_data
from chessscout.storage import rows


@pytest.mark.parametrize("module", [base, encoding, ensemble, evaluation, evaluation_players, game, learning_curve, lichess, maia, openings, pgn, position,
                                    report_jobs, rows, scouting, shell, training_data, views])
def test_docstring_examples(module):
    result = doctest.testmod(module)
    assert result.failed == 0
    assert result.attempted > 0
