"""Shared fixtures. Everything is built in memory, so the tests need no files from data/."""
import pandas as pd
import pytest

from tree_builder import build_tree
from traverser import Traverser

# (moves, time control, winner, tournament)
GAME_ROWS = [
    (["e4", "e5", "Nf3"], 180, "white", "AAAAAAAA"),
    (["e4", "e5"], 180, "black", "AAAAAAAA"),
    (["e4", "c5"], 180, "draw", "AAAAAAAA"),
    (["d4", "d5"], 180, "white", "BBBBBBBB"),
    (["e4", "e5"], 60, "white", "BBBBBBBB"),
    (["d4"], 60, "black", "BBBBBBBB"),
    (["e4"], 180, "N/A", "BBBBBBBB"),  # unfinished game
    ([], 180, "N/A", "BBBBBBBB"),  # game with no moves
]

OPENINGS = {
    ("e4",): "King's Pawn Game",
    ("e4", "e5"): "Open Game",
    ("d4",): "Queen's Pawn Game",
}


def make_games(rows=GAME_ROWS) -> pd.DataFrame:
    """Return a games dataframe with the columns the tree builder and filters use."""
    columns: dict[str, list] = {"moves": [], "time_control": [], "winner": [], "tournament": []}
    for moves, tc, winner, tournament in rows:
        columns["moves"].append(moves)
        columns["time_control"].append(tc)
        columns["winner"].append(winner)
        columns["tournament"].append(tournament)
    return pd.DataFrame(columns)


@pytest.fixture
def games() -> pd.DataFrame:
    return make_games()


@pytest.fixture
def tree(games):
    return build_tree(games, OPENINGS, max_plies=5)


@pytest.fixture
def traverser(tree) -> Traverser:
    return Traverser(tree, default_tc=180)
