"""Shared fixtures. Everything is built in memory, so the tests need no game files."""
import pandas as pd
import pytest

from chessscout.graph_builder import build_graph
from chessscout.position_graph import Position
from chessscout.traverser import Traverser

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

# Two move orders reaching the same position, then going on to different moves.
TRANSPOSITION_ROWS = [
    (["d4", "Nf6", "c4", "e6", "Nc3"], 180, "white", "AAAAAAAA"),
    (["c4", "Nf6", "d4", "e6", "Nf3"], 180, "black", "AAAAAAAA"),
    (["c4", "Nf6", "d4", "e6", "Nc3"], 180, "draw", "AAAAAAAA"),
]

# Knight shuffles that form a real cycle, and never return to a position within one game.
# Each game ends where the other one's shuffling started.
CYCLE_ROWS = [
    (["e4", "e5", "Nf3", "Nc6", "Ng1", "Nf6", "Nc3", "Ng8"], 180, "white", "AAAAAAAA"),
    (["e4", "e5", "Nc3", "Nc6", "Nb1", "Nf6", "Nf3", "Ng8"], 180, "white", "AAAAAAAA"),
]


def make_games(rows=GAME_ROWS) -> pd.DataFrame:
    """Return a games dataframe with the columns the graph builder and filters use."""
    columns: dict[str, list] = {"moves": [], "time_control": [], "winner": [], "tournament": []}
    for moves, tc, winner, tournament in rows:
        columns["moves"].append(moves)
        columns["time_control"].append(tc)
        columns["winner"].append(winner)
        columns["tournament"].append(tournament)
    return pd.DataFrame(columns)


def follow(position: Position, *moves: str) -> Position:
    """Return the position reached by playing moves from position. Each one must exist."""
    for san in moves:
        edge = position.get_move(san)
        assert edge is not None, f"no move {san}"
        position = edge.target
    return position


@pytest.fixture
def games() -> pd.DataFrame:
    return make_games()


@pytest.fixture
def graph(games) -> Position:
    return build_graph(games, OPENINGS, max_plies=5)


@pytest.fixture
def traverser(graph) -> Traverser:
    return Traverser(graph, default_tc=180)


@pytest.fixture
def transposed() -> Position:
    return build_graph(make_games(TRANSPOSITION_ROWS), max_plies=5)
