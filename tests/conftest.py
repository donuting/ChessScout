"""Shared fixtures. Games are written to small moves tables in pytest's temporary folders."""
import pytest

from chessscout.domain.game import Game, Result
from chessscout.interfaces.cli.shell import Traverser
from chessscout.services.explorer import Explorer
from chessscout.storage.moves_table import MovesTable, write_games

# (moves, time control, winner, tournament)
GAME_ROWS = [
    (["e4", "e5", "Nf3"], 180, "white", "AAAAAAAA"),
    (["e4", "e5"], 180, "black", "AAAAAAAA"),
    (["e4", "c5"], 180, "draw", "AAAAAAAA"),
    (["d4", "d5"], 180, "white", "BBBBBBBB"),
    (["e4", "e5"], 60, "white", "BBBBBBBB"),
    (["d4"], 60, "black", "BBBBBBBB"),
    (["e4"], 180, None, "BBBBBBBB"),  # unfinished game
    ([], 180, None, "BBBBBBBB"),  # game with no moves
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


def make_games(rows=GAME_ROWS) -> list[Game]:
    """Return a Game for each (moves, time control, winner, tournament) row."""
    return [Game(moves=tuple(moves), time_control=tc, result=Result(winner) if winner else None, tournament=tournament)
            for moves, tc, winner, tournament in rows]


@pytest.fixture
def explorer_for(tmp_path):
    """Return a function that writes rows to a new moves table and opens an Explorer on it."""
    opened: list[Explorer] = []

    def make(rows=GAME_ROWS, openings=OPENINGS, max_plies=5) -> Explorer:
        folder = str(tmp_path / f"table{len(opened)}")
        write_games(folder, make_games(rows), max_plies)
        explorer = Explorer(MovesTable(folder), max_plies, openings)
        opened.append(explorer)
        return explorer

    yield make
    for explorer in opened:
        explorer.close()


@pytest.fixture
def games() -> list[Game]:
    return make_games()


@pytest.fixture
def explorer(explorer_for) -> Explorer:
    return explorer_for()


@pytest.fixture
def transposed(explorer_for) -> Explorer:
    return explorer_for(TRANSPOSITION_ROWS, None)


@pytest.fixture
def traverser(explorer) -> Traverser:
    return Traverser(explorer, default_tc=180)
