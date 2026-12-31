"""Shared fixtures. Small sets of games."""
import pytest

from chessscout.domain.game import Game, Result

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
def games() -> list[Game]:
    return make_games()
