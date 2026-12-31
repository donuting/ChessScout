"""Loading games from files or Lichess."""
from typing import Iterable, Optional

from chessscout.domain.game import Game
from chessscout.ingest.lichess import (DEFAULT_CACHE_DIR, DEFAULT_MAX_GAMES, OVER_THE_BOARD, SPEED_NAMES,
                                      fetch_user_games, is_username)
from chessscout.ingest.pgn import read_pgn

# The Lichess defaults are re-exported, so interfaces can show and use them without reaching into ingest.
__all__ = ["DEFAULT_CACHE_DIR", "DEFAULT_MAX_GAMES", "OVER_THE_BOARD", "SPEED_NAMES", "download_user_games",
           "load_pgn_files", "valid_username"]


def load_pgn_files(paths: Iterable[str]) -> list[Game]:
    """Return the games in the given .pgn files. Raise OSError if one can't be read."""
    return list(read_pgn(paths))


def valid_username(text: str) -> bool:
    """Return whether text could be a Lichess username, without asking Lichess."""
    return is_username(text)


def download_user_games(username: str, max_games: int, speeds: Optional[str] = None) -> list[Game]:
    """Return a Lichess user's most recent games, optionally only at some speeds (e.g. "blitz")."""
    return fetch_user_games(username, max_games, speeds)
