"""Loading games from any source, and choosing among them."""
from collections import Counter
from typing import Iterable, Optional

from chessscout.domain.game import Game
from chessscout.ingest.lichess import (DEFAULT_CACHE_DIR, DEFAULT_MAX_GAMES, OVER_THE_BOARD, SPEED_NAMES,
                                      fetch_tournament_games, fetch_user_games, is_username)
from chessscout.ingest.pgn import read_pgn
from chessscout.storage.moves_table import WriteResult, write_games

# How a game with no tournament appears when listing and choosing tournaments
NO_TOURNAMENT = "N/A"

# The Lichess defaults are re-exported, so interfaces can show and use them without reaching into ingest.
__all__ = ["DEFAULT_CACHE_DIR", "DEFAULT_MAX_GAMES", "NO_TOURNAMENT", "OVER_THE_BOARD", "SPEED_NAMES",
           "count_by_tournament", "download_tournament", "download_user_games", "filter_games", "load_pgn_files",
           "store_games", "valid_username"]


def load_pgn_files(paths: Iterable[str]) -> list[Game]:
    """Return the games in the given .pgn files. Raise OSError if one can't be read."""
    return list(read_pgn(paths))


def download_tournament(tournament: str) -> list[Game]:
    """Return the games of a Lichess tournament, given by id or URL."""
    return fetch_tournament_games(tournament)


def valid_username(text: str) -> bool:
    """Return whether text could be a Lichess username, without asking Lichess."""
    return is_username(text)


def download_user_games(username: str, max_games: int, speeds: Optional[str] = None) -> list[Game]:
    """Return a Lichess user's most recent games, optionally only at some speeds (e.g. "blitz")."""
    return fetch_user_games(username, max_games, speeds)


def store_games(games: Iterable[Game], folder: str, max_plies: int) -> WriteResult:
    """Write the games to a moves table in folder, following each for at most max_plies moves."""
    return write_games(folder, games, max_plies)


def filter_games(games: list[Game], tournaments: Optional[Iterable[str]] = None,
                 time_controls: Optional[Iterable[int]] = None) -> list[Game]:
    """
    Return only the games in one of the given tournaments and/or with one of the given time
    controls. A filter that is None (or not given) doesn't restrict anything.
    """
    wanted_tournaments = None if tournaments is None else set(tournaments)
    wanted_time_controls = None if time_controls is None else set(time_controls)
    return [game for game in games
            if (wanted_tournaments is None or (game.tournament or NO_TOURNAMENT) in wanted_tournaments)
            and (wanted_time_controls is None or game.time_control in wanted_time_controls)]


def count_by_tournament(games: Iterable[Game]) -> dict[str, int]:
    """Return how many games each tournament has, most games first."""
    return dict(Counter(game.tournament or NO_TOURNAMENT for game in games).most_common())

