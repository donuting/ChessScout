"""
Read .pgn games, from files or from text, as Game objects.

Games are produced one at a time, so a large file doesn't have to fit in memory. Nothing is
read until the games are consumed, including opening the files.
"""
import io
import os
import re
from typing import Iterable, Iterator, Optional, TextIO

import chess
import chess.pgn

from chessscout.domain.game import Game, Result

_RESULTS = {"1-0": Result.WHITE, "0-1": Result.BLACK, "1/2-1/2": Result.DRAW}

# "300+17" or "600". Anything else ("-", or correspondence's "1/86400") has no usable clock.
_TIME_CONTROL = re.compile(r"(\d+)(?:\+(\d+))?")
# Lichess tournament ids are 8 alphanumeric characters
_TOURNAMENT_URL = re.compile(r"lichess\.org/tournament/([A-Za-z0-9]{8})")
# lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn  (the date part is optional)
_TOURNAMENT_FILENAME = re.compile(r"lichess_tournament_(?:\d{4}\.\d{2}\.\d{2}_)?([A-Za-z0-9]{8})(?![A-Za-z0-9])")


def read_pgn(filenames: Iterable[str]) -> Iterator[Game]:
    """
    Yield the games in the given .pgn files.

    Each game is tagged with its tournament: the id in its Event header if it has one, otherwise
    the id in the file's name (Lichess names downloads lichess_tournament_<date>_<id>_<name>.pgn).
    """
    for filename in filenames:
        with open(filename, 'r', encoding='utf-8') as f:
            yield from _read_games(f, tournament_from_filename(filename))


def read_pgn_text(text: str, tournament: Optional[str] = None) -> Iterator[Game]:
    """
    Yield the games in PGN text (e.g. a Lichess API response).

    tournament tags every game that doesn't name its own tournament in its Event header.
    """
    yield from _read_games(io.StringIO(text), tournament)


def tournament_from_filename(filename: str) -> Optional[str]:
    """
    Return the tournament id in a Lichess-style download name, or None.

    >>> tournament_from_filename("data/games/lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn")
    '45UeSiXu'
    >>> tournament_from_filename("my_games.pgn") is None
    True
    """
    match = _TOURNAMENT_FILENAME.search(os.path.basename(filename))
    return match.group(1) if match else None


def _read_games(handle: TextIO, default_tournament: Optional[str]) -> Iterator[Game]:
    """
    Yield every game from the open PGN handle.

    Games from a variant other than standard chess (Chess960, Crazyhouse, ...) are skipped, as
    their move sequences aren't comparable openings.
    """
    while (game := chess.pgn.read_game(handle)) is not None:
        if game.headers.get('Variant', 'Standard').lower() == 'standard':
            yield _to_game(game, default_tournament)


def _to_game(game: chess.pgn.Game, default_tournament: Optional[str]) -> Game:
    """Return the Game for a parsed PGN game."""
    headers = game.headers
    time_control, increment = _parse_time_control(headers.get('TimeControl', ''))
    return Game(
        moves=_get_moves(game),
        result=_RESULTS.get(headers.get('Result', '')),
        time_control=time_control,
        increment=increment,
        white_rating=_parse_rating(headers.get('WhiteElo', '')),
        black_rating=_parse_rating(headers.get('BlackElo', '')),
        opening=headers.get('Opening'),
        termination=headers.get('Termination'),
        tournament=_get_tournament(headers.get('Event', ''), default_tournament),
    )


def _parse_time_control(text: str) -> tuple[Optional[int], Optional[int]]:
    """
    Return the starting time and increment, in seconds, from a PGN TimeControl header.
    Both are None if the header has no usable clock.

    >>> _parse_time_control("300+17")
    (300, 17)
    >>> _parse_time_control("600")
    (600, 0)
    >>> _parse_time_control("1/86400")
    (None, None)
    """
    match = _TIME_CONTROL.fullmatch(text)
    if match is None:
        return None, None
    return int(match.group(1)), int(match.group(2) or 0)


def _parse_rating(text: str) -> Optional[int]:
    """
    Return a rating from a PGN Elo header, or None if there isn't one.

    >>> _parse_rating("1500")
    1500
    >>> _parse_rating("?") is None
    True
    """
    return int(text) if text.isdecimal() else None


def _get_tournament(event: str, default: Optional[str]) -> Optional[str]:
    """
    Return the tournament id named in the Event header (Lichess writes e.g.
    "Rated Blitz tournament https://lichess.org/tournament/45UeSiXu"), else default.

    >>> _get_tournament("Rated Blitz tournament https://lichess.org/tournament/45UeSiXu", None)
    '45UeSiXu'
    >>> _get_tournament("Casual game", "abcd1234")
    'abcd1234'
    >>> _get_tournament("Casual game", None) is None
    True
    """
    match = _TOURNAMENT_URL.search(event)
    return match.group(1) if match else default


def _get_moves(game: chess.pgn.Game) -> tuple[str, ...]:
    """Return the mainline of the game as moves in standard algebraic notation."""
    moves = []
    board = game.board()
    for move in game.mainline_moves():
        moves.append(board.san(move))
        board.push(move)
    return tuple(moves)
