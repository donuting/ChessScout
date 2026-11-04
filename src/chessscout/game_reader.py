"""
Functions to read .pgn games (from files or from text), and to convert their main data to a
pandas dataframe. Also helpers for tagging games with their tournament and filtering on it.
"""
import io
import os
import re
from typing import Iterable, Optional, TextIO

import chess
import chess.pgn
import pandas as pd

# The data we will actually collect
HEADERS = ['elo_white', 'elo_black', 'opening', 'time_control', 'winner', 'termination', 'moves',
           'tournament']

UNKNOWN = "N/A"  # placeholder for a header a game doesn't have
UNKNOWN_TIME_CONTROL = -1

# Lichess tournament ids are 8 alphanumeric characters
_TOURNAMENT_URL = re.compile(r"lichess\.org/tournament/([A-Za-z0-9]{8})")
# lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn  (the date part is optional)
_TOURNAMENT_FILENAME = re.compile(r"lichess_tournament_(?:\d{4}\.\d{2}\.\d{2}_)?([A-Za-z0-9]{8})(?![A-Za-z0-9])")


def read_pgn(filenames: Iterable[str]) -> pd.DataFrame:
    """
    Read the .pgn files given, writing its useful data into a single combined dataframe.

    Each game is tagged with its tournament: the id in its Event header if it has one, otherwise
    the id in the file's name (Lichess names downloads lichess_tournament_<date>_<id>_<name>.pgn),
    otherwise "N/A".
    """
    data = _build_headers(HEADERS)
    for filename in filenames:
        with open(filename, 'r', encoding='utf-8') as f:
            _read_games(f, data, tournament_from_filename(filename))
    return pd.DataFrame(data)


def read_pgn_text(text: str, tournament: Optional[str] = None) -> pd.DataFrame:
    """
    Read games from PGN text (e.g. a Lichess API response) into a dataframe.

    tournament tags every game that doesn't name its own tournament in its Event header.
    """
    data = _build_headers(HEADERS)
    _read_games(io.StringIO(text), data, tournament)
    return pd.DataFrame(data)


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


def filter_games(games: pd.DataFrame, tournaments: Optional[Iterable[str]] = None,
                 time_controls: Optional[Iterable[int]] = None) -> pd.DataFrame:
    """
    Return only the games in one of the given tournaments and/or with one of the given time
    controls. A filter that is None (or not given) doesn't restrict anything.
    """
    mask = pd.Series(True, index=games.index)
    if tournaments is not None:
        mask &= games['tournament'].isin(list(tournaments))
    if time_controls is not None:
        mask &= games['time_control'].isin(list(time_controls))
    return games.loc[mask]


def list_tournaments(games: pd.DataFrame) -> dict[str, int]:
    """Return how many games each tournament has, most games first."""
    if games.empty:
        return {}
    counts = games['tournament'].value_counts()
    return {str(name): int(count) for name, count in counts.items()}


def most_common_time_control(games: pd.DataFrame) -> Optional[int]:
    """Return the known time control that most games used (ties: the smaller one), or None."""
    known = games.loc[games['time_control'] > 0, 'time_control']
    if known.empty:
        return None
    counts = known.value_counts()
    top = counts[counts == counts.max()]
    return int(min(top.index))


def _read_games(handle: TextIO, data: dict[str, list], default_tournament: Optional[str]) -> None:
    """
    Read every game from the open PGN handle, appending its data to the column lists in data.

    Games from a variant other than standard chess (Chess960, Crazyhouse, ...) are skipped, as
    their move sequences aren't comparable openings.
    """
    game = chess.pgn.read_game(handle)
    while game is not None:
        headers = game.headers
        if headers.get('Variant', 'Standard').lower() == 'standard':
            data['elo_white'].append(headers.get('WhiteElo', UNKNOWN))
            data['elo_black'].append(headers.get('BlackElo', UNKNOWN))
            data['opening'].append(headers.get('Opening', UNKNOWN))
            data['time_control'].append(_get_timecontrol(headers.get('TimeControl', UNKNOWN)))
            data['winner'].append(_get_winner(headers.get("Result", UNKNOWN)))
            data['termination'].append(headers.get("Termination", UNKNOWN))
            data['moves'].append(_get_moves(game))
            data['tournament'].append(_get_tournament(headers.get('Event', ''), default_tournament))

        game = chess.pgn.read_game(handle)  # Read next game


def _build_headers(headers: list[str]) -> dict:
    """
    Return a dictionary mapping str -> empty list that would be used to build a dataframe
    with the header strings given.

    >>> _build_headers(["Apples", "Bananas"]) == {"Apples": [], "Bananas": []}
    True
    """
    d = {}
    for h in headers:
        d[h] = []

    return d


def _get_timecontrol(tc: str) -> int:
    """
    Return the numeric time control (in seconds) parsed from a PGN TimeControl
    header, e.g. "300+17" -> 300.

    Some games are missing this header entirely or have a non-numeric value
    (e.g. "N/A", "-", or correspondence's "1/86400"). Rather than let int() raise and crash the
    whole pipeline over one bad game, return -1 for "unknown", which
    simply won't match any real time control.

    >>> _get_timecontrol("300+17")
    300
    >>> _get_timecontrol("N/A")
    -1
    """
    try:
        return int(tc.partition("+")[0])
    except (ValueError, AttributeError):
        return UNKNOWN_TIME_CONTROL


def _get_tournament(event: str, default: Optional[str]) -> str:
    """
    Return the tournament id named in the Event header (Lichess writes e.g.
    "Rated Blitz tournament https://lichess.org/tournament/45UeSiXu"), else default, else "N/A".

    >>> _get_tournament("Rated Blitz tournament https://lichess.org/tournament/45UeSiXu", None)
    '45UeSiXu'
    >>> _get_tournament("Casual game", "abcd1234")
    'abcd1234'
    >>> _get_tournament("Casual game", None)
    'N/A'
    """
    match = _TOURNAMENT_URL.search(event)
    if match:
        return match.group(1)
    return default if default else UNKNOWN


def _get_moves(game: chess.pgn.Game) -> list[str]:
    """Return the mainline of the game as a list of moves in standard algebraic notation."""
    moves = []
    board = game.board()
    for move in game.mainline_moves():
        moves.append(board.san(move))
        board.push(move)

    return moves


def _get_winner(result: str) -> str:
    """
    Given the result score, return the winner.

    >>> _get_winner("1-0")
    'white'
    """
    if result == "1-0":
        return "white"
    elif result == "0-1":
        return "black"
    elif result == "1/2-1/2":
        return "draw"
    else:
        return UNKNOWN
