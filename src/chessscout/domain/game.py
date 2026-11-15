"""What a game is, independent of where it came from or how it is stored."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional


class Result(Enum):
    """How a finished game ended. An unfinished or unknown result is None on the Game."""
    WHITE = "white"
    BLACK = "black"
    DRAW = "draw"


@dataclass(frozen=True)
class Game:
    """
    One game of chess. Anything a source doesn't provide is None.

    Attributes:
    - moves: The moves in standard algebraic notation. A reader may keep only the first few.
    - result: How the game ended, or None if it is unfinished or unknown
    - time_control: Starting time per player, in seconds
    - increment: Seconds added per move
    - white, black: The players' names
    - white_rating, black_rating: The players' ratings
    - played_at: When the game started, in UTC
    - game_id: The source's id for the game (Lichess's 8-character id)
    - opening: The opening's name, according to the source
    - termination: How the game ended, according to the source (e.g. "Normal")
    - tournament: The id of the Lichess tournament the game was played in
    - white_title, black_title: The players' titles, e.g. "GM", or "BOT" for an engine account
    """
    moves: tuple[str, ...] = ()
    result: Optional[Result] = None
    time_control: Optional[int] = None
    increment: Optional[int] = None
    white: Optional[str] = None
    black: Optional[str] = None
    white_rating: Optional[int] = None
    black_rating: Optional[int] = None
    played_at: Optional[datetime] = None
    game_id: Optional[str] = None
    opening: Optional[str] = None
    termination: Optional[str] = None
    tournament: Optional[str] = None
    white_title: Optional[str] = None
    black_title: Optional[str] = None
