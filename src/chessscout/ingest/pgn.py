"""
Read .pgn games, from files (plain or Zstandard-compressed, as Lichess publishes them) or from
text, as Game objects.

Games are produced one at a time, so a large file doesn't have to fit in memory. Nothing is
read until the games are consumed, including opening the files.

For an opening tool, most of a game's moves are never used, and working out each move is the
slow part of reading. So readers take max_plies: the moves after that are skipped, not parsed.
"""
import io
import os
import re
from datetime import datetime, timezone
from typing import BinaryIO, Iterable, Iterator, Optional, TextIO, Union

import chess
import chess.pgn
import zstandard

from chessscout.domain.errors import GameSourceError
from chessscout.domain.game import Game, Result

_RESULTS = {"1-0": Result.WHITE, "0-1": Result.BLACK, "1/2-1/2": Result.DRAW}

# Lichess's game and tournament ids: 8 letters and digits. Where one is searched for inside other
# text, it must not run on into more letters or digits.
LICHESS_ID = r"[A-Za-z0-9]{8}"
_ID_ENDS = r"(?![A-Za-z0-9])"

# "300+17" or "600". Anything else ("-", or correspondence's "1/86400") has no usable clock.
_TIME_CONTROL = re.compile(r"(\d+)(?:\+(\d+))?")
TOURNAMENT_URL = re.compile(rf"lichess\.org/tournament/({LICHESS_ID}){_ID_ENDS}")
# A game's own page: https://lichess.org/AbCd1234
_GAME_URL = re.compile(rf"lichess\.org/(?:game/)?({LICHESS_ID})(?![A-Za-z0-9/])")
_GAME_ID = re.compile(LICHESS_ID)
# lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn  (the date part is optional)
_TOURNAMENT_FILENAME = re.compile(rf"lichess_tournament_(?:\d{{4}}\.\d{{2}}\.\d{{2}}_)?({LICHESS_ID}){_ID_ENDS}")

# How much of a compressed file is read at a time, and how much decompressed text is buffered.
_READ_SIZE = 1 << 20


class TruncatedFileError(GameSourceError):
    """Raised when a compressed file ends in the middle, e.g. a partial download."""


def read_pgn(filenames: Iterable[str], max_plies: Optional[int] = None,
             allow_truncated: bool = False) -> Iterator[Game]:
    """
    Yield the games in the given .pgn or .pgn.zst files, keeping at most max_plies moves of each.

    Each game is tagged with its tournament: the id in its Event header if it has one, otherwise
    the id in the file's name (Lichess names downloads lichess_tournament_<date>_<id>_<name>.pgn).

    A compressed file that ends in the middle raises TruncatedFileError, unless allow_truncated
    is True: then reading just stops there.
    """
    for filename in filenames:
        with open_pgn(filename, allow_truncated) as handle:
            yield from _read_games(handle, tournament_from_filename(filename), max_plies)


def read_pgn_headers(filenames: Iterable[str], allow_truncated: bool = False) -> Iterator[Game]:
    """
    Yield the games in the given files with their headers only, and no moves. This skips over
    the moves without reading them, so it is many times faster than read_pgn. Games of chess
    variants or from a set-up position are left out, as read_pgn leaves them out.
    """
    for filename in filenames:
        tournament = tournament_from_filename(filename)
        with open_pgn(filename, allow_truncated) as handle:
            while True:
                headers = chess.pgn.read_headers(handle)
                if headers is None:
                    break
                fields = dict(headers)
                if not _is_standard(fields):
                    continue
                yield _to_game(fields, (), tournament)


def read_pgn_text(text: str, tournament: Optional[str] = None, max_plies: Optional[int] = None) -> Iterator[Game]:
    """
    Yield the games in PGN text (e.g. a Lichess API response).

    tournament tags every game that doesn't name its own tournament in its Event header.
    """
    yield from _read_games(io.StringIO(text), tournament, max_plies)


def open_pgn(filename: str, allow_truncated: bool = False) -> TextIO:
    """
    Open a .pgn file for reading, decompressing it on the fly if it ends in .zst.

    A compressed file that ends in the middle raises TruncatedFileError when that point is
    reached, unless allow_truncated is True: then the text just ends there.
    """
    if filename.endswith(".zst"):
        reader = _ZstdReader(open(filename, "rb"), filename, allow_truncated)
        return io.TextIOWrapper(io.BufferedReader(reader, _READ_SIZE), encoding="utf-8", errors="replace")
    return open(filename, "r", encoding="utf-8")


class _ZstdReader(io.RawIOBase):
    """
    Decompresses a Zstandard file as it is read. Unlike zstandard's own stream reader, it notices
    when the file stops before its last frame is complete.
    """

    def __init__(self, raw: BinaryIO, filename: str, allow_truncated: bool) -> None:
        self._raw = raw
        self._filename = filename
        self._allow_truncated = allow_truncated
        self._decompressor = zstandard.ZstdDecompressor().decompressobj()
        self._complete = False  # whether the data so far ends exactly at the end of a frame
        self._buffer = b""
        self._offset = 0  # how much of the buffer has been handed out already

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:  # type: ignore[override]
        while self._offset >= len(self._buffer):
            if self._decompressor.eof:  # a frame has ended: whatever follows starts the next one
                pending = self._decompressor.unused_data
                self._decompressor = zstandard.ZstdDecompressor().decompressobj()
            else:
                pending = b""
            data = pending or self._raw.read(_READ_SIZE)
            if not data:
                if not self._complete and not self._allow_truncated:
                    raise TruncatedFileError(f"{self._filename} ends in the middle")
                return 0
            try:
                self._buffer = self._decompressor.decompress(data)
            except zstandard.ZstdError as error:
                raise TruncatedFileError(f"{self._filename} is damaged: {error}") from error
            self._offset = 0
            self._complete = self._decompressor.eof and not self._decompressor.unused_data
        # Handing out a slice at a time, rather than cutting the rest off the buffer each read,
        # copies each byte once instead of once for every read before it.
        size = min(len(buffer), len(self._buffer) - self._offset)
        buffer[:size] = memoryview(self._buffer)[self._offset:self._offset + size]
        self._offset += size
        return size

    def close(self) -> None:
        self._raw.close()
        super().close()


def split_pgn(filename: str, games_per_chunk: int, allow_truncated: bool = False) -> Iterator[tuple[int, str]]:
    """
    Yield the file's PGN text in pieces of at most games_per_chunk whole games, with how many
    games each holds, without parsing it, so the pieces can be read in parallel.
    """
    with open_pgn(filename, allow_truncated) as handle:
        yield from _split_lines(iter(handle), games_per_chunk)


def split_pgn_text(text: str, games_per_chunk: int) -> Iterator[tuple[int, str]]:
    """Like split_pgn, for PGN text already in memory."""
    yield from _split_lines(iter(text.splitlines(keepends=True)), games_per_chunk)


def _split_lines(lines: Iterator[str], games_per_chunk: int) -> Iterator[tuple[int, str]]:
    """Group PGN lines into pieces of whole games. A game starts at a header line after a non-header line."""
    chunk: list[str] = []
    games = 0
    previous_was_header = False
    for line in lines:
        is_header = line.startswith("[")
        if is_header and not previous_was_header:
            if games == games_per_chunk:
                yield games, "".join(chunk)
                chunk, games = [], 0
            games += 1
        previous_was_header = is_header
        chunk.append(line)
    if chunk:
        yield games, "".join(chunk)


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


_SKIPPED = object()  # what the visitor returns for a game it doesn't read


class _GameVisitor(chess.pgn.BaseVisitor[Union[Game, object]]):
    """
    Turns one PGN game into a Game, reading only the mainline's first max_plies moves.

    Skipped entirely: games of other variants (Chess960, Crazyhouse, ...) and games that start
    from a set-up position, as their moves aren't comparable openings. Reading stops at the first
    illegal move, keeping the moves before it.
    """

    def __init__(self, default_tournament: Optional[str], max_plies: Optional[int]) -> None:
        self._default_tournament = default_tournament
        self._max_plies = max_plies
        self._headers: dict[str, str] = {}
        self._moves: list[str] = []
        self._done = False
        self._skip = False

    def begin_game(self) -> None:
        self._headers, self._moves = {}, []
        self._done = self._max_plies == 0
        self._skip = False

    def visit_header(self, tagname: str, tagvalue: str) -> None:
        self._headers[tagname] = tagvalue

    def end_headers(self) -> Optional[chess.pgn.SkipType]:
        if not _is_standard(self._headers):
            self._skip = True
            return chess.pgn.SKIP
        return None

    def begin_variation(self) -> Optional[chess.pgn.SkipType]:
        return chess.pgn.SKIP

    def parse_san(self, board: chess.Board, san: str) -> chess.Move:
        if self._done:
            return chess.Move.null()  # cheap: the moves after max_plies are never used
        return board.parse_san(san)

    def visit_move(self, board: chess.Board, move: chess.Move) -> None:
        if self._done:
            return
        self._moves.append(board.san(move))
        if self._max_plies is not None and len(self._moves) >= self._max_plies:
            self._done = True

    def handle_error(self, error: Exception) -> None:
        self._done = True

    def result(self) -> Union[Game, object]:
        if self._skip:
            return _SKIPPED
        return _to_game(self._headers, tuple(self._moves), self._default_tournament)


def _read_games(handle: TextIO, default_tournament: Optional[str], max_plies: Optional[int]) -> Iterator[Game]:
    """Yield every readable game from the open PGN handle."""
    while True:
        game = chess.pgn.read_game(handle, Visitor=lambda: _GameVisitor(default_tournament, max_plies))
        if game is None:
            return
        if isinstance(game, Game):
            yield game


def _is_standard(headers: dict[str, str]) -> bool:
    """Return whether a game is standard chess from the usual starting position."""
    variant = headers.get("Variant", "Standard").lower()
    set_up = headers.get("SetUp") == "1" or "FEN" in headers
    return variant == "standard" and not set_up


def _to_game(headers: dict[str, str], moves: tuple[str, ...], default_tournament: Optional[str]) -> Game:
    """Return the Game for a game's headers and moves."""
    time_control, increment = _parse_time_control(headers.get('TimeControl', ''))
    return Game(
        moves=moves,
        result=_RESULTS.get(headers.get('Result', '')),
        time_control=time_control,
        increment=increment,
        white=_parse_name(headers.get('White', '')),
        black=_parse_name(headers.get('Black', '')),
        white_rating=_parse_rating(headers.get('WhiteElo', '')),
        black_rating=_parse_rating(headers.get('BlackElo', '')),
        played_at=_parse_played_at(headers),
        game_id=_parse_game_id(headers.get('Site', ''), headers.get('GameId', '')),
        opening=headers.get('Opening'),
        termination=headers.get('Termination'),
        tournament=_get_tournament(headers.get('Event', ''), default_tournament),
        white_title=headers.get('WhiteTitle') or None,
        black_title=headers.get('BlackTitle') or None,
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


def _parse_name(text: str) -> Optional[str]:
    """Return a player's name, or None for PGN's placeholder "?"."""
    return text if text and text != "?" else None


def _parse_played_at(headers: dict[str, str]) -> Optional[datetime]:
    """
    Return when the game started, from UTCDate and UTCTime (or Date), or None if unknown.

    >>> _parse_played_at({"UTCDate": "2026.10.01", "UTCTime": "00:00:12"})
    datetime.datetime(2026, 10, 1, 0, 0, 12, tzinfo=datetime.timezone.utc)
    >>> _parse_played_at({"Date": "2026.??.??"}) is None
    True
    """
    date = headers.get("UTCDate") or headers.get("Date", "")
    time = headers.get("UTCTime", "00:00:00")
    try:
        return datetime.strptime(f"{date} {time}", "%Y.%m.%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_game_id(site: str, game_id: str = "") -> Optional[str]:
    """
    Return the Lichess game id from a GameId header, or else a Site header, or None. Lichess
    has written Site both as lichess.org/<id> and lichess.org/game/<id>.

    >>> _parse_game_id("https://lichess.org/AbCd1234")
    'AbCd1234'
    >>> _parse_game_id("https://lichess.org/game/E8JniiqK")
    'E8JniiqK'
    >>> _parse_game_id("", "E8JniiqK")
    'E8JniiqK'
    >>> _parse_game_id("Chess.com") is None
    True
    """
    if _GAME_ID.fullmatch(game_id):
        return game_id
    match = _GAME_URL.search(site)
    return match.group(1) if match else None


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
    match = TOURNAMENT_URL.search(event)
    return match.group(1) if match else default
