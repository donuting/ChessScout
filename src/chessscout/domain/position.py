"""What makes two chess positions the same."""
import chess
import chess.polyglot


def position_key(board: chess.Board) -> str:
    """
    Return a string identifying the board's position: piece placement, side to move, castling
    rights and any legal en passant capture. These decide which moves are possible. Move counters
    are left out, so the same position reached by different move orders has the same key.

    >>> position_key(chess.Board())
    'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -'
    """
    return board.epd(en_passant="legal")


def position_hash(board: chess.Board) -> int:
    """
    Return a 64-bit number identifying the board's position, for storing and looking up.

    It follows the same rules as position_key, with one rare exception: an en passant capture
    counts as available even when it's illegal because the capturing pawn is pinned. Such a
    position then gets a different hash from the same position reached without that pawn move.

    >>> position_hash(chess.Board())
    5060803636482931868
    """
    return chess.polyglot.zobrist_hash(board)
