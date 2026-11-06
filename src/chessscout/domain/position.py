"""What makes two chess positions the same."""
import chess


def position_key(board: chess.Board) -> str:
    """
    Return a string identifying the board's position: piece placement, side to move, castling
    rights and any legal en passant capture. These decide which moves are possible. Move counters
    are left out, so the same position reached by different move orders has the same key.

    >>> position_key(chess.Board())
    'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -'
    """
    return board.epd(en_passant="legal")
