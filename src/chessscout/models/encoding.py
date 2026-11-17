"""
Turning a board into numbers a network can learn from, and back.

A position is stored as eight 64-bit masks, one bit per square (a1 is bit 0, h8 is bit 63):
where the pawns, knights, bishops, rooks, queens and kings are, and which squares hold White's
pieces and which Black's. A white knight is then a square set in both the knight mask and the
white mask. With the side to move, the castling rights and any legal en passant square, that
is everything that decides which moves are possible. Move counters are left out, as in
domain.position.

These are plain Python numbers, so this needs no machine-learning library. The network's own
input (one 8x8 plane per piece type and colour) is unpacked from them when training.
"""
from __future__ import annotations

from dataclasses import dataclass

import chess

# Castling rights, as bits of BoardFields.castling.
WHITE_KINGSIDE, WHITE_QUEENSIDE, BLACK_KINGSIDE, BLACK_QUEENSIDE = 1, 2, 4, 8
_CASTLING_ROOKS = ((WHITE_KINGSIDE, chess.BB_H1), (WHITE_QUEENSIDE, chess.BB_A1),
                   (BLACK_KINGSIDE, chess.BB_H8), (BLACK_QUEENSIDE, chess.BB_A8))

NO_SQUARE = -1


@dataclass(frozen=True)
class BoardFields:
    """A position as numbers. See the module's description."""
    pawns: int
    knights: int
    bishops: int
    rooks: int
    queens: int
    kings: int
    white: int
    black: int
    white_to_move: bool
    castling: int  # WHITE_KINGSIDE | WHITE_QUEENSIDE | ...
    en_passant: int  # the square a pawn could capture on, or NO_SQUARE


def board_fields(board: chess.Board) -> BoardFields:
    """
    Return the position on the board as numbers.

    >>> fields = board_fields(chess.Board())
    >>> hex(fields.pawns), fields.castling, fields.en_passant
    ('0xff00000000ff00', 15, -1)
    """
    castling = 0
    for bit, rook in _CASTLING_ROOKS:
        if board.castling_rights & rook:
            castling |= bit
    # Only a capture that is possible counts, as in domain.position.position_key.
    en_passant = board.ep_square if board.ep_square is not None and board.has_legal_en_passant() else NO_SQUARE
    return BoardFields(board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
                       board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK],
                       board.turn == chess.WHITE, castling, en_passant)


def board_from_fields(fields: BoardFields) -> chess.Board:
    """
    Return a board set up from the numbers. Move counters start from zero.

    >>> board_from_fields(board_fields(chess.Board())) == chess.Board()
    True
    """
    board = chess.Board.empty()
    masks = (fields.pawns, fields.knights, fields.bishops, fields.rooks, fields.queens, fields.kings)
    for piece_type, mask in enumerate(masks, start=chess.PAWN):
        for square in chess.scan_forward(mask):
            color = chess.WHITE if fields.white & chess.BB_SQUARES[square] else chess.BLACK
            board.set_piece_at(square, chess.Piece(piece_type, color))
    board.turn = chess.WHITE if fields.white_to_move else chess.BLACK
    rights = 0
    for bit, rook in _CASTLING_ROOKS:
        if fields.castling & bit:
            rights |= rook
    board.castling_rights = rights
    board.ep_square = None if fields.en_passant == NO_SQUARE else fields.en_passant
    return board
