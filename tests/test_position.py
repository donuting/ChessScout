"""domain.position: when two positions are the same."""
import chess

from chessscout.domain.position import position_hash, position_key


def board_after(*moves: str, fen: str = chess.STARTING_FEN) -> chess.Board:
    board = chess.Board(fen)
    for move in moves:
        board.push_san(move)
    return board


def test_move_orders_reaching_the_same_position_share_a_hash():
    assert position_hash(board_after("d4", "Nf6", "c4")) == position_hash(board_after("c4", "Nf6", "d4"))


def test_side_to_move_matters():
    assert position_hash(board_after("Nf3", "Nf6", "Ng1")) != position_hash(board_after("Nf3"))


def test_castling_rights_matter():
    lost = board_after("Nf3", "Nf6", "Rg1", "Ng8", "Rh1", "Nf6")
    kept = board_after("Nf3", "Nf6")
    assert lost.board_fen() == kept.board_fen()
    assert position_hash(lost) != position_hash(kept)


def test_a_usable_en_passant_capture_matters():
    with_capture = board_after("e4", "d5", "e5", "f5")
    without = board_after("e4", "f5", "e5", "d5")  # same pieces, but no capture possible on f6
    assert position_hash(with_capture) != position_hash(without)


def test_an_impossible_en_passant_capture_does_not_matter():
    after_double_step = board_after("e4")  # no black pawn could capture on e3
    no_capture = after_double_step.copy()
    no_capture.ep_square = None
    assert position_key(after_double_step) == position_key(no_capture)
    assert position_hash(after_double_step) == position_hash(no_capture)


def test_known_difference_when_the_capturing_pawn_is_pinned():
    """The key ignores an en passant capture that is illegal because of a pin; the hash doesn't."""
    pinned = board_after("e4", fen="8/8/8/8/k2p3R/8/4P3/4K3 w - - 0 1")
    no_capture = pinned.copy()
    no_capture.ep_square = None
    assert position_key(pinned) == position_key(no_capture)
    assert position_hash(pinned) != position_hash(no_capture)
