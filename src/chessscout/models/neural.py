"""
A small convolutional network that predicts a human's move from the position and their rating,
after Maia (McIlroy-Young et al., KDD 2020), which trained networks like this on Lichess games.

Needs the optional machine-learning packages: pip install -e ".[ml]".

The board is seen from the side to move. When Black is to move it is mirrored top to bottom
and the colours swapped, so the network always plays "up the board" and learns one game, not
two. (Maia and Leela do the same.)

Input: 18 planes of 8x8.
- 0-5: the mover's pawns, knights, bishops, rooks, queens and king
- 6-11: the opponent's, in the same order
- 12-15: castling rights (mover kingside, mover queenside, opponent kingside, opponent
  queenside), each plane all ones or all zeros
- 16: the en passant square, if a capture there is possible
- 17: the mover's rating, as (rating - 1500) / 500 in every square; 0 if unknown

Output: a score for every from-square and to-square, 64 x 64 = 4,096 moves, as seen from the
mover. Most aren't legal in a given position; only the legal ones are turned into
probabilities. A pawn promoting has one score for all four pieces it could become, so they
share it equally. Promotions are very rare in the first 20 plies.

The scores come from a 1x1 convolution with 64 output channels: for each square, the channel
c score is for the move from that square to square c. That costs a few thousand weights,
where a fully connected layer to 4,096 moves would cost millions and was too slow to train on
the development machine.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping, Optional, Sequence

import chess
import numpy as np
import torch
from torch import nn

from chessscout.models.base import BatchPredictor, Prediction, Situation
from chessscout.models.encoding import (BLACK_KINGSIDE, BLACK_QUEENSIDE, NO_SQUARE, WHITE_KINGSIDE, WHITE_QUEENSIDE,
                                        board_fields)

PLANES = 18
MOVES = 64 * 64
PIECES = ("pawns", "knights", "bishops", "rooks", "queens", "kings")
POSITION_COLUMNS = PIECES + ("white", "black", "white_to_move", "castling", "en_passant", "rating")
RATING_CENTRE, RATING_SCALE = 1500.0, 500.0


# ---------------------------------------------------------------- encoding

def _squares(masks: np.ndarray) -> np.ndarray:
    """Return 64-bit masks as (N, 64) arrays of 0s and 1s, square a1 first."""
    as_bytes = np.ascontiguousarray(masks, dtype="<u8").view(np.uint8).reshape(-1, 8)
    return np.unpackbits(as_bytes, axis=1, bitorder="little")


def encode_positions(columns: Mapping[str, np.ndarray]) -> np.ndarray:
    """
    Return the network's input planes, shape (N, 18, 8, 8), for positions given as the columns
    of storage.training_examples (see models.encoding): pawns ... black as uint64,
    white_to_move, castling, en_passant, and rating (NaN or negative for unknown).
    """
    white_to_move = np.asarray(columns["white_to_move"], dtype=bool)
    count = len(white_to_move)

    def as_mover(mask: np.ndarray) -> np.ndarray:
        # Mirroring the board top to bottom reverses the order of the ranks, which are the bytes.
        mask = np.asarray(mask, dtype=np.uint64)
        return np.where(white_to_move, mask, mask.byteswap())

    white, black = as_mover(columns["white"]), as_mover(columns["black"])
    mover = np.where(white_to_move, white, black)
    opponent = np.where(white_to_move, black, white)
    pieces = [as_mover(columns[name]) for name in PIECES]
    masks = np.stack([piece & mover for piece in pieces] + [piece & opponent for piece in pieces], axis=1)

    planes = np.zeros((count, PLANES, 64), dtype=np.float32)
    planes[:, :12] = _squares(masks.reshape(-1)).reshape(count, 12, 64)

    castling = np.asarray(columns["castling"], dtype=np.uint8)
    white_rights = castling & (WHITE_KINGSIDE | WHITE_QUEENSIDE)
    black_rights = (castling & (BLACK_KINGSIDE | BLACK_QUEENSIDE)) >> 2  # now in the same bits as White's
    mover_rights = np.where(white_to_move, white_rights, black_rights)
    opponent_rights = np.where(white_to_move, black_rights, white_rights)
    planes[:, 12] = (mover_rights & WHITE_KINGSIDE).astype(bool)[:, None]
    planes[:, 13] = (mover_rights & WHITE_QUEENSIDE).astype(bool)[:, None]
    planes[:, 14] = (opponent_rights & WHITE_KINGSIDE).astype(bool)[:, None]
    planes[:, 15] = (opponent_rights & WHITE_QUEENSIDE).astype(bool)[:, None]

    en_passant = np.asarray(columns["en_passant"], dtype=np.int64)
    has_square = en_passant != NO_SQUARE
    squares = np.where(white_to_move, en_passant, en_passant ^ MIRROR)
    planes[np.flatnonzero(has_square), 16, squares[has_square]] = 1.0

    rating = np.asarray(columns["rating"], dtype=np.float64)
    known = np.isfinite(rating) & (rating > 0)
    planes[:, 17] = np.where(known, (rating - RATING_CENTRE) / RATING_SCALE, 0.0)[:, None]
    return planes.reshape(count, PLANES, 8, 8)


# Mirroring a square top to bottom (a1 <-> a8) flips the bits of its rank.
MIRROR = 56


def move_index(from_square: int, to_square: int, white_to_move: bool) -> int:
    """
    Return the network's index for a move, as seen from the mover.

    >>> move_index(chess.E2, chess.E4, True), move_index(chess.E7, chess.E5, False)
    (796, 796)
    """
    if not white_to_move:
        from_square, to_square = from_square ^ MIRROR, to_square ^ MIRROR
    return from_square * 64 + to_square


def uci_squares(moves: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return the from and to squares of each move in UCI ("e2e4", "e7e8q")."""
    from_squares = np.array([chess.parse_square(move[:2]) for move in moves], dtype=np.int64)
    to_squares = np.array([chess.parse_square(move[2:4]) for move in moves], dtype=np.int64)
    return from_squares, to_squares


def square_indices(from_squares: np.ndarray, to_squares: np.ndarray, white_to_move: np.ndarray) -> np.ndarray:
    """Return move_index for many moves at once, given as arrays of squares."""
    flip = np.where(np.asarray(white_to_move, dtype=bool), 0, MIRROR)
    return (from_squares ^ flip) * 64 + (to_squares ^ flip)


def move_indices(moves: Sequence[str], white_to_move: np.ndarray) -> np.ndarray:
    """Return move_index for each move in UCI, such as the move column of the training examples."""
    return square_indices(*uci_squares(moves), white_to_move)


# ---------------------------------------------------------------- the network

@dataclass(frozen=True)
class NetConfig:
    """The network's size: channels per layer, and residual blocks of two convolutions each."""
    channels: int = 32
    blocks: int = 4


class _Block(nn.Module):
    """Two 3x3 convolutions whose result is added to the input (a residual block)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.norm1(self.conv1(x)))
        return torch.relu(x + self.norm2(self.conv2(y)))


class MoveNet(nn.Module):
    """Input planes (N, 18, 8, 8) in, a score for each of the 4,096 moves (N, 4096) out."""

    def __init__(self, config: NetConfig = NetConfig()) -> None:
        super().__init__()
        self.config = config
        self.stem = nn.Sequential(nn.Conv2d(PLANES, config.channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(config.channels), nn.ReLU())
        self.blocks = nn.Sequential(*[_Block(config.channels) for _ in range(config.blocks)])
        self.head = nn.Conv2d(config.channels, 64, 1)  # channel c at a square: the move from there to square c
        # Storing each square's channels together ("channels last") trained 1.65 times faster on
        # the development machine's CPU, with the same results.
        self.to(memory_format=torch.channels_last)  # type: ignore[call-overload]

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        planes = planes.contiguous(memory_format=torch.channels_last)
        scores = self.head(self.blocks(self.stem(planes)))  # (N, to, rank, file)
        # (N, to, from) -> (N, from, to), so index from * 64 + to matches move_index.
        return scores.flatten(2).transpose(1, 2).reshape(-1, MOVES)


def parameter_count(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def save_net(path: str, net: MoveNet, info: Optional[Mapping[str, object]] = None) -> None:
    """Save the network's weights and size, with any notes about how it was trained."""
    torch.save({"config": asdict(net.config), "state": net.state_dict(), "info": dict(info or {})}, path)


def load_net(path: str) -> tuple[MoveNet, dict]:
    """Return a saved network, ready to predict with, and its notes."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = MoveNet(NetConfig(**saved["config"]))
    net.load_state_dict(saved["state"])
    net.eval()
    return net, saved["info"]


# ---------------------------------------------------------------- predicting

class NeuralPredictor(BatchPredictor):
    """
    Moves are as likely as the network says, among the legal ones. It answers for any position,
    seen before or not, so its predictions are always marked known.
    """

    def __init__(self, net: MoveNet, name: str = "network", batch_size: int = 1024) -> None:
        self._net = net
        self._batch_size = batch_size
        self.name = name

    def predict_many(self, situations: Sequence[Situation]) -> list[Prediction]:
        self._net.eval()
        predictions: list[Prediction] = []
        for start in range(0, len(situations), self._batch_size):
            batch = situations[start:start + self._batch_size]
            with torch.no_grad():
                scores = self._net(torch.from_numpy(encode_positions(situation_columns(batch)))).numpy()
            predictions.extend(_legal_probabilities(situation.board, row) for situation, row in zip(batch, scores))
        return predictions


def situation_columns(situations: Sequence[Situation]) -> dict[str, np.ndarray]:
    """Return the situations' positions and ratings as columns, as encode_positions takes them."""
    fields = [board_fields(situation.board) for situation in situations]
    columns: dict[str, np.ndarray] = {name: np.array([getattr(f, name) for f in fields], dtype=np.uint64)
                                      for name in PIECES + ("white", "black")}
    columns["white_to_move"] = np.array([f.white_to_move for f in fields], dtype=bool)
    columns["castling"] = np.array([f.castling for f in fields], dtype=np.uint8)
    columns["en_passant"] = np.array([f.en_passant for f in fields], dtype=np.int64)
    columns["rating"] = np.array([math.nan if s.context.rating is None else s.context.rating for s in situations],
                                 dtype=np.float64)
    return columns


def _legal_probabilities(board: chess.Board, scores: np.ndarray) -> Prediction:
    """Return a softmax of the scores over the legal moves only, by SAN."""
    moves = list(board.legal_moves)
    if not moves:
        return Prediction({}, known=True)
    white_to_move = board.turn == chess.WHITE
    chosen = np.array([scores[move_index(m.from_square, m.to_square, white_to_move)] for m in moves], dtype=np.float64)
    weights = np.exp(chosen - chosen.max())
    weights /= weights.sum()
    return Prediction({board.san(move): float(w) for move, w in zip(moves, weights)}, known=True)
