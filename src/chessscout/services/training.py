"""
Training the neural move predictor on exported examples (see services.training_data).

Training shows the network batches of positions and the moves played in them, and nudges its
weights to make those moves more likely: it lowers the cross-entropy (log loss) over all 4,096
from-to scores. Every so often it is checked on validation positions, from games it never
trains on, the way evaluation scores predictors: log loss and top-1 over the legal moves only,
so the figures mean the same as in Phase 2.

Needs the optional machine-learning packages: pip install -e ".[ml]".
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import chess
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch

from chessscout.models.encoding import BoardFields, board_from_fields
from chessscout.models.neural import (POSITION_COLUMNS, MoveNet, NetConfig, NeuralPredictor, encode_positions,
                                      load_net, move_index, parameter_count, save_net)

__all__ = ["Check", "NetConfig", "TrainReport", "TrainSettings", "load_predictor", "train"]
from chessscout.services.evaluation import STAGES
from chessscout.services.training_data import TRAIN_FILE, VALIDATION_FILE
from chessscout.storage.training_examples import read_examples

PIECE_AND_COLOUR_COLUMNS = POSITION_COLUMNS[:8]  # pawns ... kings, white, black


@dataclass(frozen=True)
class TrainSettings:
    """
    - examples: how many training examples to use, drawn at random; None for all
    - epochs: how many times to go through them
    - batch_size, learning_rate, weight_decay: for the AdamW optimiser. The learning rate falls
      smoothly to zero over the run (cosine decay), which usually ends a run better than a
      constant rate.
    - validation_examples: how many validation positions to check on, drawn at random
    - validate_every: check after this many batches, and at the end
    """
    config: NetConfig = NetConfig()
    examples: Optional[int] = 2_000_000
    epochs: int = 1
    batch_size: int = 1024
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    validation_examples: int = 50_000
    validate_every: int = 250
    seed: int = 0


@dataclass(frozen=True)
class Check:
    """Scores on the validation positions, over legal moves only, at one point in training."""
    step: int
    examples_seen: int
    minutes: float
    train_loss: float  # the average over the batches since the last check, over all 4,096 scores
    log_loss: float
    top1: float
    by_stage: dict[str, tuple[float, float]] = field(default_factory=dict)  # stage: (log loss, top-1)


@dataclass(frozen=True)
class TrainReport:
    settings: TrainSettings
    weights: int
    train_examples: int
    validation_examples: int
    checks: list[Check]
    minutes: float

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- data

@dataclass(frozen=True)
class _Examples:
    columns: dict[str, np.ndarray]  # position columns, as models.neural.encode_positions takes them
    targets: np.ndarray  # move_index of the move played
    ply: np.ndarray

    def __len__(self) -> int:
        return len(self.targets)

    def take(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        return {name: values[rows] for name, values in self.columns.items()}


def load_examples(path: str, count: Optional[int], seed: int) -> _Examples:
    """Return `count` examples from the file or folder at path, drawn at random (all if None)."""
    table = read_examples(path, list(POSITION_COLUMNS) + ["ply", "move"])
    if count is not None and count < table.num_rows:
        rows = np.random.default_rng(seed).choice(table.num_rows, size=count, replace=False)
        table = table.take(pa.array(np.sort(rows)))
    columns = {name: _numpy(table[name]) for name in POSITION_COLUMNS}
    targets = _targets(table["move"], columns["white_to_move"])
    return _Examples(columns, targets, _numpy(table["ply"]).astype(np.int64))


def _numpy(column: pa.ChunkedArray) -> np.ndarray:
    if column.null_count:
        column = pc.fill_null(column.cast(pa.float64()), math.nan)
    return column.to_numpy()


def _targets(moves: pa.ChunkedArray, white_to_move: np.ndarray) -> np.ndarray:
    """Return move_index for each move. There are only about 1,800 different moves, so each is parsed once."""
    encoded = moves.dictionary_encode().combine_chunks()
    words = encoded.dictionary.to_pylist()
    from_squares = np.array([chess.parse_square(w[:2]) for w in words], dtype=np.int64)
    to_squares = np.array([chess.parse_square(w[2:4]) for w in words], dtype=np.int64)
    codes = encoded.indices.to_numpy()
    flip = np.where(white_to_move, 0, 56)
    return (from_squares[codes] ^ flip) * 64 + (to_squares[codes] ^ flip)


def fields_at(examples: _Examples, i: int) -> BoardFields:
    """Return example i's position."""
    c = examples.columns
    masks = {name: int(c[name][i]) for name in PIECE_AND_COLOUR_COLUMNS}
    return BoardFields(**masks, white_to_move=bool(c["white_to_move"][i]), castling=int(c["castling"][i]),
                       en_passant=int(c["en_passant"][i]))


def legal_indices(examples: _Examples) -> np.ndarray:
    """
    Return, for each example, the move_index of every legal move, padded with -1 to the same
    length: shape (N, most legal moves). For scoring over legal moves only.
    """
    rows: list[list[int]] = []
    for i in range(len(examples)):
        board = board_from_fields(fields_at(examples, i))
        white = board.turn == chess.WHITE
        rows.append([move_index(m.from_square, m.to_square, white) for m in board.legal_moves])
    width = max((len(row) for row in rows), default=1)
    padded = np.full((len(rows), width), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        padded[i, :len(row)] = row
    return padded


# ---------------------------------------------------------------- scoring

def legal_scores(net: MoveNet, examples: _Examples, legal: np.ndarray,
                 batch_size: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Return each example's log loss and top-1 (1.0 or 0.0) over its legal moves."""
    net.eval()
    losses, hits = [], []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            rows = np.arange(start, min(start + batch_size, len(examples)))
            scores = net(torch.from_numpy(encode_positions(examples.take(rows))))
            index = torch.from_numpy(legal[rows])
            chosen = scores.gather(1, index.clamp(min=0)).masked_fill(index < 0, -math.inf)
            target = torch.from_numpy(examples.targets[rows])
            played = scores.gather(1, target[:, None])[:, 0]
            losses.append((torch.logsumexp(chosen, dim=1) - played).numpy())
            # The best legal move's index; a promotion's four moves share a score, and count as one.
            best = index.gather(1, chosen.argmax(dim=1, keepdim=True))[:, 0]
            hits.append((best == target).float().numpy())
    return np.concatenate(losses), np.concatenate(hits)


def check(net: MoveNet, examples: _Examples, legal: np.ndarray, step: int, seen: int, minutes: float,
          train_loss: float) -> Check:
    losses, hits = legal_scores(net, examples, legal)
    move_number = examples.ply // 2 + 1
    by_stage = {}
    for label, first, last in STAGES:
        mask = (move_number >= first) & (move_number <= (last if last is not None else 10**9))
        if mask.any():
            by_stage[label] = (float(losses[mask].mean()), float(hits[mask].mean()))
    return Check(step, seen, minutes, train_loss, float(losses.mean()), float(hits.mean()), by_stage)


# ---------------------------------------------------------------- training

def train(data_dir: str, out: str, settings: TrainSettings = TrainSettings(),
          on_check: Optional[Callable[[Check], None]] = None) -> TrainReport:
    """
    Train a network on the examples exported to data_dir, check it on the validation examples
    as it goes, and save it to out after every check (so a long run that is stopped keeps its
    progress). Return how it went.
    """
    start = time.perf_counter()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.manual_seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    train_set = load_examples(os.path.join(data_dir, TRAIN_FILE), settings.examples, settings.seed)
    validation = load_examples(os.path.join(data_dir, VALIDATION_FILE), settings.validation_examples, settings.seed)
    legal = legal_indices(validation)

    net = MoveNet(settings.config)
    optimiser = torch.optim.AdamW(net.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    batches_per_epoch = math.ceil(len(train_set) / settings.batch_size)
    total_steps = batches_per_epoch * settings.epochs
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps)))

    checks: list[Check] = []
    step = seen = 0
    running, running_batches = 0.0, 0

    def record() -> None:
        nonlocal running, running_batches
        minutes = (time.perf_counter() - start) / 60
        result = check(net, validation, legal, step, seen, minutes,
                       running / running_batches if running_batches else math.nan)
        checks.append(result)
        running, running_batches = 0.0, 0
        save_net(out, net, {"settings": asdict(settings), "checks": [asdict(c) for c in checks]})
        if on_check is not None:
            on_check(result)
        net.train()

    record()  # before training: an untrained network should be close to uniform
    for _ in range(settings.epochs):
        order = rng.permutation(len(train_set))
        for first in range(0, len(order), settings.batch_size):
            rows = order[first:first + settings.batch_size]
            planes = torch.from_numpy(encode_positions(train_set.take(rows)))
            targets = torch.from_numpy(train_set.targets[rows])
            loss = torch.nn.functional.cross_entropy(net(planes), targets)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            step += 1
            seen += len(rows)
            running += loss.item()
            running_batches += 1
            if step % settings.validate_every == 0 and step < total_steps:
                record()
    record()
    return TrainReport(settings, parameter_count(net), len(train_set), len(validation), checks,
                       (time.perf_counter() - start) / 60)


def load_predictor(path: str, name: str = "network") -> NeuralPredictor:
    """Return a predictor for the network saved at path, for scoring it like the baselines."""
    net, _ = load_net(path)
    return NeuralPredictor(net, name=name)
