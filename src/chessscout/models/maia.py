"""
Maia-2 (Tang et al., NeurIPS 2024), a network trained on Lichess games to predict the move a
human of a given rating plays, wrapped as a predictor so it is scored like ChessScout's own.

It is used as an outside benchmark, and as half of the blend that predicts best in the opening
(see models.ensemble and docs/writeup.md). Unlike ChessScout's network, it was trained on whole
games, so it also predicts past the opening.

Needs the optional maia2 package (MIT licence): pip install -e ".[maia]". It pins PyTorch 2.8,
so install it in an environment of its own if yours has another version. Its weights are
downloaded from Google Drive on first use, and checked against their SHA-256.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import chess

from chessscout.models.base import BatchPredictor, Context, Prediction, Situation

SPEEDS = ("blitz", "rapid")  # the two models Maia-2 publishes
DEFAULT_RATING = 1500  # for a player whose rating is unknown
DEFAULT_MODELS_DIR = "data/maia2_models"


def speed(context: Context) -> str:
    """
    Return which of Maia-2's models suits the game: blitz for anything shorter than 8 minutes,
    as Lichess estimates it (starting time + 40 × increment), and rapid for the rest. Bullet
    games go to the blitz model, the closer of the two.

    >>> speed(Context(time_control=180, increment=2)), speed(Context(time_control=600)), speed(Context())
    ('blitz', 'rapid', 'blitz')
    """
    estimate = (context.time_control or 0) + 40 * (context.increment or 0)
    return "blitz" if estimate < 480 else "rapid"


def load_maia2(models_dir: str = DEFAULT_MODELS_DIR, device: str = "cpu") -> dict[str, Any]:
    """Return Maia-2's blitz and rapid models, downloading them into models_dir the first time."""
    from maia2 import model as maia_model  # pyright: ignore[reportMissingImports]
    return {kind: maia_model.from_pretrained(kind, device, models_dir).eval() for kind in SPEEDS}


class Maia2Predictor(BatchPredictor):
    """
    Maia-2's move probabilities. It reads the player's and the opponent's ratings, and the
    time control, from each situation's context; an unknown rating counts as 1500.

    Maia-2 groups ratings in steps of 100 from 1100 to 2000, so it sees every player from 2000
    up as the same.
    """

    def __init__(self, models: Mapping[str, Any], name: str = "maia-2", batch_size: int = 256) -> None:
        import torch
        from maia2.inference import _masked_softmax, preprocessing  # pyright: ignore[reportMissingImports]
        from maia2.utils import create_elo_dict, get_all_possible_moves, mirror_move  # pyright: ignore[reportMissingImports]
        self._torch, self._softmax, self._preprocess, self._mirror = torch, _masked_softmax, preprocessing, mirror_move
        self._models = models
        self._moves = get_all_possible_moves()
        self._move_index = {move: i for i, move in enumerate(self._moves)}
        self._elo = create_elo_dict()
        self.name, self.batch_size = name, batch_size

    def predict_many(self, situations: Sequence[Situation]) -> list[Prediction]:
        predictions: list[Optional[Prediction]] = [None] * len(situations)
        by_speed: dict[str, list[int]] = {}
        for i, situation in enumerate(situations):
            by_speed.setdefault(speed(situation.context), []).append(i)
        for kind, rows in by_speed.items():
            for first in range(0, len(rows), self.batch_size):
                chunk = rows[first:first + self.batch_size]
                for i, prediction in zip(chunk, self._predict([situations[i] for i in chunk], self._models[kind])):
                    predictions[i] = prediction
        return [p for p in predictions if p is not None]

    def _predict(self, situations: Sequence[Situation], model: Any) -> list[Prediction]:
        torch = self._torch
        boards, own, opponents, legal = [], [], [], []
        for situation in situations:
            context = situation.context
            # Maia-2 mirrors the board when Black is to move, as ChessScout's network does.
            board, own_elo, opponent_elo, legal_mask = self._preprocess(
                situation.board.fen(), context.rating or DEFAULT_RATING, context.opponent_rating or DEFAULT_RATING,
                self._elo, self._move_index)
            boards.append(board)
            own.append(own_elo)
            opponents.append(opponent_elo)
            legal.append(legal_mask)
        with torch.no_grad():
            logits, _, _ = model(torch.stack(boards), torch.tensor(own), torch.tensor(opponents))
            probabilities = self._softmax(logits, torch.stack(legal))
        predictions = []
        for row, situation in enumerate(situations):
            board = situation.board
            p = {}
            for index in legal[row].nonzero().flatten().tolist():
                uci = self._moves[index]
                if board.turn == chess.BLACK:
                    uci = self._mirror(uci)
                p[board.san(chess.Move.from_uci(uci))] = float(probabilities[row, index])
            total = sum(p.values())
            predictions.append(Prediction({move: value / total for move, value in p.items()}, True))
        return predictions
