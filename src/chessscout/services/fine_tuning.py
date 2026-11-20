"""
Fine-tuning the network on one player's own games.

The network learned how people in general play. Fine-tuning carries on training a copy of it on
a single player's earlier moves, with a small learning rate and for only a few passes, so it
shifts towards that player's habits while keeping what it knew. Unlike the player's history,
which only counts their moves in identical positions, the fine-tuned network can carry a habit
over to positions they haven't reached before, such as preferring to castle early or to trade
queens.

Too much fine-tuning memorises the player's few thousand moves and forgets the rest; too little
changes nothing. So the learning rate and the number of passes are tuned once, for all players,
on the validation moves (Phase 4 of docs/architecture.md, after McIlroy-Young et al., "Learning
Models of Individual Behavior in Chess", KDD 2022, who fine-tuned Maia on individual players).

Needs the optional machine-learning packages: pip install -e ".[ml]".
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Optional, Sequence

import chess
import torch

from chessscout.models.base import CachedPredictor, Predictor
from chessscout.models.baselines import HistoryPredictor
from chessscout.models.neural import MoveNet, NeuralPredictor, encode_positions, load_net, move_index, situation_columns
from chessscout.services.evaluation import Example, evaluate, player_examples
from chessscout.services.evaluation_players import NETWORK_STRENGTH, PlayerData, earlier_games, player_history
from chessscout.services.evaluation_report import PlayerResult

LAYERS = ("all", "head")  # which weights fine-tuning may change: all of them, or only the output layer


@dataclass(frozen=True)
class FineTuneSettings:
    """
    - learning_rate: for the AdamW optimiser, constant. The network was trained from 0.002.
    - passes: how many times to go through the player's moves
    - layers: "all", or "head" to change only the output layer and keep the rest as trained
    - batch_size: small, as a player has only a few thousand moves
    """
    learning_rate: float = 1e-4
    passes: int = 1
    layers: str = "all"
    batch_size: int = 64
    seed: int = 0

    def label(self) -> str:
        """
        >>> FineTuneSettings(3e-4, 2, "head").label()
        'lr 0.0003, 2 passes, head'
        """
        return f"lr {self.learning_rate:g}, {self.passes} pass{'' if self.passes == 1 else 'es'}, {self.layers}"


def load_network(path: str) -> MoveNet:
    """Return the network saved at path."""
    return load_net(path)[0]


def training_moves(examples: Sequence[Example]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the examples' input planes, and the move_index of each move played."""
    planes = torch.from_numpy(encode_positions(situation_columns([e.situation for e in examples])))
    targets = []
    for example in examples:
        board = example.situation.board
        move = board.parse_san(example.move)
        targets.append(move_index(move.from_square, move.to_square, board.turn == chess.WHITE))
    return planes, torch.tensor(targets, dtype=torch.int64)


def fine_tune(net: MoveNet, planes: torch.Tensor, targets: torch.Tensor, learning_rate: float, passes: Iterable[int],
              layers: str = "all", batch_size: int = 64, seed: int = 0) -> Iterator[tuple[int, MoveNet]]:
    """
    Train a copy of net on the moves given, and yield it after each number of passes asked for
    (in increasing order), so several can be scored from one run. The copy is changed in place
    as it goes on, so score each one before asking for the next. net itself is left as it was.

    Batch normalisation keeps the statistics it learned on millions of positions: re-estimating
    them from one player's few batches would shift every layer at once.
    """
    if layers not in LAYERS:
        raise ValueError(f"layers must be one of {LAYERS}")
    tuned = copy.deepcopy(net)
    tuned.eval()  # see above: batch normalisation stays as it was, while the weights train
    trainable = list(tuned.head.parameters()) if layers == "head" else list(tuned.parameters())
    for parameter in tuned.parameters():
        parameter.requires_grad_(False)
    for parameter in trainable:
        parameter.requires_grad_(True)
    optimiser = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed)
    done = 0
    for wanted in sorted(set(passes)):
        while done < wanted:
            order = torch.randperm(len(targets), generator=generator)
            for first in range(0, len(order), batch_size):
                rows = order[first:first + batch_size]
                loss = torch.nn.functional.cross_entropy(tuned(planes[rows]), targets[rows])
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            done += 1
        yield wanted, tuned


def fine_tuned_name(settings: FineTuneSettings) -> str:
    return f"fine-tuned ({settings.label()})"


def history_name(settings: FineTuneSettings) -> str:
    return f"player history + fine-tuned ({settings.label()})"


def score_fine_tuning(players: Iterable[PlayerData], net: MoveNet, learning_rates: Sequence[float],
                      passes: Sequence[int], layers: Sequence[str] = ("all",), for_test: bool = False,
                      network_strength: float = NETWORK_STRENGTH, batch_size: int = 64, seed: int = 0,
                      on_player: Optional[Callable[[PlayerData], None]] = None) -> list[PlayerResult]:
    """
    For each player, fine-tune the network on their moves from before the ones being predicted,
    at every combination of settings, and score it alone and behind their history, on their
    validation moves (or test moves, if for_test). The untuned network is scored the same way,
    so each result can be compared with it.
    """
    results = []
    for data in players:
        examples = data.test if for_test else data.validation
        history = player_history(data, for_test)
        learn_from = player_examples(earlier_games(data, for_test), data.pick.name)
        planes, targets = training_moves(learn_from)

        def scored(predictor: Predictor, history_label: str) -> dict:
            cached = CachedPredictor(predictor)
            behind = HistoryPredictor(history, prior=cached, strength=network_strength, name=history_label)
            return {predictor.name: evaluate(cached, examples), history_label: evaluate(behind, examples)}

        evaluations = scored(NeuralPredictor(net, name="network"), "player history + network")
        for layer in layers:
            for rate in learning_rates:
                for count, tuned in fine_tune(net, planes, targets, rate, passes, layer, batch_size, seed):
                    settings = FineTuneSettings(rate, count, layer, batch_size, seed)
                    evaluations.update(scored(NeuralPredictor(tuned, name=fine_tuned_name(settings)),
                                              history_name(settings)))
        results.append(PlayerResult(data, evaluations))
        if on_player is not None:
            on_player(data)
    return results


def moves_per_second(net: MoveNet, examples: Sequence[Example], batch_size: int = 64) -> float:
    """Return how many of the player's moves one pass of fine-tuning goes through per second, for planning."""
    planes, targets = training_moves(examples)
    start = time.perf_counter()
    for _ in fine_tune(net, planes, targets, 1e-4, [1], batch_size=batch_size):
        pass
    seconds = time.perf_counter() - start
    return len(targets) / seconds if seconds > 0 else math.inf


__all__ = ["FineTuneSettings", "LAYERS", "fine_tune", "fine_tuned_name", "history_name", "load_network",
           "moves_per_second", "score_fine_tuning", "training_moves"]
