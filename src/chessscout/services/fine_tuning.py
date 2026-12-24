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
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Optional, Sequence

import chess
import torch

from chessscout.domain.game import Game
from chessscout.models.base import CachedPredictor, Predictor
from chessscout.models.baselines import HistoryPredictor, count_history
from chessscout.models.neural import MoveNet, NeuralPredictor, encode_positions, load_net, move_index, situation_columns
from chessscout.services.evaluation import Example, evaluate, player_examples
from chessscout.services.evaluation_players import (NETWORK_STRENGTH, PlayerData, earlier_games, player_history,
                                                    recent_earlier_games)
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


# The defaults every function here starts from, unless told otherwise.
DEFAULTS = FineTuneSettings()

# Chosen on the validation moves in Phase 4 (docs/architecture.md, "Fine-tuning per player").
TUNED = FineTuneSettings(learning_rate=1e-4, passes=4)
TUNED_STRENGTH = 2.0  # how many games' worth the fine-tuned network weighs against the player's own history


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
              layers: str = DEFAULTS.layers, batch_size: int = DEFAULTS.batch_size,
              seed: int = DEFAULTS.seed) -> Iterator[tuple[int, MoveNet]]:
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


def fine_tuned_network(net: MoveNet, planes: torch.Tensor, targets: torch.Tensor,
                       settings: FineTuneSettings = TUNED) -> MoveNet:
    """Return a copy of net fine-tuned on planes and targets with settings; net itself is unchanged."""
    tuned = net
    for _, tuned in fine_tune(net, planes, targets, settings.learning_rate, [settings.passes], settings.layers,
                              settings.batch_size, settings.seed):
        pass  # fine_tune yields once per pass count asked for; with one, the last yield is the result
    return tuned


def fine_tuned_name(settings: FineTuneSettings) -> str:
    return f"fine-tuned ({settings.label()})"


def history_name(settings: FineTuneSettings, strength: Optional[float] = None) -> str:
    """
    The name of player history leaning on the fine-tuned network, with the history's strength if given.

    >>> history_name(FineTuneSettings(1e-4, 4), 2.0)
    'player history + fine-tuned (lr 0.0001, 4 passes, all), strength 2'
    """
    suffix = "" if strength is None else f", strength {strength:g}"
    return f"player history + fine-tuned ({settings.label()}){suffix}"


def fine_tuned_predictors(net: MoveNet, data: PlayerData, learning_rate: float, passes: Sequence[int],
                          layers: str = DEFAULTS.layers, for_test: bool = False, games: Optional[int] = None,
                          batch_size: int = DEFAULTS.batch_size, seed: int = DEFAULTS.seed) -> list[NeuralPredictor]:
    """
    Fine-tune the network on the player's own moves in their most recent that many games from
    before the ones being predicted (None for all of them), and return it after each number of
    passes asked for, in increasing order. With no games, each is the untuned network.
    """
    examples = player_examples(recent_earlier_games(data, for_test, games), data.pick.name)
    counts = sorted(set(passes))

    def name(count: int) -> str:
        return fine_tuned_name(FineTuneSettings(learning_rate, count, layers, batch_size, seed))

    if not examples:
        return [NeuralPredictor(net, name=name(count)) for count in counts]
    planes, targets = training_moves(examples)
    # Each yielded network is changed in place by the passes after it, so each one is copied.
    return [NeuralPredictor(copy.deepcopy(tuned), name=name(count))
            for count, tuned in fine_tune(net, planes, targets, learning_rate, counts, layers, batch_size, seed)]


def _scored(predictor: Predictor, behind: Sequence[tuple[str, float]], history: dict[int, Counter[str]],
            examples: Sequence[Example]) -> dict:
    """Score predictor on examples alone, then behind the player's history at each (label, strength) in behind."""
    cached = CachedPredictor(predictor)
    scores = {predictor.name: evaluate(cached, examples)}
    for label, strength in behind:
        scores[label] = evaluate(HistoryPredictor(history, prior=cached, strength=strength, name=label), examples)
    return scores


def score_fine_tuning(players: Iterable[PlayerData], net: MoveNet, learning_rates: Sequence[float],
                      passes: Sequence[int], layers: Sequence[str] = (DEFAULTS.layers,), for_test: bool = False,
                      network_strength: float = NETWORK_STRENGTH, batch_size: int = DEFAULTS.batch_size,
                      seed: int = DEFAULTS.seed,
                      on_player: Optional[Callable[[PlayerData], None]] = None,
                      tuned_strengths: Optional[Sequence[float]] = None) -> list[PlayerResult]:
    """
    For each player, fine-tune the network on their moves from before the ones being predicted,
    at every combination of settings, and score it alone and behind their history, on their
    validation moves (or test moves, if for_test). The untuned network is scored the same way,
    at network_strength, so each result can be compared with it.

    tuned_strengths gives the history's strengths to try behind the fine-tuned network, each
    named with its strength; by default, only network_strength, and the names leave it out.
    """
    strengths: list[Optional[float]] = list(tuned_strengths) if tuned_strengths else [None]
    results = []
    for data in players:
        examples = data.test if for_test else data.validation
        history = player_history(data, for_test)
        learn_from = player_examples(earlier_games(data, for_test), data.pick.name)
        planes, targets = training_moves(learn_from)

        evaluations = _scored(NeuralPredictor(net, name="network"), [("player history + network", network_strength)],
                              history, examples)
        for layer in layers:
            for rate in learning_rates:
                for count, tuned in fine_tune(net, planes, targets, rate, passes, layer, batch_size, seed):
                    settings = FineTuneSettings(rate, count, layer, batch_size, seed)
                    behind = [(history_name(settings, strength),
                               network_strength if strength is None else strength) for strength in strengths]
                    evaluations.update(_scored(NeuralPredictor(tuned, name=fine_tuned_name(settings)), behind,
                                               history, examples))
        results.append(PlayerResult(data, evaluations))
        if on_player is not None:
            on_player(data)
    return results


def personalised_predictor(net: MoveNet, games: Sequence[Game], player: str,
                           settings: FineTuneSettings = TUNED, strength: float = TUNED_STRENGTH) -> Predictor:
    """
    Return the best predictor from Phase 4 for player: their own move counts from games, leaning
    on the network fine-tuned on their moves in them. Every game given is learned from, so give
    only games from before the ones to predict. With no moves of theirs, it is the network alone.
    """
    examples = player_examples(games, player)
    tuned = net
    if examples:
        planes, targets = training_moves(examples)
        tuned = fine_tuned_network(net, planes, targets, settings)
    history = count_history((example.situation.board, example.move) for example in examples)
    return HistoryPredictor(history, prior=CachedPredictor(NeuralPredictor(tuned, name="fine-tuned network")),
                            strength=strength, name="player history + fine-tuned network")


def moves_per_second(net: MoveNet, examples: Sequence[Example], batch_size: int = DEFAULTS.batch_size) -> float:
    """Return how many of the player's moves one pass of fine-tuning goes through per second, for planning."""
    planes, targets = training_moves(examples)
    start = time.perf_counter()
    for _ in fine_tune(net, planes, targets, TUNED.learning_rate, [1], batch_size=batch_size):
        pass
    seconds = time.perf_counter() - start
    return len(targets) / seconds if seconds > 0 else math.inf


__all__ = ["DEFAULTS", "FineTuneSettings", "LAYERS", "fine_tune", "fine_tuned_name", "fine_tuned_network", "fine_tuned_predictors", "history_name",
           "load_network", "moves_per_second", "personalised_predictor", "score_fine_tuning", "training_moves",
           "TUNED", "TUNED_STRENGTH"]
