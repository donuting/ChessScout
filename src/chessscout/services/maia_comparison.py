"""
Comparing ChessScout's predictors with Maia-2, and blending the two.

For each test player, on the same moves and with the same date split as the other evaluations:
Maia-2, the untuned network and the network fine-tuned on the player's earlier games are scored
alone and behind the player's own history, and so is each blend of Maia-2 with the fine-tuned
network asked for.

Two spans of the game can be scored:
- the opening (plies 1-20), what ChessScout predicts, as in the other evaluations;
- later (plies 11-60), skipping the first 10 as the Maia papers do, so the scores can be set
  beside theirs. ChessScout's network only ever learned the first 20 plies.

Needs PyTorch and the maia2 package (see models.maia).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

from chessscout.domain.game import Game
from chessscout.models.base import CachedPredictor, Predictor
from chessscout.models.baselines import HistoryPredictor, count_history
from chessscout.models.ensemble import MODES as BLEND_MODES
from chessscout.models.ensemble import BlendPredictor
from chessscout.models.maia import Maia2Predictor, load_maia2
from chessscout.models.neural import MoveNet, NeuralPredictor
from chessscout.services.evaluation import Example, evaluate, player_examples
from chessscout.services.evaluation_players import PlayerData, earlier_games
from chessscout.services.evaluation_report import PlayerResult
from chessscout.services.fine_tuning import TUNED, TUNED_STRENGTH, fine_tune, training_moves


@dataclass(frozen=True)
class Span:
    """The plies scored: from first_ply (0 for White's first move) up to, not including, max_plies."""
    name: str
    first_ply: int
    max_plies: int


SPANS = {"opening": Span("opening", 0, 20), "late": Span("late", 10, 60)}

STRENGTHS = (0.5, 1.0, 2.0)  # how many games' worth each prior weighs against the player's own history
MAIA_STRENGTH = 1.0  # chosen on the validation moves, behind Maia-2 alone

# The blend chosen on the validation moves (lowest log loss): equal weight on Maia-2 and the
# fine-tuned network, multiplied rather than averaged, behind the player's history at strength 1.
BLEND_WEIGHT = 0.5
BLEND_MODE = "geometric"
BLEND_STRENGTH = 1.0


@dataclass(frozen=True)
class BlendSetting:
    weight: float  # on Maia-2; the rest is on the fine-tuned network
    mode: str = BLEND_MODE


def history_name(prior: str, strength: float) -> str:
    """
    >>> history_name("maia-2", 1.0)
    'history + maia-2 @1'
    """
    return f"history + {prior} @{strength:g}"


BEST_BLEND = history_name(f"{BLEND_MODE} blend w{BLEND_WEIGHT:g}", BLEND_STRENGTH)
FINE_TUNED = history_name("fine-tuned", TUNED_STRENGTH)
MAIA = history_name("maia-2", MAIA_STRENGTH)


def require_maia2() -> None:
    """Raise ImportError if the maia2 package isn't installed."""
    import maia2  # noqa: F401  # pyright: ignore[reportMissingImports]


def load_maia(models_dir: str) -> Predictor:
    """Return Maia-2 as a predictor, downloading its weights into models_dir the first time."""
    return Maia2Predictor(load_maia2(models_dir))


def span_examples(games: Iterable[Game], player: str, span: Span) -> list[Example]:
    """Return the moves player chose in games, within the span."""
    return [e for e in player_examples(games, player, span.max_plies) if e.ply >= span.first_ply]


def score_against_maia(players: Iterable[PlayerData], net: MoveNet, maia: Predictor, span: Span = SPANS["opening"],
                       for_test: bool = False, blends: Sequence[BlendSetting] = (),
                       strengths: Sequence[float] = STRENGTHS,
                       on_player: Optional[Callable[[PlayerData], None]] = None) -> list[PlayerResult]:
    """
    For each player, score Maia-2, the network and the network fine-tuned on their earlier moves
    within the span (with the settings chosen in Phase 4), and each blend asked for: alone, and
    behind their history at each strength. On their validation moves, or test moves if for_test.

    maia is a Maia-2 predictor (models.maia), or anything else to compare with.
    """
    results = []
    for data in players:
        name = data.pick.name
        examples = span_examples(data.split.test if for_test else data.split.validation, name, span)
        learn_from = span_examples(earlier_games(data, for_test), name, span)
        history = count_history((e.situation.board, e.move) for e in learn_from)
        tuned_net = net
        if learn_from:
            planes, targets = training_moves(learn_from)
            for _, tuned_net in fine_tune(net, planes, targets, TUNED.learning_rate, [TUNED.passes], TUNED.layers,
                                          TUNED.batch_size, TUNED.seed):
                pass

        maia_here = CachedPredictor(maia)
        maia_here.name = "maia-2"
        tuned = CachedPredictor(NeuralPredictor(tuned_net, name="fine-tuned"))
        priors: list[Predictor] = [maia_here, CachedPredictor(NeuralPredictor(net, name="network")), tuned]
        priors += [BlendPredictor(maia_here, tuned, b.weight, b.mode) for b in blends]

        evaluations = {}
        for prior in priors:
            evaluations[prior.name] = evaluate(prior, examples)
        evaluations["history alone"] = evaluate(HistoryPredictor(history, name="history alone"), examples)
        for prior in priors:
            for strength in strengths:
                label = history_name(prior.name, strength)
                evaluations[label] = evaluate(HistoryPredictor(history, prior=prior, strength=strength, name=label),
                                              examples)
        results.append(PlayerResult(data, evaluations))
        if on_player is not None:
            on_player(data)
    return results
