"""
How much a player's own history helps, by how many of their games it has.

A scout is most useful on players with few games, so it matters how quickly their history pays
off. For each size, every player's history is cut to their most recent that many games from
before the ones being predicted, as if they had played no more, and the predictors that use it
are scored on the same moves as before. The players stay the same at every size, so the points
can be compared; a player with fewer games than a size just uses all of theirs.

A personalised predictor, such as the network fine-tuned on the player's games, can be added
too. It is made again at each size from only the games kept, and scored alone and behind the
player's history.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

from chessscout.models.base import CachedPredictor, MoveCounts, Predictor
from chessscout.models.baselines import HistoryPredictor
from chessscout.services.evaluation import evaluate
from chessscout.services.evaluation_players import (HISTORY_STRENGTH, NETWORK_STRENGTH, PlayerData, earlier_games,
                                                    player_history, popularity_predictors)
from chessscout.services.evaluation_report import PlayerResult

# None: all of a player's earlier games.
HISTORY_SIZES: tuple[Optional[int], ...] = (0, 10, 25, 50, 100, 200, None)


@dataclass(frozen=True)
class CurvePoint:
    games: Optional[int]  # the most games of history each player had; None for all
    fewer: int  # how many players had fewer earlier games than that, and so used all of theirs
    results: list[PlayerResult]


def size_label(games: Optional[int]) -> str:
    """
    >>> size_label(25), size_label(None)
    ('25', 'all')
    """
    return "all" if games is None else str(games)


def learning_curve(players: Iterable[PlayerData], counts: MoveCounts,
                   sizes: Sequence[Optional[int]] = HISTORY_SIZES, for_test: bool = False,
                   network: Optional[Predictor] = None, network_strength: float = NETWORK_STRENGTH,
                   on_player: Optional[Callable[[PlayerData], None]] = None,
                   personalised: Optional[Callable[[PlayerData, Optional[int]], Sequence[Predictor]]] = None,
                   personalised_strength: float = NETWORK_STRENGTH) -> list[CurvePoint]:
    """
    Score player history alone, behind popularity, and behind the network if given, on each
    player's validation moves (or test moves, if for_test), with their history cut to each size.
    The priors don't depend on the size, so each is worked out once per player and reused.

    personalised(player, size) returns predictors made from only the player's most recent that
    many earlier games. Each is scored alone, and behind the history at personalised_strength.
    """
    players = list(players)
    by_size: dict[Optional[int], list[PlayerResult]] = {size: [] for size in sizes}
    for data in players:
        examples = data.test if for_test else data.validation
        _, similar = popularity_predictors(counts, data)
        priors: list[tuple[str, Predictor, float]] = [("popularity", CachedPredictor(similar), HISTORY_STRENGTH)]
        if network is not None:
            priors.append(("network", CachedPredictor(network), network_strength))
        for size in sizes:
            history = player_history(data, for_test, games=size)
            predictors: list[Predictor] = [HistoryPredictor(history, name="player history alone")]
            predictors += [HistoryPredictor(history, prior=prior, strength=strength, name=f"player history + {label}")
                           for label, prior, strength in priors]
            for made in personalised(data, size) if personalised is not None else []:
                cached = CachedPredictor(made)
                predictors += [cached, HistoryPredictor(history, prior=cached, strength=personalised_strength,
                                                        name=f"player history + {made.name}")]
            by_size[size].append(PlayerResult(data, {p.name: evaluate(p, examples) for p in predictors}))
        if on_player is not None:
            on_player(data)
    return [CurvePoint(size, sum(1 for d in players if size is not None and len(earlier_games(d, for_test)) < size),
                       by_size[size]) for size in sizes]
