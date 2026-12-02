"""
Scoring move predictors on a player's games.

The games are split by date: a predictor learns from the earlier ones and is tested on the
latest, as it would be when scouting someone. A random split would let it learn from games
played after the ones it is tested on, and score better than it really would.

Each test example is one move the player chose, early in a game. The scores:

- top-1 and top-3: how often the move played was the predictor's first choice, or among its
  first three. When moves tie, the places they share are split between them, so a predictor
  that can't tell moves apart isn't credited for the order they happen to be listed in.
- log loss: the average of -ln(probability given to the move played). Lower is better. It
  rewards being confident when right and punishes being confident when wrong.
- known: how often the predictor had data for the position, rather than guessing.

Calibration checks whether a predictor's probabilities can be taken at their word: of the
moves it gave about 60%, was about 60% played? Probabilities are put in bins, and each bin
keeps how many moves fell in it, the probabilities given and how many were played. Bins add up
across players, so they pool like the scores. Two views:

- first choice: the probability of the predictor's most likely move, and whether it was played
  (with the top-1 credit, so ties are split). This is the "they'll play e4, 60%" a scout shows.
- every move: every move the predictor gave a probability, and whether it was the one played.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Collection, Iterable, Mapping, Optional, Sequence

import chess

from chessscout.domain.game import Game, colour_of
from chessscout.domain.position import position_hash
from chessscout.models.base import Context, CountQuery, Prediction, Predictor, Situation
from chessscout.storage.moves_table import DEFAULT_MAX_PLIES, MoveFilter, MovesTable

# The smallest probability counted in log loss, so one impossible-looking move can't make it infinite.
MIN_PROBABILITY = 1e-15

# How far into each game moves are predicted, and counted: as far as the moves table follows games.
MAX_PLIES = DEFAULT_MAX_PLIES

# Which part of the opening a move is in, by the player's move number (None: no end).
STAGES = (("moves 1-5", 1, 5), ("moves 6-10", 6, 10), ("moves 11+", 11, None))


def in_stage(move_number: int, first: int, last: Optional[int]) -> bool:
    """
    Return whether a move number is in the stage from first to last (see STAGES).

    >>> in_stage(5, 1, 5), in_stage(6, 1, 5), in_stage(40, 11, None)
    (True, False, True)
    """
    return move_number >= first and (last is None or move_number <= last)


class TableCounts:
    """Counts moves for models from a moves table, followed for at most max_plies plies."""

    def __init__(self, table: MovesTable, max_plies: Optional[int] = None) -> None:
        self._table = table
        self._max_plies = max_plies

    def count_moves(self, positions: Collection[int], query: CountQuery) -> dict[int, dict[str, int]]:
        where = MoveFilter(max_plies=self._max_plies, played_before=query.played_before,
                           min_rating=query.min_rating, max_rating=query.max_rating,
                           time_controls=None if query.time_control is None else (query.time_control,))
        found = self._table.moves_from(positions, where)
        return {position: {entry.move: entry.outcomes.games for entry in moves} for position, moves in found.items()}

    def latest_played_at(self) -> Optional[datetime]:
        """Return when the table's most recent dated game started."""
        return self._table.latest_played_at()

    def close(self) -> None:
        self._table.close()

    def __enter__(self) -> TableCounts:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_population(root: str, max_plies: Optional[int] = MAX_PLIES) -> TableCounts:
    """Return move counts from the moves table at root, for popularity predictors."""
    return TableCounts(MovesTable(root), max_plies)


@dataclass(frozen=True)
class Split:
    """Games divided by date: learn from train, tune on validation, report on test."""
    train: list[Game]
    validation: list[Game]
    test: list[Game]

    @property
    def test_start(self) -> Optional[datetime]:
        """When the first game a model may not learn from started: the first validation or test game."""
        later = self.validation or self.test
        return later[0].played_at if later else None


def time_split(games: Iterable[Game], validation: float = 0.15, test: float = 0.15) -> Split:
    """
    Return the games divided by when they were played: the latest `test` share for testing,
    the `validation` share before them for tuning, and the rest for learning. Games with no date
    can't be placed, so they are left out.
    """
    if validation < 0 or test < 0 or validation + test > 1:
        raise ValueError("validation and test must be shares between 0 and 1, adding up to at most 1")
    dated = sorted((game for game in games if game.played_at is not None),
                   key=lambda game: (game.played_at, game.game_id or ""))
    test_count = round(len(dated) * test)
    validation_count = round(len(dated) * validation)
    train_end = len(dated) - test_count - validation_count
    return Split(dated[:train_end], dated[train_end:len(dated) - test_count], dated[len(dated) - test_count:])


@dataclass(frozen=True, eq=False)
class Example:
    """A move the player chose: the situation they chose it in, and the move."""
    situation: Situation
    move: str
    ply: int  # 0 for White's first move
    game_id: Optional[str]

    @property
    def move_number(self) -> int:
        return self.ply // 2 + 1


def player_examples(games: Iterable[Game], player: str, max_plies: int = MAX_PLIES) -> list[Example]:
    """
    Return the moves player chose in the first max_plies plies of each game they played. Names
    are compared ignoring case.

    A game stops giving examples where it returns to a position it already reached, as the moves
    table stops counting there too.
    """
    examples = []
    for game in games:
        color = colour_of(game, player)
        if color is None:
            continue
        rating, opponent = ((game.white_rating, game.black_rating) if color == chess.WHITE
                            else (game.black_rating, game.white_rating))
        context = Context(player=player, rating=rating, time_control=game.time_control, played_at=game.played_at,
                          opponent_rating=opponent, increment=game.increment)
        board = chess.Board()
        seen = {position_hash(board)}
        for ply, move in enumerate(game.moves[:max_plies]):
            if board.turn == color:
                examples.append(Example(Situation(board.copy(stack=False), context), move, ply, game.game_id))
            try:
                board.push_san(move)
            except ValueError:
                break
            current = position_hash(board)
            if current in seen:
                break
            seen.add(current)
    return examples


@dataclass(frozen=True)
class Scores:
    examples: int
    top1: float
    top3: float
    log_loss: float
    known: float  # the share of examples the predictor had data for


NO_SCORES = Scores(0, 0.0, 0.0, 0.0, 0.0)  # the scores of no examples at all


CALIBRATION_BINS = 10  # of equal width: 0-10%, 10-20%, ... 90-100%


@dataclass(frozen=True)
class Calibration:
    """
    How sure a predictor was against how often it was right, in CALIBRATION_BINS bins of the
    probability it gave. For each bin: how many moves fell in it, the sum of the probabilities
    given, and how many were played.
    """
    counts: tuple[int, ...] = (0,) * CALIBRATION_BINS
    said: tuple[float, ...] = (0.0,) * CALIBRATION_BINS
    played: tuple[float, ...] = (0.0,) * CALIBRATION_BINS

    def __add__(self, other: Calibration) -> Calibration:
        return Calibration(tuple(a + b for a, b in zip(self.counts, other.counts)),
                           tuple(a + b for a, b in zip(self.said, other.said)),
                           tuple(a + b for a, b in zip(self.played, other.played)))

    def error(self) -> float:
        """
        The expected calibration error: the gap between the average probability given and how
        often the moves were played, in each bin, averaged over the moves. 0 is perfect.

        >>> Calibration.of([(0.75, 1.0), (0.75, 1.0), (0.75, 1.0), (0.75, 0.0)]).error()
        0.0
        >>> round(Calibration.of([(0.9, 0.0), (0.1, 0.0)]).error(), 2)
        0.5
        """
        total = sum(self.counts)
        return sum(abs(s - p) for s, p in zip(self.said, self.played)) / total if total else 0.0

    @staticmethod
    def of(pairs: Iterable[tuple[float, float]]) -> Calibration:
        """Return the calibration of (probability given, how much it was played) pairs."""
        counts = [0] * CALIBRATION_BINS
        said = [0.0] * CALIBRATION_BINS
        played = [0.0] * CALIBRATION_BINS
        for probability, outcome in pairs:
            b = min(int(probability * CALIBRATION_BINS), CALIBRATION_BINS - 1)
            counts[b] += 1
            said[b] += probability
            played[b] += outcome
        return Calibration(tuple(counts), tuple(said), tuple(played))

    def bins(self) -> list[dict]:
        """Return each bin that has moves as plain data: its range, how many moves, the average said and played."""
        return [{"from": b / CALIBRATION_BINS, "to": (b + 1) / CALIBRATION_BINS, "moves": n,
                 "said": s / n, "played": p / n}
                for b, (n, s, p) in enumerate(zip(self.counts, self.said, self.played)) if n]


@dataclass(frozen=True)
class Evaluation:
    predictor: str
    overall: Scores
    by_stage: Mapping[str, Scores]
    first_choice: Calibration = field(default_factory=Calibration)
    every_move: Calibration = field(default_factory=Calibration)


def evaluate(predictor: Predictor, examples: Sequence[Example]) -> Evaluation:
    """
    Return how well predictor predicted the moves in examples, overall and by stage of the
    opening. Stages with no examples are left out.
    """
    predictions = predictor.predict_many([example.situation for example in examples])
    scored = list(zip(examples, predictions))
    by_stage = {}
    for label, first, last in STAGES:
        here = [(e, p) for e, p in scored if in_stage(e.move_number, first, last)]
        if here:
            by_stage[label] = _scores(here)
    first_choice = Calibration.of((max(p.probabilities.values(), default=0.0), top_k_credit(p.probabilities, e.move, 1))
                                  for e, p in scored)
    every_move = Calibration.of((probability, 1.0 if move == e.move else 0.0)
                                for e, p in scored for move, probability in p.probabilities.items())
    return Evaluation(predictor.name, _scores(scored), by_stage, first_choice, every_move)


def _scores(scored: Sequence[tuple[Example, Prediction]]) -> Scores:
    if not scored:
        return NO_SCORES
    count = len(scored)
    top1 = sum(top_k_credit(p.probabilities, e.move, 1) for e, p in scored) / count
    top3 = sum(top_k_credit(p.probabilities, e.move, 3) for e, p in scored) / count
    loss = sum(-math.log(max(p.probabilities.get(e.move, 0.0), MIN_PROBABILITY)) for e, p in scored) / count
    known = sum(p.known for _, p in scored) / count
    return Scores(count, top1, top3, loss, known)


def top_k_credit(probabilities: Mapping[str, float], move: str, k: int) -> float:
    """
    Return how much the move counts as among the k most likely, from 0 to 1. Moves with the same
    probability share their places: if 4 moves tie for the last 2 places, each gets 0.5.

    >>> top_k_credit({"e4": 0.5, "d4": 0.3, "c4": 0.2}, "d4", 1)
    0.0
    >>> top_k_credit({"e4": 0.5, "d4": 0.3, "c4": 0.2}, "d4", 3)
    1.0
    >>> top_k_credit({"e4": 0.25, "d4": 0.25, "c4": 0.25, "Nf3": 0.25}, "c4", 1)
    0.25
    """
    if move not in probabilities:
        return 0.0
    p = probabilities[move]
    above = sum(1 for other in probabilities.values() if other > p)
    tied = sum(1 for other in probabilities.values() if other == p)
    places = k - above
    if places <= 0:
        return 0.0
    return min(places, tied) / tied
