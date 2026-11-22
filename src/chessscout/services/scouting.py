"""
A scouting report on one Lichess player: what they are likely to play in the opening, and where
they do badly.

For each colour, the report is a tree of their openings. At the player's turn, it gives the
moves they are most likely to play, with the probability a predictor gives each (by default,
their history leaning on the network fine-tuned on their games, chosen in Phase 4). At the
opponent's turn, it follows the replies they actually faced in their games, so every position
in the tree is one they have reached. Lines are followed by move order: two move orders that
reach the same position are separate branches.

Where they do badly: at each move, the player's score in the games that went that way is
compared with what the ratings predicted (the Elo expectation, from both players' ratings at
the time). A 95% range on the difference tells luck from a real weakness, roughly: a line is a
weak spot if it has enough games and the whole range is below zero. With dozens of lines
checked, about one in twenty such ranges is off by chance alone, so a weak spot is a lead to
check, not a verdict.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

import chess

from chessscout.domain.game import Game, Result
from chessscout.models.base import Context, Predictor, Situation
from chessscout.services.evaluation_players import SPEEDS

# The network trained in Phase 3 on 12.1M positions (data/nets/net_32x4_full.pt), shipped with the
# package so a fresh install or a container can scout without the training data.
BUNDLED_NETWORK = str(Path(__file__).parent.parent / "resources" / "nets" / "net_32x4_full.pt")

# Every speed but correspondence, as in the evaluation the predictor was chosen by.
DEFAULT_SPEEDS = SPEEDS

# The fewest games a 95% range is given for. With fewer, the range from the games' spread is unreliable.
RANGE_GAMES = 10

COLOURS = {"white": chess.WHITE, "black": chess.BLACK}


@dataclass(frozen=True)
class ReportSettings:
    """
    - max_plies: how deep the tree goes, in plies (half-moves)
    - player_moves: at most this many of the player's moves at each turn, if each has at least
      min_probability
    - opponent_moves: at most this many replies at each turn, each faced in at least min_games
    - min_games: a branch is followed only while at least this many games went that way
    - spot_games: a line needs at least this many games to be called a weak or strong spot
    - spots: at most this many weak and strong spots per colour
    """
    max_plies: int = 10
    player_moves: int = 3
    min_probability: float = 0.05
    opponent_moves: int = 4
    min_games: int = 3
    spot_games: int = 10
    spots: int = 5


@dataclass(frozen=True)
class Performance:
    """
    The player's score in some games, against what the ratings predicted: score and expected
    are averages of points per game (1 a win, 0.5 a draw). difference is score - expected, with
    a 95% range (low, high) from the spread of the games. With fewer than RANGE_GAMES games, the
    range would mean little, so it is None.
    """
    games: int
    score: float
    expected: float
    difference: float
    low: Optional[float]
    high: Optional[float]


@dataclass(frozen=True)
class ReportNode:
    """
    One move in the tree.

    - by_player: whether the player made it, or their opponent
    - probability: for the player's moves, how likely they are to play it; for the opponent's,
      the share of the player's games where the opponent played it
    - games: how many of the player's games went this way
    - opening: the name of the opening reached, if it has one by then
    - uci: the move as from and to squares (e.g. "e2e4"), and fen: the position after it, so a
      page can draw them without knowing the rules of chess
    """
    move: str
    ply: int
    by_player: bool
    probability: float
    games: int
    performance: Optional[Performance]
    opening: Optional[str]
    children: tuple[ReportNode, ...] = ()
    uci: str = ""
    fen: str = ""


@dataclass(frozen=True)
class Spot:
    """A line where the player does clearly worse (or better) than their ratings predict."""
    line: tuple[str, ...]
    opening: Optional[str]
    performance: Performance


@dataclass(frozen=True)
class ColourReport:
    colour: str  # "white" or "black"
    games: int
    rating: Optional[int]  # in their most recent game with this colour
    performance: Optional[Performance]
    moves: tuple[ReportNode, ...]  # the first moves of the tree
    weak_spots: tuple[Spot, ...]
    strong_spots: tuple[Spot, ...]


@dataclass(frozen=True)
class ScoutingReport:
    username: str
    games: int
    speeds: Optional[str]  # e.g. "blitz,rapid"; None for every speed
    predictor: str
    white: ColourReport
    black: ColourReport
    seconds: Mapping[str, float] = field(default_factory=dict)  # how long each stage took


def expected_score(rating: int, opponent: int) -> float:
    """
    The Elo expectation: the points per game a player of rating is expected to score against
    opponent.

    >>> expected_score(1500, 1500)
    0.5
    >>> round(expected_score(1700, 1500), 2)
    0.76
    """
    return 1 / (1 + 10 ** ((opponent - rating) / 400))


def performance(games: Sequence[Game], colour: chess.Color) -> Optional[Performance]:
    """
    Return how the player with colour scored in games, against the Elo expectation. Games
    without a result or both ratings are left out; None if none are left.

    >>> wins = [Game(result=Result.WHITE, white_rating=1500, black_rating=1500)] * 3
    >>> p = performance(wins + [Game(result=Result.BLACK, white_rating=1500, black_rating=1500)], chess.WHITE)
    >>> p.games, p.score, p.expected, p.difference, p.low
    (4, 0.75, 0.5, 0.25, None)
    """
    differences, scores, expectations = [], [], []
    for game in games:
        if game.result is None or game.white_rating is None or game.black_rating is None:
            continue
        own, other = ((game.white_rating, game.black_rating) if colour == chess.WHITE
                      else (game.black_rating, game.white_rating))
        if game.result == Result.DRAW:
            points = 0.5
        else:
            points = 1.0 if (game.result == Result.WHITE) == (colour == chess.WHITE) else 0.0
        expected = expected_score(own, other)
        scores.append(points)
        expectations.append(expected)
        differences.append(points - expected)
    count = len(differences)
    if not count:
        return None
    mean = sum(differences) / count
    low = high = None
    if count >= RANGE_GAMES:
        spread = math.sqrt(sum((d - mean) ** 2 for d in differences) / (count - 1))
        margin = 1.96 * spread / math.sqrt(count)
        low, high = mean - margin, mean + margin
    return Performance(count, sum(scores) / count, sum(expectations) / count, mean, low, high)


def colour_of(game: Game, username: str) -> Optional[chess.Color]:
    """Return the colour username played in game, ignoring case, or None if they didn't play it."""
    wanted = username.lower()
    if (game.white or "").lower() == wanted:
        return chess.WHITE
    if (game.black or "").lower() == wanted:
        return chess.BLACK
    return None


def build_report(username: str, games: Sequence[Game], predictor: Predictor,
                 settings: ReportSettings = ReportSettings(), speeds: Optional[str] = None,
                 openings: Optional[Mapping[tuple[str, ...], str]] = None) -> ScoutingReport:
    """
    Return the scouting report on username from their games, with predictor giving the moves
    they are likely to play. openings names lines by their moves.
    """
    reports = {name: _colour_report(username, [g for g in games if colour_of(g, username) == colour], colour,
                                    predictor, settings, openings or {})
               for name, colour in COLOURS.items()}
    return ScoutingReport(username, sum(report.games for report in reports.values()), speeds, predictor.name,
                          reports["white"], reports["black"])


def _colour_report(username: str, games: list[Game], colour: chess.Color, predictor: Predictor,
                   settings: ReportSettings, openings: Mapping[tuple[str, ...], str]) -> ColourReport:
    games = sorted(games, key=lambda g: (g.played_at is None, g.played_at))
    ratings = [g.white_rating if colour == chess.WHITE else g.black_rating for g in games]
    rating = next((r for r in reversed(ratings) if r is not None), None)
    context = Context(player=username, rating=rating)

    def expand(board: chess.Board, line: tuple[str, ...], members: list[Game],
               opening: Optional[str]) -> tuple[ReportNode, ...]:
        ply = len(line)
        if ply >= settings.max_plies:
            return ()
        reaching = [g for g in members if len(g.moves) > ply]
        if board.turn == colour:
            prediction = predictor.predict(Situation(board.copy(stack=False), context))
            ranked = sorted(prediction.probabilities.items(), key=lambda item: (-item[1], item[0]))
            choices = [(move, p) for move, p in ranked[:settings.player_moves] if p >= settings.min_probability]
        else:
            counts = Counter(g.moves[ply] for g in reaching)
            total = sum(counts.values())
            choices = [(move, n / total) for move, n in counts.most_common(settings.opponent_moves)
                       if n >= settings.min_games]
        nodes = []
        for move, probability in choices:
            after = board.copy(stack=False)
            try:
                played = after.push_san(move)
            except ValueError:
                continue
            went = [g for g in reaching if g.moves[ply] == move]
            longer = line + (move,)
            name = openings.get(longer, opening)
            children = expand(after, longer, went, name) if len(went) >= settings.min_games else ()
            nodes.append(ReportNode(move, ply, board.turn == colour, probability, len(went),
                                    performance(went, colour), name, children, played.uci(), after.fen()))
        return tuple(nodes)

    moves = expand(chess.Board(), (), games, None)
    weak, strong = _spots(moves, settings)
    return ColourReport("white" if colour == chess.WHITE else "black", len(games), rating,
                        performance(games, colour), moves, weak, strong)


def _spots(moves: Sequence[ReportNode], settings: ReportSettings) -> tuple[tuple[Spot, ...], tuple[Spot, ...]]:
    """
    Return the lines where the player clearly does worse, and better, than predicted: the whole
    95% range below (or above) zero, with at least spot_games games. Worst (or best) first. A
    line that overlaps one already listed (inside it, or containing it) is left out, so each
    spot is a separate finding.
    """
    found: list[Spot] = []

    def walk(nodes: Sequence[ReportNode], line: tuple[str, ...]) -> None:
        for node in nodes:
            longer = line + (node.move,)
            p = node.performance
            if p is not None and p.games >= settings.spot_games and p.low is not None:
                found.append(Spot(longer, node.opening, p))
            walk(node.children, longer)

    walk(moves, ())

    def pick(clear: Callable[[Performance], bool], worst_first: bool) -> tuple[Spot, ...]:
        chosen: list[Spot] = []
        for spot in sorted((s for s in found if clear(s.performance)),
                           key=lambda s: s.performance.difference, reverse=not worst_first):
            if any(spot.line[:len(c.line)] == c.line or c.line[:len(spot.line)] == spot.line for c in chosen):
                continue
            chosen.append(spot)
            if len(chosen) == settings.spots:
                break
        return tuple(chosen)

    return (pick(lambda p: p.high is not None and p.high < 0, True),
            pick(lambda p: p.low is not None and p.low > 0, False))


def scout(username: str, network_path: str, max_games: int = 500, speeds: Optional[str] = DEFAULT_SPEEDS,
          settings: ReportSettings = ReportSettings(),
          on_stage: Optional[Callable[[str], None]] = None) -> ScoutingReport:
    """
    Download username's most recent games from Lichess, fine-tune the network saved at
    network_path on them, and return the scouting report, with how long each stage took.
    on_stage is told each stage as it starts. Needs PyTorch.
    """
    # Imported here, so the report itself can be built and tested without PyTorch.
    from chessscout.services import fine_tuning
    from chessscout.services.explorer import opening_names
    from chessscout.services.games import download_user_games

    seconds: dict[str, float] = {}

    def stage(name: str) -> float:
        if on_stage is not None:
            on_stage(name)
        return time.perf_counter()

    start = stage("download")
    games = download_user_games(username, max_games, speeds)
    seconds["download"] = time.perf_counter() - start
    start = stage("fine-tune")
    predictor = fine_tuning.personalised_predictor(fine_tuning.load_network(network_path), games, username)
    seconds["fine-tune"] = time.perf_counter() - start
    start = stage("report")
    report = build_report(username, games, predictor, settings, speeds, opening_names(settings.max_plies))
    seconds["report"] = time.perf_counter() - start
    return ScoutingReport(report.username, report.games, report.speeds, report.predictor, report.white, report.black,
                          seconds)


__all__ = ["BUNDLED_NETWORK", "DEFAULT_SPEEDS", "ColourReport", "Performance", "ReportNode", "ReportSettings", "ScoutingReport", "Spot", "build_report",
           "colour_of", "expected_score", "performance", "RANGE_GAMES", "scout"]
