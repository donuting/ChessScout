"""
The players predictors are tested on, and their games.

Players are picked at random from a sample of Lichess games, the same number from each rating
band, so results can be compared across levels of play. Bots are left out: they don't play like
people, and a scout is for people. The list is saved, so every predictor is tested on the same
players.
"""
from __future__ import annotations

import csv
import itertools
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterable, Iterator, Mapping, Optional, Sequence

from chessscout.domain.errors import GameSourceError
from chessscout.domain.game import Game
from chessscout.ingest.lichess import (DEFAULT_CACHE_DIR, DEFAULT_MAX_GAMES, OVER_THE_BOARD, fetch_games_by_id,
                                      fetch_user_games)
from chessscout.ingest.pgn import read_pgn_headers
from chessscout.models.base import MoveCounts, Predictor
from chessscout.models.baselines import HistoryPredictor, PopularityPredictor, UniformPredictor, count_history
from chessscout.services.evaluation import MAX_PLIES, Example, Split, player_examples, time_split

# (lowest rating, first rating above the band, label). None leaves that end open.
RATING_BANDS: tuple[tuple[Optional[int], Optional[int], str], ...] = (
    (None, 1200, "under 1200"),
    (1200, 1600, "1200-1599"),
    (1600, 2000, "1600-1999"),
    (2000, 2400, "2000-2399"),
    (2400, None, "2400+"),
)

# Standard chess at every speed except correspondence. Variants aren't asked for.
SPEEDS = OVER_THE_BOARD

BOT_TITLE = "BOT"


@dataclass(frozen=True)
class PlayerPick:
    name: str
    band: str
    rating: int  # their median rating in the sample
    games: int  # how many of their games the sample had


def rating_band(rating: int) -> str:
    """
    Return the label of the band a rating falls in.

    >>> rating_band(1199), rating_band(1200), rating_band(2400)
    ('under 1200', '1200-1599', '2400+')
    """
    for low, high, label in RATING_BANDS:
        if (low is None or rating >= low) and (high is None or rating < high):
            return label
    raise ValueError(rating)  # the bands cover every rating


def read_sample(paths: Sequence[str], max_games: Optional[int] = None, allow_truncated: bool = False) -> Iterator[Game]:
    """Yield the games in PGN files without their moves, which picking players doesn't need."""
    games = read_pgn_headers(paths, allow_truncated=allow_truncated)
    return itertools.islice(games, max_games)


def pick_players(games: Iterable[Game], per_band: int = 10, min_games: int = 5, seed: int = 0) -> list[PlayerPick]:
    """
    Return up to per_band players from each rating band, picked at random among the players with
    at least min_games games in games. The same games and seed always give the same players.

    A player's band comes from their median rating in these games. Anyone who played as a bot
    in any of them is left out, as are players without a name or rating.
    """
    names: dict[str, str] = {}
    ratings: dict[str, list[int]] = defaultdict(list)
    bots: set[str] = set()
    for game in games:
        for name, rating, title in ((game.white, game.white_rating, game.white_title),
                                    (game.black, game.black_rating, game.black_title)):
            if name is None:
                continue
            key = name.lower()
            names.setdefault(key, name)
            if title == BOT_TITLE:
                bots.add(key)
            if rating is not None:
                ratings[key].append(rating)

    candidates: dict[str, list[PlayerPick]] = defaultdict(list)
    for key in sorted(ratings):
        if key in bots or len(ratings[key]) < min_games:
            continue
        median = int(statistics.median(ratings[key]))
        band = rating_band(median)
        candidates[band].append(PlayerPick(names[key], band, median, len(ratings[key])))

    rng = random.Random(seed)
    picks = []
    for _, _, label in RATING_BANDS:
        pool = candidates[label]
        chosen = rng.sample(pool, min(per_band, len(pool)))
        picks.extend(sorted(chosen, key=lambda pick: pick.name.lower()))
    return picks


_COLUMNS = ("name", "band", "rating", "games")


def write_players(path: str, picks: Iterable[PlayerPick]) -> None:
    """Save the picked players as a CSV file."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_COLUMNS)
        for pick in picks:
            writer.writerow((pick.name, pick.band, pick.rating, pick.games))


def read_players(path: str) -> list[PlayerPick]:
    """Return the players saved by write_players."""
    with open(path, encoding="utf-8", newline="") as f:
        return [PlayerPick(row["name"], row["band"], int(row["rating"]), int(row["games"]))
                for row in csv.DictReader(f)]


@dataclass(frozen=True)
class Fetched:
    games: dict[str, list[Game]]  # by player name, newest first
    failed: dict[str, str]  # player name -> why their games couldn't be fetched


def fetch_players_games(picks: Iterable[PlayerPick], max_games: int = DEFAULT_MAX_GAMES,
                        cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
                        on_player: Optional[Callable[[PlayerPick, int], None]] = None,
                        fetch: Callable[..., list[Game]] = fetch_user_games, update: bool = True) -> Fetched:
    """
    Return each player's most recent standard games (up to max_games), from Lichess or the cache.
    A player whose games can't be fetched, e.g. a closed account, is reported in failed rather
    than stopping the rest. on_player is called with each player and how many games they have.
    update=False uses the games already saved for a player, without asking for new ones.
    """
    games: dict[str, list[Game]] = {}
    failed: dict[str, str] = {}
    for pick in picks:
        try:
            games[pick.name] = fetch(pick.name, max_games, SPEEDS, cache_dir=cache_dir, update=update)
        except (GameSourceError, ValueError) as error:
            failed[pick.name] = str(error)
            continue
        if on_player is not None:
            on_player(pick, len(games[pick.name]))
    return Fetched(games, failed)


_GAME_COLUMNS = ("player", "game_id", "played_at")


def write_pinned_games(path: str, games: Mapping[str, Iterable[Game]]) -> None:
    """
    Save which games each player was tested on, by Lichess id, so the same games can be
    downloaded again later however much the players have played since.
    """
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_GAME_COLUMNS)
        for player, player_games in games.items():
            for game in player_games:
                if game.game_id is None:
                    raise ValueError(f"A game of {player} has no Lichess id, so it can't be pinned")
                writer.writerow((player, game.game_id, game.played_at.isoformat() if game.played_at else ""))


def read_pinned_games(path: str) -> dict[str, list[str]]:
    """Return the game ids saved by write_pinned_games, by player."""
    pinned: dict[str, list[str]] = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pinned[row["player"]].append(row["game_id"])
    return dict(pinned)


def load_pinned_games(pinned: Mapping[str, Sequence[str]], cache_dir: Optional[str] = DEFAULT_CACHE_DIR,
                      fetch: Callable[..., list[Game]] = fetch_games_by_id) -> dict[str, list[Game]]:
    """
    Return each player's pinned games, downloading them by id (or reading a saved download).
    Games Lichess no longer has are left out.
    """
    found = {game.game_id: game for game in fetch([i for ids in pinned.values() for i in ids], cache_dir=cache_dir)}
    return {player: [found[i] for i in ids if i in found] for player, ids in pinned.items()}


@dataclass(frozen=True)
class PlayerData:
    """One player's games split by date, and the moves to predict from each part."""
    pick: PlayerPick
    split: Split
    validation: list[Example]
    test: list[Example]


def after_population(players: Iterable[PlayerData], population_end: Optional[datetime]) -> tuple[list[PlayerData], list[PlayerData]]:
    """
    Return the players whose validation and test games all started after population_end, and
    the rest. Population counts may only come from before a player's validation games, so for
    the rest a popularity predictor would have no data, and would only be guessing.
    """
    kept, dropped = [], []
    for data in players:
        start = data.split.test_start
        ok = start is not None and (population_end is None or start > population_end)
        (kept if ok else dropped).append(data)
    return kept, dropped


def player_data(pick: PlayerPick, games: Iterable[Game], max_plies: int = MAX_PLIES,
                validation: float = 0.15, test: float = 0.15) -> PlayerData:
    """Return the player's games split by date, with the moves they chose in the validation and test games."""
    split = time_split(games, validation, test)
    return PlayerData(pick, split, player_examples(split.validation, pick.name, max_plies),
                      player_examples(split.test, pick.name, max_plies))


def earlier_games(data: PlayerData, for_test: bool = False) -> list[Game]:
    """
    Return the player's games from before the ones being predicted, oldest first: the training
    games when predicting validation moves, and the training and validation games when
    predicting test moves.
    """
    return data.split.train + (data.split.validation if for_test else [])


def player_history(data: PlayerData, for_test: bool = False, max_plies: int = MAX_PLIES,
                   games: Optional[int] = None) -> dict[int, Counter[str]]:
    """
    Return the player's own move counts by position, from only the games before the ones being
    predicted (see earlier_games). games keeps only the most recent that many of them, as if the
    player had played no more; None keeps all.
    """
    return count_history((example.situation.board, example.move)
                         for example in player_examples(recent_earlier_games(data, for_test, games), data.pick.name,
                                                        max_plies))


def recent_earlier_games(data: PlayerData, for_test: bool = False, games: Optional[int] = None) -> list[Game]:
    """Return the most recent that many of the player's earlier games (see earlier_games), oldest first; None for all."""
    earlier = earlier_games(data, for_test)
    if games is None:
        return earlier
    return earlier[-games:] if games > 0 else []


# Settings tuned on the validation moves of the 45 test players (see docs/architecture.md).
RATING_BAND = 200
RATING_STRENGTH = 3.0  # how many games' worth the everyone-counts weigh against a rating band's
HISTORY_STRENGTH = 0.5  # how many games' worth the rating band's counts weigh against the player's own
NETWORK_STRENGTH = 0.5  # how many games' worth the network's prediction weighs against the player's own


def popularity_predictors(counts: MoveCounts, data: PlayerData) -> tuple[PopularityPredictor, PopularityPredictor]:
    """
    Return popularity over everyone, and over players of a similar rating leaning on it, both
    counting only games from before the player's validation games.
    """
    cutoff = data.split.test_start
    everyone = PopularityPredictor(counts, cutoff, name="popularity")
    similar = PopularityPredictor(counts, cutoff, rating_band=RATING_BAND, prior=everyone, strength=RATING_STRENGTH,
                                  name="popularity, similar rating")
    return everyone, similar


def baseline_predictors(counts: MoveCounts, data: PlayerData, for_test: bool = False,
                        network: Optional[Predictor] = None,
                        network_strength: float = NETWORK_STRENGTH) -> list[Predictor]:
    """
    Return the baselines for one player, each learning only from what came before the games
    being predicted, from simplest to most personal.

    With a network (a move-prediction network trained on games before the population sample
    ended), it is scored too, alone and as the prior the player's history leans on in place of
    popularity.
    """
    everyone, similar = popularity_predictors(counts, data)
    history = player_history(data, for_test)
    predictors: list[Predictor] = [
        UniformPredictor(), everyone, similar, HistoryPredictor(history, name="player history alone"),
        HistoryPredictor(history, prior=similar, strength=HISTORY_STRENGTH, name="player history + popularity")]
    if network is not None:
        predictors += [network, HistoryPredictor(history, prior=network, strength=network_strength,
                                                 name="player history + network")]
    return predictors
