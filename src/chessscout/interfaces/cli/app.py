"""
The command-line app.

With no arguments, it asks where the games come from, stores them as a moves table, and hands
over to the Traverser. `chessscout build-table` builds the moves table from .pgn or .pgn.zst files.
"""
import argparse
import dataclasses
import io
import json
import os
import sys
import tempfile
from datetime import datetime
from typing import Callable, Optional, Sequence, Union

from chessscout.domain.errors import GameSourceError
from chessscout.domain.game import Game
from chessscout.interfaces.cli.shell import Traverser
from chessscout.interfaces.cli.views import (format_calibration_table, format_curve_table, format_interval,
                                             format_scores_table, format_scouting_report)
from chessscout.services import evaluation_players, evaluation_report, training_data
from chessscout.services.evaluation import open_population
from chessscout.services import games as game_service
from chessscout.services import learning_curve as curve_service
from chessscout.services import scouting
from chessscout.services.explorer import has_table, open_explorer, opening_names
from chessscout.services.table_builder import DEFAULT_MAX_PLIES, TableExistsError, build_moves_table

MIN_PLIES = 1
MAX_PLIES = DEFAULT_MAX_PLIES  # tables are built this deep, so there is nothing to see further

# Where the commands look for their data, unless told otherwise.
MOVES_TABLE = "data/moves"
POPULATION = "data/moves_2026-09-01"  # the September 2026 population sample, as a moves table
TRAINING_DATA = "data/training_2026-09-01"  # its training examples
PLAYERS = "evaluation/players.csv"

# What loading a saved network can fail with: a missing file, a damaged one, or one of another shape.
NETWORK_ERRORS = (OSError, RuntimeError, KeyError)

# The two metrics a difference between predictors is shown with, and whether each is a share.
COMPARED = (("top1", "top-1", True), ("log_loss", "log loss", False))

ENGINE_HELP = ("A UCI chess engine, such as Stockfish, to evaluate each game's position after the opening "
               "(default: the STOCKFISH environment variable, or stockfish on the PATH)")


def start() -> None:
    """
    Welcome the user to the chess opening explorer.
    """
    print("\n=== Welcome to the Chess Opening Explorer ===")
    print(
        "You can navigate through chess openings, view statistics, "
        "and explore moves under different time controls.\n")
    print("Type 'help' to view a list of available commands.\n")
    print("Starting Traverser...\n")


def load_openings(plies: int) -> dict[tuple[str, ...], str]:
    """Return the bundled opening names. Without them the app still works, just with no names."""
    try:
        return opening_names(plies)
    except FileNotFoundError:
        print("Opening names are not available, so positions won't be named.")
        return {}


def select_source() -> Union[list[Game], str]:
    """
    Ask where the games come from. Return the games loaded, or the folder of a moves table.

    If loading fails (bad id, no network, missing file...), say why and ask again.
    """
    while True:
        print("Select games to load:")
        print("1. Your own .pgn file(s)")
        print("2. Lichess tournament(s), downloaded by id or URL")
        print("3. A Lichess user's recent games, downloaded")
        print("4. A moves table made with 'chessscout build-table'")
        choice = input("Enter your choice (1-4): ").strip()

        try:
            if choice == "1":
                return load_pgn_files()
            if choice == "2":
                return load_lichess_tournaments()
            if choice == "3":
                return load_lichess_user()
            if choice == "4":
                return choose_table()
            print("Invalid choice.\n")
        except (ValueError, GameSourceError, OSError) as error:
            print(f"Could not load games: {error}\n")


def load_pgn_files() -> list[Game]:
    """Ask for paths to .pgn files, and read them all."""
    raw = input("Paths to .pgn files, separated by commas: ")
    paths = [part.strip().strip('"') for part in raw.split(",") if part.strip()]
    if not paths:
        raise ValueError("no files given")
    return game_service.load_pgn_files(paths)


def choose_table() -> str:
    """Ask for the folder of a moves table, and check it has one."""
    folder = input(f"Folder of the moves table (default {MOVES_TABLE}): ").strip().strip('"') or MOVES_TABLE
    if not has_table(folder):
        raise ValueError(f"no moves table in {folder}")
    return folder


def load_lichess_tournaments() -> list[Game]:
    """Ask for tournament ids or URLs, and download them all."""
    raw = input("Tournament ids or URLs, separated by commas: ")
    ids = [part for part in raw.replace(",", " ").split() if part]
    if not ids:
        raise ValueError("no tournaments given")
    games: list[Game] = []
    for tournament in ids:
        print(f"Downloading {tournament}...")
        games.extend(game_service.download_tournament(tournament))
    return games


def load_lichess_user() -> list[Game]:
    """Ask for a username (and how many games / which speeds), and download their games."""
    username = input("Lichess username: ").strip()
    count = input(f"How many recent games (default {game_service.DEFAULT_MAX_GAMES}): ").strip()
    speeds = input("Only these speeds, e.g. blitz or bullet,blitz (blank = all): ").strip()
    print(f"Downloading games of {username}...")
    return game_service.download_user_games(username, int(count) if count else game_service.DEFAULT_MAX_GAMES,
                                            speeds or None)


def choose_tournaments(games: list[Game]) -> list[Game]:
    """
    If the games come from several tournaments, let the user restrict them to some of them.
    Return the (possibly filtered) games.
    """
    tournaments = game_service.count_by_tournament(games)
    if len(tournaments) < 2:
        return games
    print("\nTournaments in these games:")
    for name, count in tournaments.items():
        print(f"  {name}: {count} games")
    raw = input("Only use these tournament ids (comma-separated, blank = all): ")
    wanted = [part for part in raw.replace(",", " ").split() if part]
    if not wanted:
        return games
    filtered = game_service.filter_games(games, tournaments=wanted)
    if not filtered:
        print("No games in those tournaments. Using all games.")
        return games
    return filtered


def max_moves() -> int:
    """
    Return max moves (plies) the user wants to use, from MIN_PLIES to MAX_PLIES
    """
    choice = None
    while choice is None or not MIN_PLIES <= choice <= MAX_PLIES:
        try:
            choice = int(input(f"Enter maximum number of opening moves from {MIN_PLIES}-{MAX_PLIES}: "))
            if not MIN_PLIES <= choice <= MAX_PLIES:
                print(f"Please enter a number between {MIN_PLIES} and {MAX_PLIES}.")
        except ValueError:
            print(f"Please enter a number between {MIN_PLIES} and {MAX_PLIES}.")
            choice = None
    return choice


def run() -> None:
    """Load everything, store the games, and hand over to the user."""
    start()
    plies = max_moves()
    print("Loading openings...")
    openings_database = load_openings(plies)
    print("Finished loading openings")
    source = select_source()
    if isinstance(source, str):
        explore(source, plies, openings_database)
        return
    games = choose_tournaments(source)
    if not games:
        print("No games were loaded, so there is nothing to explore.")
        return
    print(f"Loaded {len(games)} games.")
    with tempfile.TemporaryDirectory(prefix="chessscout-", ignore_cleanup_errors=True) as folder:
        print("Storing games...")
        game_service.store_games(games, folder, plies)
        print("Finished storing games.")
        explore(folder, plies, openings_database)


def explore(folder: str, plies: int, openings: dict[tuple[str, ...], str]) -> None:
    """Explore the moves table in folder until the user leaves."""
    with open_explorer(folder, plies, openings) as explorer:
        traverser = Traverser(explorer, explorer.most_common_time_control())
        traverser.output_help()
        traverser.interactive()


def _add_scoring_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments evaluate and learning-curve share: whose games to score, and against what."""
    parser.add_argument("--players", default=PLAYERS, help="The players (default: %(default)s)")
    parser.add_argument("--games", default="evaluation/games.csv",
                        help="Which of their games to use, by id (default: evaluation/games.csv). "
                             "If missing, their recent games are downloaded and saved here.")
    parser.add_argument("--population", default=POPULATION,
                        help="The moves table popularity counts from (default: %(default)s)")
    parser.add_argument("--cache", default=game_service.DEFAULT_CACHE_DIR,
                        help="Where downloads are saved (default: %(default)s)")
    parser.add_argument("--validation", action="store_true",
                        help="Score the validation moves instead of the test moves, e.g. while tuning")
    parser.add_argument("--network", help="Also score a network saved by train, alone and behind player history "
                                          "(needs PyTorch)")
    parser.add_argument("--network-strength", type=float, default=evaluation_players.NETWORK_STRENGTH,
                        help="How many games' worth the network weighs against a player's own history "
                             f"(default: {evaluation_players.NETWORK_STRENGTH})")


def _positive_int(text: str) -> int:
    """An argparse type: a whole number from 1."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number from 1, not {text!r}")
    return value


def _add_scouting_arguments(parser: argparse.ArgumentParser, whose: str) -> None:
    """Add the arguments scout and serve share: the network, how many games, and the engine."""
    parser.add_argument("--network", default=scouting.BUNDLED_NETWORK,
                        help=f"The network to fine-tune on {whose} games (default: the one shipped with ChessScout)")
    parser.add_argument("--max-games", type=_positive_int, default=scouting.DEFAULT_MAX_GAMES,
                        help=f"How many of {whose} most recent games to use (default: %(default)s)")
    parser.add_argument("--engine", help=ENGINE_HELP)
    parser.add_argument("--no-engine", action="store_true", help="Don't evaluate positions, even with an engine")


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Return the command-line arguments. With no command, the explorer runs interactively."""
    parser = argparse.ArgumentParser(prog="chessscout", description="Explore how chess openings are played.")
    commands = parser.add_subparsers(dest="command")
    build = commands.add_parser("build-table", help="Build the moves table from .pgn or .pgn.zst files.")
    build.set_defaults(run=build_table)
    build.add_argument("paths", nargs="+", help="The game files to read")
    build.add_argument("--out", default=MOVES_TABLE, help="The table's folder (default: %(default)s)")
    build.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES,
                       help=f"How far to follow each game (default: {DEFAULT_MAX_PLIES})")
    build.add_argument("--max-games", type=int, help="Stop after this many games")
    build.add_argument("--workers", type=int, default=1, help="Processes to parse with (default: 1)")
    build.add_argument("--append", action="store_true", help="Add to an existing table")
    build.add_argument("--allow-truncated", action="store_true",
                       help="Accept a compressed file that ends in the middle, such as a partial download")
    build.add_argument("--no-compact", action="store_true",
                       help="Skip merging each month into one sorted file (faster to build, slower to query)")
    pick = commands.add_parser("pick-players", help="Pick the players predictors are tested on, from a sample of games.")
    pick.set_defaults(run=pick_players)
    pick.add_argument("paths", nargs="+", help="The game files to pick from (.pgn or .pgn.zst)")
    pick.add_argument("--out", default=PLAYERS, help="Where to save them (default: %(default)s)")
    pick.add_argument("--per-band", type=int, default=10, help="Players per rating band (default: 10)")
    pick.add_argument("--min-games", type=int, default=5, help="Games a player needs in the sample (default: 5)")
    pick.add_argument("--seed", type=int, default=0, help="Seed for the random pick (default: 0)")
    pick.add_argument("--max-games", type=int, help="Read at most this many games")
    pick.add_argument("--allow-truncated", action="store_true",
                      help="Accept a compressed file that ends in the middle, such as a partial download")
    run_eval = commands.add_parser("evaluate", help="Score the baseline predictors on the test players' games.")
    run_eval.set_defaults(run=evaluate)
    _add_scoring_arguments(run_eval)
    run_eval.add_argument("--out", default="evaluation/results.json", help="Where to save the results")
    curve = commands.add_parser("learning-curve",
                                help="Score the predictors that use a player's history, with it cut to each size.")
    curve.set_defaults(run=learning_curve)
    _add_scoring_arguments(curve)
    curve.add_argument("--sizes", default=",".join(curve_service.size_label(s) for s in curve_service.HISTORY_SIZES),
                       help="How many of each player's most recent games to keep, separated by commas; "
                            "'all' keeps every one (default: %(default)s)")
    curve.add_argument("--fine-tune", metavar="PASSES",
                       help="Also fine-tune the network on each player's kept games, for these numbers of passes "
                            "separated by commas, and score it alone and behind their history (needs --network)")
    curve.add_argument("--learning-rate", type=float, default=1e-4, help="For --fine-tune (default: 0.0001)")
    curve.add_argument("--layers", default="all", help="For --fine-tune: all or head (default: all)")
    curve.add_argument("--batch-size", type=int, default=64, help="For --fine-tune: moves per step (default: 64)")
    curve.add_argument("--tuned-strength", type=float, default=evaluation_players.NETWORK_STRENGTH,
                       help="For --fine-tune: how many games' worth the fine-tuned network weighs against a "
                            f"player's own history (default: {evaluation_players.NETWORK_STRENGTH})")
    curve.add_argument("--out", help="Where to save the results "
                                     "(default: evaluation/learning_curve_validation.json, or _test.json)")
    tune = commands.add_parser("fine-tune",
                               help="Fine-tune the network on each test player's earlier games, and score it.")
    _add_scoring_arguments(tune)
    tune.set_defaults(run=fine_tune, network=scouting.BUNDLED_NETWORK)
    tune.add_argument("--learning-rates", default="3e-5,1e-4,3e-4,1e-3",
                      help="Learning rates to try, separated by commas (default: %(default)s)")
    tune.add_argument("--passes", default="1,2,4",
                      help="Numbers of passes over the player's moves to try, separated by commas (default: %(default)s)")
    tune.add_argument("--layers", default="all",
                      help="Which weights may change: all, head, or both separated by a comma (default: %(default)s)")
    tune.add_argument("--batch-size", type=int, default=64, help="Moves per step (default: 64)")
    tune.add_argument("--strengths",
                      help="History strengths to try behind the fine-tuned network, separated by commas "
                           "(default: --network-strength only)")
    tune.add_argument("--out", help="Where to save the results "
                                    "(default: evaluation/fine_tune_validation.json, or _test.json)")
    maia = commands.add_parser("compare-maia",
                               help="Score Maia-2 beside the network and the fine-tuned network, and blends of them "
                                    "(needs the maia extra).")
    _add_scoring_arguments(maia)
    maia.set_defaults(run=compare_maia, network=scouting.BUNDLED_NETWORK)
    maia.add_argument("--span", choices=("opening", "late"), default="opening",
                      help="opening: plies 1-20, as the other evaluations; late: plies 11-60, skipping the first "
                           "10 as the Maia papers do (default: %(default)s)")
    maia.add_argument("--blends", default="",
                      help="Blends of Maia-2 and the fine-tuned network to score, as weight on Maia-2 and "
                           "geometric or linear, e.g. 0.5:geometric,0.25:linear (default: none)")
    maia.add_argument("--strengths", default=",".join(f"{s:g}" for s in (0.5, 1, 2)),
                      help="How many games' worth each prior weighs against a player's own history, separated by "
                           "commas (default: %(default)s)")
    maia.add_argument("--models", default="data/maia2_models",
                      help="Where Maia-2's weights are kept, downloaded the first time (default: %(default)s)")
    maia.add_argument("--out", help="Where to save the results (default: evaluation/maia2_<span>_<moves>.json)")
    scout_parser = commands.add_parser("scout", help="Scout a Lichess player: what they'll likely play, and where "
                                                     "they do badly (needs the ml extra).")
    scout_parser.set_defaults(run=scout)
    scout_parser.add_argument("username", help="Their Lichess username")
    _add_scouting_arguments(scout_parser, "their")
    scout_parser.add_argument("--speeds", default=scouting.DEFAULT_SPEEDS,
                              help="Only games at these speeds, separated by commas (default: %(default)s)")
    scout_parser.add_argument("--max-plies", type=int, default=scouting.ReportSettings.max_plies,
                              help="How deep the tree of moves goes, in half-moves (default: %(default)s)")
    scout_parser.add_argument("--out", help="Also save the report as JSON here")
    serve = commands.add_parser("serve", help="Run the scouting API (needs the ml and web extras).")
    serve.set_defaults(run=serve_api)
    _add_scouting_arguments(serve, "each player's")
    serve.add_argument("--host", default="127.0.0.1", help="The address to listen on (default: %(default)s)")
    serve.add_argument("--port", type=int, default=8000, help="The port to listen on (default: %(default)s)")
    export = commands.add_parser("export-training",
                                 help="Write training examples for a move-prediction network from a moves table.")
    export.set_defaults(run=export_training)
    export.add_argument("--population", default=POPULATION, help="The moves table to export (default: %(default)s)")
    export.add_argument("--out", default=TRAINING_DATA, help="The folder to write to (default: %(default)s)")
    export.add_argument("--validation-share", type=float, default=training_data.DEFAULT_VALIDATION_SHARE,
                        help=f"Share of games held back for validation (default: {training_data.DEFAULT_VALIDATION_SHARE})")
    export.add_argument("--max-games", type=int, help="Stop after this many games")
    fit = commands.add_parser("train", help="Train the neural move predictor on exported examples (needs the ml extra).")
    fit.set_defaults(run=train_net)
    fit.add_argument("--data", default=TRAINING_DATA, help="The exported examples (default: %(default)s)")
    fit.add_argument("--out", default="data/nets/net.pt", help="Where to save the network (default: data/nets/net.pt)")
    fit.add_argument("--channels", type=int, default=32, help="Channels per layer (default: 32)")
    fit.add_argument("--blocks", type=int, default=4, help="Residual blocks (default: 4)")
    fit.add_argument("--examples", type=int, default=2_000_000,
                     help="Training examples to use, drawn at random; 0 for all (default: 2,000,000)")
    fit.add_argument("--epochs", type=int, default=1, help="Passes over them (default: 1)")
    fit.add_argument("--batch-size", type=int, default=1024, help="Examples per batch (default: 1024)")
    fit.add_argument("--learning-rate", type=float, default=2e-3, help="Starting learning rate (default: 0.002)")
    fit.add_argument("--validation-examples", type=int, default=50_000,
                     help="Validation positions to check on (default: 50,000)")
    fit.add_argument("--validate-every", type=int, default=250, help="Check after this many batches (default: 250)")
    fit.add_argument("--seed", type=int, default=0, help="Seed for drawing examples and starting weights (default: 0)")
    return parser.parse_args(argv)


def train_net(args: argparse.Namespace) -> int:
    """Train a network as asked, reporting each check, and save it. Return the exit status."""
    try:
        # Imported here, so the rest of the app works without the machine-learning packages.
        from chessscout.services import training
    except ImportError:
        print("Training needs PyTorch: pip install -e \".[ml]\"", file=sys.stderr)
        return 1
    settings = training.TrainSettings(
        config=training.NetConfig(args.channels, args.blocks), examples=args.examples or None, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate, validation_examples=args.validation_examples,
        validate_every=args.validate_every, seed=args.seed)

    def show(c: "training.Check") -> None:
        stages = "  ".join(f"{label}: {top1:.1%}" for label, (_, top1) in c.by_stage.items())
        print(f"step {c.step:>6}  {c.examples_seen:>10,} seen  {c.minutes:6.1f} min  train loss {c.train_loss:.3f}  "
              f"validation: log loss {c.log_loss:.3f}, top-1 {c.top1:.1%}  ({stages})", flush=True)

    try:
        report = training.train(args.data, args.out, settings, show)
    except (OSError, ValueError) as error:
        print(f"Could not train: {error}", file=sys.stderr)
        return 1
    with open(os.path.splitext(args.out)[0] + ".json", "w", encoding="utf-8") as file:
        json.dump(report.as_dict(), file, indent=2)
    print(f"Trained a network of {report.weights:,} weights on {report.train_examples:,} examples "
          f"in {report.minutes:.1f} minutes. Saved to {args.out}.")
    return 0


def export_training(args: argparse.Namespace) -> int:
    """Export training examples as asked, and report on them. Return the exit status."""
    if not has_table(args.population):
        print(f"No moves table at {args.population}. Build one with 'chessscout build-table'.", file=sys.stderr)
        return 1
    try:
        report = training_data.export_training_data(args.population, args.out, args.validation_share,
                                                    max_games=args.max_games)
    except (training_data.ExportExistsError, ValueError, OSError) as error:
        print(f"Could not export: {error}", file=sys.stderr)
        return 1
    total = report.train_examples + report.validation_examples
    print(f"Wrote {total:,} examples from {report.games:,} games to {args.out} in {report.seconds:.0f}s: "
          f"{report.train_examples:,} for training, {report.validation_examples:,} for validation "
          f"(from {report.validation_games:,} games). {report.bytes / 1e6:.1f} MB on disk.")
    if report.skipped_moves:
        print(f"{report.skipped_moves:,} moves couldn't be replayed and were left out.")
    return 0


def pick_players(args: argparse.Namespace) -> int:
    """Pick the test players as asked, save them, and list them. Return the exit status."""
    try:
        sample = evaluation_players.read_sample(args.paths, args.max_games, args.allow_truncated)
        picks = evaluation_players.pick_players(sample, args.per_band, args.min_games, args.seed)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        evaluation_players.write_players(args.out, picks)
    except (GameSourceError, OSError) as error:
        print(f"Could not pick players: {error}", file=sys.stderr)
        return 1
    for band in dict.fromkeys(pick.band for pick in picks):
        names = [pick.name for pick in picks if pick.band == band]
        print(f"{band:<12} {len(names):>3}  {', '.join(names)}")
    print(f"Saved {len(picks)} players to {args.out}.")
    return 0


def build_table(args: argparse.Namespace) -> int:
    """Build the moves table as asked, and report on it. Return the exit status."""
    try:
        report = build_moves_table(args.paths, args.out, args.max_plies, args.max_games, args.workers,
                                   args.append, args.allow_truncated, not args.no_compact)
    except (TableExistsError, GameSourceError, OSError) as error:
        print(f"Could not build the table: {error}", file=sys.stderr)
        return 1
    rate = report.games / report.seconds if report.seconds else 0.0
    print(f"Wrote {report.rows:,} rows from {report.games:,} games to {args.out} "
          f"in {report.seconds:.1f}s ({rate:,.0f} games/s).")
    if report.cache_hit_rate is not None:
        print(f"Position cache hit rate: {report.cache_hit_rate:.1%}")
    return 0


class _CommandError(Exception):
    """A command can't go on; the message says why."""


def _require_table(path: str) -> None:
    """Raise _CommandError if there is no moves table at path."""
    if not has_table(path):
        raise _CommandError(f"No moves table in {path}. See evaluation/README.md to build it.")


def _compare(results: Sequence[evaluation_report.PlayerResult], better: str, base: str,
             title: str) -> dict[str, dict[str, float]]:
    """Print how much better did than base, on each metric of COMPARED, under title. Return it as plain data."""
    print()
    print(f"{title}:")
    compared = {}
    for metric, label, percent in COMPARED:
        interval = evaluation_report.difference(results, better, base, metric)
        print("  " + format_interval(label, interval.value, interval.low, interval.high, percent=percent))
        compared[metric] = vars(interval)
    return compared


def _load_network(path: Optional[str]):
    """Return the network saved at path as a predictor, or None if no path is given."""
    if not path:
        return None
    try:
        from chessscout.services.training import load_predictor
    except ImportError:
        raise _CommandError('Scoring a network needs PyTorch: pip install -e ".[ml]"') from None
    try:
        return load_predictor(path)
    except NETWORK_ERRORS as error:
        raise _CommandError(f"Could not load the network: {error}") from None


def _players_data(args: argparse.Namespace) -> list[evaluation_players.PlayerData]:
    """Return the test players' games split by date, loading the pinned games or downloading and pinning them."""
    try:
        picks = evaluation_players.read_players(args.players)
        if os.path.exists(args.games):
            print(f"Loading the games pinned in {args.games}...")
            games = evaluation_players.load_pinned_games(evaluation_players.read_pinned_games(args.games), args.cache)
        else:
            print(f"Downloading the players' recent games, and pinning them in {args.games}...")
            fetched = evaluation_players.fetch_players_games(
                picks, cache_dir=args.cache, on_player=lambda pick, n: print(f"  {pick.name}: {n} games"))
            for name, reason in fetched.failed.items():
                print(f"  {name}: left out. {reason}")
            games = fetched.games
            evaluation_players.write_pinned_games(args.games, games)
    except (GameSourceError, OSError, ValueError) as error:
        raise _CommandError(f"Could not get the games: {error}") from None
    return [evaluation_players.player_data(pick, games[pick.name]) for pick in picks if games.get(pick.name)]


def _after_population(data: list[evaluation_players.PlayerData], population_end: Optional[datetime],
                      which: str) -> tuple[list[evaluation_players.PlayerData], list[evaluation_players.PlayerData]]:
    """Return the players that can be scored against the population sample, and the rest, saying who is left out."""
    kept, dropped = evaluation_players.after_population(data, population_end)
    for player in dropped:
        print(f"  {player.pick.name}: left out, as their {which} games aren't all after the population sample")
    return kept, dropped


def _save_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print()
    print(f"Saved the results to {path}.")


def evaluate(args: argparse.Namespace) -> int:
    """Score the baselines as asked, print the results and save them. Return the exit status."""
    try:
        _require_table(args.population)
        network = _load_network(args.network)
        data = _players_data(args)
    except _CommandError as error:
        print(error, file=sys.stderr)
        return 1

    which = "validation" if args.validation else "test"
    with open_population(args.population) as counts:
        population_end = counts.latest_played_at()
        kept, dropped = _after_population(data, population_end, which)
        print(f"Scoring {len(kept)} players' {which} moves...")
        results = evaluation_report.run_baselines(kept, counts, for_test=not args.validation, network=network,
                                                  network_strength=args.network_strength)
    if not results:
        print("No players to score.", file=sys.stderr)
        return 1

    summary = evaluation_report.summary(results)
    print()
    print(format_scores_table(f"All {summary['moves']:,} {which} moves of {summary['players']} players", summary["overall"]))
    for title, groups in (("Stage", summary["by_stage"]), ("Rating band", summary["by_band"])):
        for name, rows in groups.items():
            print()
            print(format_scores_table(f"{title}: {name}", rows))
    pairs = [("player history + popularity", "popularity")]
    if network is not None:
        pairs += [("network", "popularity"), ("player history + network", "player history + popularity")]
    comparisons = {f"{better} against {base}": _compare(results, better, base, f"{better}, against {base}")
                   for better, base in pairs}

    summary.update({"moves_scored": which, "population": args.population,
                    "population_ends": population_end.isoformat() if population_end else None,
                    "left_out": [player.pick.name for player in dropped],
                    "network": args.network,
                    "network_strength": args.network_strength if network is not None else None,
                    "against_popularity": comparisons["player history + popularity against popularity"],
                    "comparisons": comparisons})
    _save_json(args.out, summary)
    return 0


def learning_curve(args: argparse.Namespace) -> int:
    """Score the history predictors with each player's history cut to each size. Return the exit status."""
    try:
        sizes = [None if size.strip() == "all" else int(size) for size in args.sizes.split(",")]
    except ValueError:
        print(f"--sizes must be whole numbers or 'all', separated by commas, not {args.sizes!r}", file=sys.stderr)
        return 1
    try:
        _require_table(args.population)
        network = _load_network(args.network)
        personalised = _fine_tuner(args) if args.fine_tune else None
        data = _players_data(args)
    except _CommandError as error:
        print(error, file=sys.stderr)
        return 1

    which = "validation" if args.validation else "test"
    with open_population(args.population) as counts:
        kept, dropped = _after_population(data, counts.latest_played_at(), which)
        if not kept:
            print("No players to score.", file=sys.stderr)
            return 1
        print(f"Scoring {len(kept)} players' {which} moves at {len(sizes)} history sizes...")
        points = curve_service.learning_curve(kept, counts, sizes, for_test=not args.validation, network=network,
                                              network_strength=args.network_strength, personalised=personalised,
                                              personalised_strength=args.tuned_strength,
                                              on_player=(lambda d: print(f"  {d.pick.name}")) if personalised else None)

    summaries = [evaluation_report.summary(point.results) for point in points]
    first = summaries[0]
    for predictor in first["overall"]:
        rows = [(curve_service.size_label(point.games), point.fewer, s["overall"][predictor],
                 {stage: s["by_stage"][stage][predictor]["top1"] for stage in s["by_stage"]})
                for point, s in zip(points, summaries)]
        print()
        print(format_curve_table(f"{predictor}, on {first['moves']:,} {which} moves of {first['players']} players",
                                 rows))
    base = "player history + network"
    tuned = [name for name in first["overall"] if "fine-tuned" in name] if network is not None else []
    for point, s in zip(points, summaries):
        s["against " + base] = {}
        for name in tuned:
            s["against " + base][name] = _compare(
                point.results, name, base, f"{name}, against {base}, with {curve_service.size_label(point.games)} games")
    print()
    print(format_calibration_table(f"Calibration error, with {curve_service.size_label(points[-1].games)} games",
                                   summaries[-1]["calibration"]))
    _save_json(args.out or f"evaluation/learning_curve_{which}.json", {
        "moves_scored": which, "population": args.population, "left_out": [player.pick.name for player in dropped],
        "network": args.network, "network_strength": args.network_strength if network is not None else None,
        "fine_tune": {"passes": args.fine_tune, "learning_rate": args.learning_rate, "layers": args.layers,
                      "batch_size": args.batch_size, "strength": args.tuned_strength} if personalised else None,
        "sizes": [{"games": point.games, "fewer": point.fewer, **s} for point, s in zip(points, summaries)]})
    return 0


def _fine_tuner(args: argparse.Namespace):
    """Return what makes the learning curve's fine-tuned networks for a player and size, from args."""
    if not args.network:
        raise _CommandError("--fine-tune needs --network")
    try:
        from chessscout.services import fine_tuning
    except ImportError:
        raise _CommandError('Fine-tuning needs PyTorch: pip install -e ".[ml]"') from None
    try:
        passes = [int(count) for count in args.fine_tune.split(",")]
        if min(passes) < 1 or args.learning_rate <= 0 or args.layers not in fine_tuning.LAYERS:
            raise ValueError
    except ValueError:
        raise _CommandError("--fine-tune must be whole numbers from 1 separated by commas, --learning-rate "
                            f"positive, and --layers one of {', '.join(fine_tuning.LAYERS)}") from None
    try:
        net = fine_tuning.load_network(args.network)
    except NETWORK_ERRORS as error:
        raise _CommandError(f"Could not load the network: {error}") from None
    for_test = not args.validation
    return lambda data, size: fine_tuning.fine_tuned_predictors(
        net, data, args.learning_rate, passes, args.layers, for_test=for_test, games=size, batch_size=args.batch_size)


def fine_tune(args: argparse.Namespace) -> int:
    """Fine-tune the network for each player at each setting, and score it. Return the exit status."""
    try:
        _require_table(args.population)
    except _CommandError as error:
        print(error, file=sys.stderr)
        return 1
    try:
        from chessscout.services import fine_tuning
    except ImportError:
        print('Fine-tuning needs PyTorch: pip install -e ".[ml]"', file=sys.stderr)
        return 1
    try:
        rates = [float(rate) for rate in args.learning_rates.split(",")]
        passes = [int(count) for count in args.passes.split(",")]
        layers = [layer.strip() for layer in args.layers.split(",")]
        strengths = [float(strength) for strength in args.strengths.split(",")] if args.strengths else None
        if not rates or not passes or min(passes) < 1 or any(rate <= 0 for rate in rates):
            raise ValueError
        if strengths is not None and any(strength <= 0 for strength in strengths):
            raise ValueError
        if any(layer not in fine_tuning.LAYERS for layer in layers):
            raise ValueError
    except ValueError:
        print("--learning-rates and --strengths must be positive numbers, --passes whole numbers from 1, and "
              f"--layers one or more of {', '.join(fine_tuning.LAYERS)}, each separated by commas", file=sys.stderr)
        return 1
    try:
        net = fine_tuning.load_network(args.network)
    except NETWORK_ERRORS as error:
        print(f"Could not load the network: {error}", file=sys.stderr)
        return 1
    try:
        data = _players_data(args)
    except _CommandError as error:
        print(error, file=sys.stderr)
        return 1

    which = "validation" if args.validation else "test"
    with open_population(args.population) as counts:
        kept, dropped = _after_population(data, counts.latest_played_at(), which)
    if not kept:
        print("No players to score.", file=sys.stderr)
        return 1
    print(f"Fine-tuning for {len(kept)} players at {len(rates) * len(passes) * len(layers)} settings, "
          f"and scoring their {which} moves...")
    results = fine_tuning.score_fine_tuning(
        kept, net, rates, passes, layers, for_test=not args.validation, network_strength=args.network_strength,
        batch_size=args.batch_size, on_player=lambda d: print(f"  {d.pick.name}"), tuned_strengths=strengths)

    summary = evaluation_report.summary(results)
    print()
    print(format_scores_table(f"All {summary['moves']:,} {which} moves of {summary['players']} players", summary["overall"]))
    for name, rows in summary["by_stage"].items():
        print()
        print(format_scores_table(f"Stage: {name}", rows))
    base = "player history + network"
    tuned = [name for name in summary["overall"] if name.startswith("player history + fine-tuned")]
    best = min(tuned, key=lambda name: summary["overall"][name]["log_loss"])
    against_base = _compare(results, best, base, f"{best}, the lowest log loss, against {base}")
    print()
    print(format_calibration_table("Calibration error", summary["calibration"]))
    summary.update({"moves_scored": which, "network": args.network, "network_strength": args.network_strength,
                    "tuned_strengths": strengths, "batch_size": args.batch_size, "left_out": [player.pick.name for player in dropped],
                    "best": best, "best_against_" + base: against_base})
    _save_json(args.out or f"evaluation/fine_tune_{which}.json", summary)
    return 0


def _parse_blends(text: str) -> list:
    """Return the blends in --blends. Raise ValueError if any is malformed."""
    from chessscout.services.maia_comparison import BLEND_MODES, BlendSetting
    blends = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        weight, _, mode = part.partition(":")
        setting = BlendSetting(float(weight), mode or "geometric")
        if not 0 <= setting.weight <= 1 or setting.mode not in BLEND_MODES:
            raise ValueError(part)
        blends.append(setting)
    return blends


def compare_maia(args: argparse.Namespace) -> int:
    """Score Maia-2 beside ChessScout's networks, print the results and save them. Return the exit status."""
    try:
        _require_table(args.population)
    except _CommandError as error:
        print(error, file=sys.stderr)
        return 1
    try:
        from chessscout.services import fine_tuning, maia_comparison
        maia_comparison.require_maia2()
    except ImportError:
        print('Comparing with Maia-2 needs PyTorch and the maia2 package: pip install -e ".[ml,maia]"',
              file=sys.stderr)
        return 1
    try:
        blends = _parse_blends(args.blends)
        strengths = [float(s) for s in args.strengths.split(",")]
        if not strengths or any(s <= 0 for s in strengths):
            raise ValueError
    except ValueError:
        print("--blends must be weights from 0 to 1, each with :geometric or :linear if wanted, and --strengths "
              "positive numbers, each separated by commas", file=sys.stderr)
        return 1
    try:
        net = fine_tuning.load_network(args.network)
        data = _players_data(args)
    except NETWORK_ERRORS as error:
        print(f"Could not load the network: {error}", file=sys.stderr)
        return 1
    except _CommandError as error:
        print(error, file=sys.stderr)
        return 1

    which = "validation" if args.validation else "test"
    with open_population(args.population) as counts:
        kept, dropped = _after_population(data, counts.latest_played_at(), which)
    if not kept:
        print("No players to score.", file=sys.stderr)
        return 1
    span = maia_comparison.SPANS[args.span]
    maia = maia_comparison.load_maia(args.models)
    print(f"Scoring {len(kept)} players' {which} moves, plies {span.first_ply + 1}-{span.max_plies}...")
    results = maia_comparison.score_against_maia(kept, net, maia, span, for_test=not args.validation, blends=blends,
                                                 strengths=strengths, on_player=lambda d: print(f"  {d.pick.name}"))

    summary = evaluation_report.summary(results)
    print()
    print(format_scores_table(f"All {summary['moves']:,} {which} moves of {summary['players']} players", summary["overall"]))
    for title, groups in (("Stage", summary["by_stage"]), ("Rating band", summary["by_band"])):
        for name, rows in groups.items():
            print()
            print(format_scores_table(f"{title}: {name}", rows))
    names = summary["overall"]
    pairs = [("maia-2", "network"), ("maia-2", "fine-tuned"),
             (maia_comparison.MAIA, maia_comparison.FINE_TUNED)]
    if maia_comparison.BEST_BLEND in names:
        pairs += [(maia_comparison.BEST_BLEND, maia_comparison.FINE_TUNED),
                  (maia_comparison.BEST_BLEND, maia_comparison.MAIA)]
    comparisons = {f"{better} against {base}": _compare(results, better, base, f"{better}, against {base}")
                   for better, base in pairs if better in names and base in names}
    summary.update({"moves_scored": which, "span": vars(span), "network": args.network,
                    "fine_tuning": vars(fine_tuning.TUNED), "blends": [vars(b) for b in blends],
                    "strengths": strengths, "left_out": [player.pick.name for player in dropped],
                    "comparisons": comparisons})
    _save_json(args.out or f"evaluation/maia2_{span.name}_{which}.json", summary)
    return 0


def scout(args: argparse.Namespace) -> int:
    """Print a scouting report on a Lichess player, and save it if asked. Return the exit status."""
    if not MIN_PLIES <= args.max_plies <= MAX_PLIES:
        print(f"--max-plies must be from {MIN_PLIES} to {MAX_PLIES}", file=sys.stderr)
        return 1
    stages = {"download": f"Downloading {args.username}'s games...", "fine-tune": "Fine-tuning the network on them...",
              "evaluate": "Evaluating each game's position after the opening...", "report": "Building the report..."}
    if not args.no_engine and scouting.find_engine(args.engine) is None:
        print("No chess engine found, so positions won't be evaluated. Install Stockfish, or pass --engine.",
              file=sys.stderr)
    try:
        report = scouting.scout(args.username, args.network, args.max_games, args.speeds,
                                scouting.ReportSettings(max_plies=args.max_plies),
                                on_stage=lambda stage: print(stages[stage]), engine_path=args.engine,
                                use_engine=not args.no_engine)
    except ImportError:
        print('Scouting needs PyTorch: pip install -e ".[ml]"', file=sys.stderr)
        return 1
    except (ValueError, GameSourceError) as error:
        print(f"Could not get the games: {error}", file=sys.stderr)
        return 1
    except NETWORK_ERRORS as error:
        print(f"Could not load the network: {error}", file=sys.stderr)
        return 1
    print()
    print(format_scouting_report(report))
    print()
    print("Took " + ", ".join(f"{seconds:.1f} s to {stage}" for stage, seconds in report.seconds.items()) + ".")
    if args.out:
        _save_json(args.out, dataclasses.asdict(report))
    return 0


def serve_api(args: argparse.Namespace) -> int:
    """Run the scouting API until stopped. Return the exit status."""
    try:
        import torch  # noqa: F401  - scouting fine-tunes the network
        import uvicorn

        from chessscout.interfaces.web.api import create_app
    except ImportError:
        print('Serving needs the ml and web extras: pip install -e ".[ml,web]"', file=sys.stderr)
        return 1
    if not os.path.exists(args.network):
        print(f"No network at {args.network}. Pass --network, or see README.md to train one.", file=sys.stderr)
        return 1
    from chessscout.services.report_jobs import scouting_jobs
    jobs = scouting_jobs(args.network, args.max_games, engine_path=args.engine, use_engine=not args.no_engine)
    uvicorn.run(create_app(jobs), host=args.host, port=args.port)
    return 0


def main(argv: Optional[list[str]] = None) -> None:
    """Run the app. Ctrl-C or end of input at any prompt leaves quietly."""
    # Windows uses a legacy encoding when output is piped or redirected. It can't represent the
    # characters that 'tree' draws, so printing them would crash. Lines go out as they're printed,
    # so a long run's progress shows even when it's written to a file.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    args = parse_args(sys.argv[1:] if argv is None else argv)
    command: Optional[Callable[[argparse.Namespace], int]] = getattr(args, "run", None)
    if command is not None:
        sys.exit(command(args))
    try:
        run()
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == '__main__':
    main()
