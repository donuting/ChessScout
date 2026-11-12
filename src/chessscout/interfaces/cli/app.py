"""
The command-line app: asks where the games come from, builds the graph, and hands over to the
Traverser.
"""
import io
import sys

from chessscout.domain.errors import GameSourceError
from chessscout.domain.game import Game
from chessscout.interfaces.cli.shell import Traverser
from chessscout.services import games as game_service
from chessscout.services.explorer import opening_names
from chessscout.services.graph_builder import build_graph

MIN_PLIES = 1
MAX_PLIES = 20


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


def select_source() -> list[Game]:
    """
    Ask where the games come from, and load them.

    If loading fails (bad id, no network, missing file...), say why and ask again.
    """
    while True:
        print("Select games to load:")
        print("1. Your own .pgn file(s)")
        print("2. Lichess tournament(s), downloaded by id or URL")
        print("3. A Lichess user's recent games, downloaded")
        choice = input("Enter your choice (1-3): ").strip()

        try:
            if choice == "1":
                return load_pgn_files()
            if choice == "2":
                return load_lichess_tournaments()
            if choice == "3":
                return load_lichess_user()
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
    count = input("How many recent games (default 500): ").strip()
    speeds = input("Only these speeds, e.g. blitz or bullet,blitz (blank = all): ").strip()
    print(f"Downloading games of {username}...")
    return game_service.download_user_games(username, int(count) if count else 500, speeds or None)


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
    """Load everything, build the graph, and hand over to the user."""
    start()
    plies = max_moves()
    print("Loading openings...")
    openings_database = load_openings(plies)
    print("Finished loading openings")
    games_database = choose_tournaments(select_source())
    if not games_database:
        print("No games were loaded, so there is nothing to explore.")
        return
    print(f"Loaded {len(games_database)} games.")

    print("Building graph...")
    root = build_graph(games_database, openings_database, plies)
    print("Finished building graph.")

    traverser = Traverser(root, game_service.most_common_time_control(games_database))
    traverser.output_help()
    traverser.interactive()


def main() -> None:
    """Run the app. Ctrl-C or end of input at any prompt leaves quietly."""
    # Windows uses a legacy encoding when output is piped or redirected. It can't represent the
    # characters that 'tree' draws, so printing them would crash.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        run()
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == '__main__':
    main()
