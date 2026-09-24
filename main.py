"""
main is where the program is run.
"""
from typing import Optional

import pandas as pd

from datasets import DATASET_CHOICES
from game_reader import filter_games, list_tournaments, most_common_time_control, read_pgn
from lichess_api import LichessError, fetch_tournament_games, fetch_user_games
from openings_reader import get_openings
from traverser import Traverser
from tree_builder import build_tree

MIN_PLIES = 1
MAX_PLIES = 20


def start() -> None:
    """
    Welcome the user to the chess opening explorer.
    """
    print("\n=== Welcome to the Chess Opening Explorer ===")
    print(
        "You can navigate through chess openings, view statistics, "
        "and explore move trees under different time controls.\n")
    print("Type 'help' to view a list of available commands.\n")
    print("Starting Traverser...\n")


def select_source() -> tuple[pd.DataFrame, Optional[int]]:
    """
    Ask where the games come from, and load them. Also return the time control to start with
    (None to pick one from the games).

    If loading fails (bad id, no network, missing file...), say why and ask again.
    """
    while True:
        print("Select dataset to load:")
        print("1. All Games (60s, 180s, 300s, 600s)")
        print("2. Blitz Only (180s, 300s)")
        print("3. Bullet Only (60s)")
        print("4. Rapid Only (600s)")
        print("5. Lichess tournament(s), downloaded by id or URL")
        print("6. Lichess user's recent games, downloaded")
        choice = input("Enter your choice (1-6): ").strip()
        if choice not in {"1", "2", "3", "4", "5", "6"}:
            print("Invalid choice. Loading all games by default.")
            choice = "1"

        try:
            if choice == "5":
                return load_lichess_tournaments(), None
            if choice == "6":
                return load_lichess_user(), None
            files, tc = DATASET_CHOICES[int(choice)]
            return read_pgn(files), tc
        except (ValueError, LichessError, OSError) as error:
            print(f"Could not load games: {error}\n")


def load_lichess_tournaments() -> pd.DataFrame:
    """Ask for tournament ids or URLs, and download them all."""
    raw = input("Tournament ids or URLs, separated by commas: ")
    ids = [part for part in raw.replace(",", " ").split() if part]
    if not ids:
        raise ValueError("no tournaments given")
    frames = []
    for tournament in ids:
        print(f"Downloading {tournament}...")
        frames.append(fetch_tournament_games(tournament))
    return pd.concat(frames, ignore_index=True)


def load_lichess_user() -> pd.DataFrame:
    """Ask for a username (and how many games / which speeds), and download their games."""
    username = input("Lichess username: ").strip()
    count = input("How many recent games (default 500): ").strip()
    speeds = input("Only these speeds, e.g. blitz or bullet,blitz (blank = all): ").strip()
    print(f"Downloading games of {username}...")
    return fetch_user_games(username, int(count) if count else 500, speeds or None)


def choose_tournaments(games: pd.DataFrame) -> pd.DataFrame:
    """
    If the games come from several tournaments, let the user restrict them to some of them.
    Return the (possibly filtered) games.
    """
    tournaments = list_tournaments(games)
    if len(tournaments) < 2:
        return games
    print("\nTournaments in these games:")
    for name, count in tournaments.items():
        print(f"  {name}: {count} games")
    raw = input("Only use these tournament ids (comma-separated, blank = all): ")
    wanted = [part for part in raw.replace(",", " ").split() if part]
    if not wanted:
        return games
    filtered = filter_games(games, tournaments=wanted)
    if filtered.empty:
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


def pick_default_tc(games: pd.DataFrame, preferred: Optional[int]) -> Optional[int]:
    """Return preferred if any game uses it, otherwise the most common time control in games."""
    if preferred is not None and (games['time_control'] == preferred).any():
        return preferred
    return most_common_time_control(games)


def main() -> None:
    """Load everything, build the tree, and hand over to the user."""
    start()
    plies = max_moves()
    print("Loading openings...")
    openings_database = get_openings("data/openings", plies)
    print("Finished loading openings")
    games_database, preferred_tc = select_source()
    games_database = choose_tournaments(games_database)
    if games_database.empty:
        print("No games were loaded, so there is nothing to explore.")
        return
    print(f"Loaded {len(games_database)} games.")

    print("Building tree...")
    tree = build_tree(games_database, openings_database, plies)
    print("Finished building tree.")

    traverser = Traverser(tree, pick_default_tc(games_database, preferred_tc))
    traverser.output_help()
    traverser.interactive()


if __name__ == '__main__':
    main()
