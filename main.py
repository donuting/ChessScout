"""
main is where the program is run.
"""
from openings_reader import get_openings
from game_reader import read_pgn
from move_tree import MoveTree
from chess_data import ChessData
from traverser import Traverser
from datasets import DATASET_CHOICES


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


def select_dataset() -> tuple[list[str], int]:
    """
    Select the time control of the games that will be used in the opening explorer.
    Also, return the timecontrol of the chosen dataset
    """
    print("Select dataset to load:")
    print("1. All Games (60s, 180s, 300s, 600s)")
    print("2. Blitz Only (180s, 300s)")
    print("3. Bullet Only (60s)")
    print("4. Rapid Only (600s)")
    choice = input("Enter your choice (1-4): ")

    try:
        return DATASET_CHOICES[int(choice)]
    except (ValueError, KeyError):
        print("Invalid choice. Loading all games by default.")
        return DATASET_CHOICES[1]


def max_moves() -> int:
    """
    Return max moves the user wants to use from 1-5
    """
    choice = None
    while choice is None or not 1 <= choice <= 5:
        try:
            choice = int(input("Enter maximum number of opening moves from 1-5: "))
            if not 1 <= choice <= 5:
                print("Please enter a number between 1 and 5.")
        except ValueError:
            print("Please enter a number between 1 and 5.")
            choice = None
    return choice


if __name__ == '__main__':
    # import doctest
    #
    # doctest.testmod(verbose=True)
    # import python_ta
    #
    # python_ta.check_all(config={
    #     'max-line-length': 120,
    #     'disable': ['E1136', 'W0221'],
    #     'extra-imports': ['move_tree',
    #                       'chess_data',
    #                       'traverser',
    #                       'openings_reader',
    #                       'game_reader'],
    #     'allowed-io': ['select_dataset', 'start', 'max_moves'],
    #     'max-nested-blocks': 4
    # })

    start()
    moves = max_moves()
    print("Loading openings...")
    openings_database = get_openings("data/openings", moves)
    print("Finished loading openings")
    files, tc = select_dataset()
    print("Loading games...")
    games_database = read_pgn(files)
    print("Finished loading games.")

    print("Building tree...")
    tree = MoveTree("", data=ChessData([], games_database))

    for move_sequence in openings_database:
        tree.insert_sequence(list(move_sequence), games_database, openings_database)

    print("Finished building tree.")
    traverser = Traverser(tree, tc)
    traverser.output_help()
    traverser.interactive()
