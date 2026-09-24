"""
Shared dataset configuration for the chess opening explorer.

Used to define the datasets that can be used in the program, and their default time controls.
"""

ALL_GAMES = [
    "data/games/lichess_tournament_2025.03.26_G0j0ZKLB_2000-superblitz (1).pgn",
    "data/games/lichess_tournament_2025.03.28_bHUDi9Ci_daily-rapid.pgn",
    "data/games/lichess_tournament_2025.03.24_aByKLmHE_daily-superblitz.pgn",
    "data/games/lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn",
    "data/games/lichess_tournament_2025.03.25_OvDcYlTU_daily-rapid.pgn",
    "data/games/lichess_tournament_2025.03.25_tqzGNmOv_daily-bullet.pgn"
]

BLITZ_ONLY = [
    "data/games/lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn",
    "data/games/lichess_tournament_2025.03.24_aByKLmHE_daily-superblitz.pgn"
]

BULLET_ONLY = [
    "data/games/lichess_tournament_2025.03.25_tqzGNmOv_daily-bullet.pgn"
]

RAPID_ONLY = [
    "data/games/lichess_tournament_2025.03.28_bHUDi9Ci_daily-rapid.pgn",
    "data/games/lichess_tournament_2025.03.25_OvDcYlTU_daily-rapid.pgn"
]

# Maps the numeric menu choice (as shown to the user in both main.py and
# proj2_simulation.py) to its file list and the time control that dataset's
# stats should default to.
DATASET_CHOICES: dict[int, tuple[list[str], int]] = {
    1: (ALL_GAMES, 180),
    2: (BLITZ_ONLY, 180),
    3: (BULLET_ONLY, 60),
    4: (RAPID_ONLY, 600),
}
