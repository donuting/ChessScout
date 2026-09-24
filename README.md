# ChessExplorer
Personal passion project based upon my interests in chess and opening analysis.

# Installation
Have Python 3.10 or newer installed.

`git clone` this

do some `pip install -r requirements.txt` inside the project folder (with these files)

And run `main.py`.

# Sourcing and Using datasets
The explorer builds its move tree from the games themselves: a position is in the tree if at least one game reached it, and documented openings (from the ECO files in `data/openings`) just give names to the positions that match them. Games come from `.pgn` files, which can be from anywhere, or from Lichess directly.

When you start `main.py` you choose where the games come from:

| CHOICE | SOURCE |
| ------ | ------ |
| 1-4 | The sample `.pgn` datasets listed in `datasets.py` (all games / blitz / bullet / rapid). |
| 5 | **Lichess tournament(s)**, downloaded by id or URL (e.g. `45UeSiXu` or `https://lichess.org/tournament/45UeSiXu`). |
| 6 | **A Lichess user's recent games**, downloaded, optionally limited to some speeds (e.g. `blitz` or `bullet,blitz`). |

To use your own `.pgn` files, add a list of paths to `datasets.py` (or call `game_reader.read_pgn([...])`). Downloads are saved in `data/games/` and reused on later runs. Public games need no login, but you can set a personal token in the `LICHESS_TOKEN` environment variable for a higher rate limit.

*Note: a time control is the length of a game in seconds. The explorer starts on the one most common in your games, and `timecontrols` lists the ones present.*

**Tournament tagging.** Every game is tagged with the Lichess tournament it was played in (taken from its `Event` header, or from the file name for downloads such as `lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn`). If your games come from several tournaments, you are asked whether to restrict them to some of them before the tree is built.

# Usage
Run `main.py`. You can use stuff like VSCode or PyCharm to do so, or use the terminal directly (`python main.py`).

Due to how we structured the data as a tree, we chose to make the ChessExplorer use filesystem commands to navigate through moves due to a filesystem's tree-like nature. If you are familiar with the terminal, you should find the ChessExplorer fairly easy to use.

## Starting
These instructions assume that `main.py` was not modified (using the sample code). Follow the prompts given.
- **Maximum # of opening moves:** Determines the maximum "levels", or moves deep in a game (counting each player's move separately) the ChessExplorer considers, from 1 to 20. Statistics are counted in one pass over the games, so deeper trees are cheap; the limits are `MIN_PLIES` / `MAX_PLIES` in `main.py`.
- **Dataset to load:** Determines where the games come from (see above).

## Traversing
Upon finishing the loading and processing, you are presented with a prompt, and a help menu of commands:

| COMMAND | DESCRIPTION | EXAMPLE | 
| -------- | ------------ | --------- |
|`ls [asc\|desc\|played]` | **List commonly played moves** from the current board state. Optional filter based on playrate. | `ls desc` |
|`cd (move)` | **Play the given moves** in algebraic notation, if they were played in the games. Can chain moves as a `/`-seperated list. A path starting with `/` starts from the initial game state, so you can paste one from the prompt. If any part of the path is not valid you stay where you are. | `cd c4/e5`|
|`cd ..` | **Undo** last move (stays at the start if there is nothing to undo).| `cd ..` |
|`cd ~` or `cd` | **Reset** to initial game state. | `cd ~` |
|`stats [tc]` | **Display data** (winrate, playrate) for current board state. Optional timecontrol override for using said timecontrol's data instead of using the `settc` command. | `stats 180`|
|`help`| Displays help menu | `help` |
|`settc (tc)` | **Set global default timecontrol** (for `ls`, `stats`, etc.) to given timecontrol. | `settc 300` |
|`timecontrols` | **Display the timecontrols** that appear in the loaded games. |`timecontrols`|
|`tree [depth]`| **Display tree of next possible moves** from current board state. Alternative to `ls` with less data, but more deeper levels. Optionally show only `depth` levels. | `tree 2`|
|`exit`| **Leave** the explorer (`quit` also works, as does Ctrl-D). | `exit` |

The prompt contains information about the current board state (what moves were played, in order) and allows you to input one of the commands above. It looks like a string of
moves in algebraic notation, seperated by a slash `/` and ends with a colon `:`. Examples being:
- `/:` Default board. No moves have been played.
- `/e4/e5/Nf3/Nc6:` The listed moves have been played, in order of their listing from left-to-right. This sequence corresponds with the opening _King's Knight Opening: Normal Variation_.

Suppose you want to calculate the statistics for games with timecontrol 300 seconds (5 minutes), finding the most common move played after the first move of `Nf3`:

```
/dunno/where/you/started/so/: cd ~
/: settc 300
Set global timecontrol to 300.
/: cd Nf3
/Nf3: ls desc
NEXT MOVE     PLAYRATE    WHITE WIN     BLACK WIN     DRAW       NAME
d5            32.62%      45.65%        54.35%        0.0%       Zukertort Opening
...           ...         ...           ...           ...        ...
...           ...         ...           ...           ...        ...
/Nf3:
```
So it seems that _for the used game dataset(s) and games with a timecontrol of 300_, the most common move played after a first move of `Nf3` is `d5`, with ~33% players facing said situation playing `d5`.

# Development
The code follows a small model / view / controller split:

| MODULE | ROLE |
| ------ | ---- |
| `chess_data.py`, `move_tree.py` | The data: per-position counts and rates, and the tree of moves. No printing. |
| `tree_builder.py` | Builds the tree from a games dataframe. |
| `game_reader.py`, `lichess_api.py`, `openings_reader.py` | Getting games and opening names in. |
| `views.py` | All text shown to the user, as pure functions returning strings. |
| `traverser.py` | The command-line controller. |
| `datasets.py`, `display_config.py` | Shared configuration (dataset lists, column widths). |

Install the dev tools with `pip install -r requirements-dev.txt`, then:

```
python -m pytest      # the test suite (needs no files from data/)
pyright               # type check
```
Both run on every push and pull request via GitHub Actions (`.github/workflows/ci.yml`).

# Places for Improvement
- Keeping the *actual* filesystem commands was not a good move, as it would be easy to convert them to more... *thematic* commands (like `ls` -> `nextmoves`, `cd (move) -> play (move)`, `cd .. -> reset`), but it would require a lot more testing for errors, where I would not have time to do so.
- It should be possible to use `python-chess` to print out a text representation of the board, as we already store the played moves (the current "directory" path), but we did not have enough time to implement it.
- The Lichess download has only been exercised against a fake server in the tests; it has not been run against the live API.
