# ChessExplorer

A command-line tool for exploring chess openings. Load a set of games, then walk through the moves that were actually played and see how popular each one is and how those games turned out.

It's a personal project built around my interest in chess and opening analysis.

## Features

- **Move tree built from real games.** A position appears in the tree if at least one game reached it. Everything is counted in a single pass over the games, so deep trees load quickly.
- **Opening names.** Positions that match a documented opening (from the ECO files in `data/openings`) are labelled with its name.
- **Flexible game sources.** Use your own `.pgn` files, the included sample datasets, Lichess tournaments, or a Lichess user's recent games.
- **Tournament tagging and filtering.** Every game is tagged with the tournament it came from, and you can restrict the tree to the tournaments you care about.
- **Stats by time control.** See playrate, White wins, Black wins and draws for any position.
- **Filesystem-style navigation.** Move through the tree with `ls` and `cd`.
- **Tested.** A pytest suite and type checking run automatically on every push.

## Installation

You need Python 3.10 or newer.

```
git clone <repo-url>
cd <project-folder>
pip install -r requirements.txt
python main.py
```

You can also run `main.py` from an editor such as VSCode or PyCharm.

## Choosing your games

When you start `main.py`, you choose where the games come from:

| CHOICE | SOURCE |
| ------ | ------ |
| 1-4 | The sample `.pgn` datasets listed in `datasets.py` (all games / blitz / bullet / rapid). |
| 5 | **Lichess tournament(s)**, downloaded by id or URL (e.g. `45UeSiXu` or `https://lichess.org/tournament/45UeSiXu`). |
| 6 | **A Lichess user's recent games**, optionally limited to some speeds (e.g. `blitz` or `bullet,blitz`). |

**Using your own games.** Add a list of `.pgn` file paths to `datasets.py`, or call `game_reader.read_pgn([...])`.

**Lichess downloads.** Downloaded games are saved in `data/games/` and reused on later runs. Public games need no login. If you want a higher rate limit, set a personal token in the `LICHESS_TOKEN` environment variable.

**Time controls.** A time control is the length of a game in seconds. The explorer starts on the one most common in your games, and the `timecontrols` command lists all the ones present.

**Tournament tagging.** Each game is tagged with the Lichess tournament it was played in. The tag comes from the game's `Event` header, or from the file name for downloads such as `lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn`. If your games come from several tournaments, you're asked whether to restrict them to some of them before the tree is built.

## Using the explorer

### Starting

Follow the prompts:

- **Maximum # of opening moves:** how deep the tree goes, from 1 to 20 (each player's move counts separately). The limits are `MIN_PLIES` and `MAX_PLIES` in `main.py`.
- **Dataset to load:** where the games come from (see above).

### Navigating

Because the moves form a tree, the explorer uses filesystem commands to move through it. If you've used a terminal, it should feel familiar.

| COMMAND | DESCRIPTION | EXAMPLE |
| ------- | ----------- | ------- |
| `ls [asc\|desc\|played]` | **List the moves** played from the current position, optionally sorted by playrate. | `ls desc` |
| `cd (move)` | **Play moves** in algebraic notation, if they appear in the games. Chain several with `/`. A path starting with `/` begins from the initial position, so you can paste one straight from the prompt. If any move in the path isn't valid, you stay where you are. | `cd c4/e5` |
| `cd ..` | **Undo** the last move (does nothing at the start). | `cd ..` |
| `cd ~` or `cd` | **Reset** to the initial position. | `cd ~` |
| `stats [tc]` | **Show data** (winrate, playrate) for the current position. Add a time control to override the current setting. | `stats 180` |
| `settc (tc)` | **Set the default time control** used by `ls`, `stats`, etc. | `settc 300` |
| `timecontrols` | **List the time controls** found in the loaded games. | `timecontrols` |
| `tree [depth]` | **Show the tree of next moves** from the current position. Less detail than `ls`, but goes deeper. Optionally limit the number of levels. | `tree 2` |
| `help` | Show the help menu. | `help` |
| `exit` | **Leave** the explorer (`quit` and Ctrl-D also work). | `exit` |

### Reading the prompt

The prompt shows the moves played so far, separated by `/`, and ends with a colon:

- `/:` is the starting position. No moves have been played.
- `/e4/e5/Nf3/Nc6:` means those moves have been played in order. This is the opening *King's Knight Opening: Normal Variation*.

### Example

Suppose you want to calculate the statistics for games with timecontrol 300 seconds (5 minutes), finding the most common move played after the first move of `Nf3`:

```
/: settc 300
Set global timecontrol to 300.
/: cd Nf3
/Nf3: ls desc
NEXT MOVE     PLAYRATE    WHITE WIN     BLACK WIN     DRAW       NAME
d5            32.62%      45.65%        54.35%        0.0%       Zukertort Opening
...           ...         ...           ...           ...        ...
/Nf3:
```

So we can see that _for the used game dataset(s) and games with a timecontrol of 300_, the most common move played after a first move of `Nf3` is `d5`, with ~33% players facing said situation playing `d5`.

## Development

The code follows a small model / view / controller split:

| MODULE | ROLE |
| ------ | ---- |
| `chess_data.py`, `move_tree.py` | The data: per-position counts and rates, and the tree of moves. No printing. |
| `tree_builder.py` | Builds the tree from the games. |
| `game_reader.py`, `lichess_api.py`, `openings_reader.py` | Getting games and opening names in. |
| `views.py` | All text shown to the user, written as functions that return strings. |
| `traverser.py` | The command-line controller. |
| `datasets.py`, `display_config.py` | Shared configuration (dataset lists, column widths). |

### Tests and checks

Install the dev tools, then run the tests and the type checker:

```
pip install -r requirements-dev.txt
python -m pytest      # the test suite (doesn't need any files from data/)
pyright               # type check
```

The tests cover command parsing, navigating the tree, edge cases such as missing time controls and unusual PGN headers, and building the tree (checked against a straightforward brute-force count). The Lichess download code is tested against a fake server.

Both checks run on every push and pull request through GitHub Actions (`.github/workflows/ci.yml`), on Python 3.10, 3.11 and 3.12.

## Future ideas

- Offer more descriptive command names alongside the filesystem ones (for example `nextmoves` for `ls`, `play (move)` for `cd (move)`, and `reset` for `cd ~`).
- Print a text diagram of the board using `python-chess`, since the moves played so far are already tracked.