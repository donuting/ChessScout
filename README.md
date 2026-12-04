# ChessScout

Explore how chess openings are really played. Load a set of games, then walk through the moves that were played, position by position, and see how popular each one is and how those games turned out.

It's also an opponent scout: enter a Lichess username, and see what that player is likely to play, where they do badly and why (see [Scouting a player](#scouting-a-player)). It started as the command-line explorer described first below; see the [Roadmap](#roadmap) for how it grew.

**Live demo:** [donuting.github.io/ChessScout](https://donuting.github.io/ChessScout/): scouting reports on a few well-known players, built ahead of time (see [The static demo](#the-static-demo)).

**The write-up:** [docs/writeup.md](docs/writeup.md) tells the whole story in one place: how the evaluation is kept honest, the baselines, the network, fine-tuning per player, and the product, with every result measured.

| Home | A scouting report | The write-up |
|---|---|---|
| [![The Home page: a username box, and a board with Fins's likeliest first moves](docs/screenshots/home.png)](docs/screenshots/home.png) | [![Fins's report as White: headline numbers, where their points go, the board and their likely moves](docs/screenshots/report.png)](docs/screenshots/report.png) | [![The Research page: the write-up with its contents and headline results](docs/screenshots/research.png)](docs/screenshots/research.png) |

## Features

- **Built from real games, organised by position.** Different move orders that reach the same position (`1. d4 Nf6 2. c4` and `1. c4 Nf6 2. d4`) are treated as one position, so its statistics combine every game that got there.
- **Opening names.** Positions that match a documented opening are labelled with its name, however they were reached.
- **Flexible game sources.** Use your own `.pgn` files, Lichess tournaments, or a Lichess user's recent games.
- **Tournament tagging and filtering.** Every game is tagged with the tournament it came from, and you can restrict the data to the tournaments you care about.
- **Stats by time control.** See playrate, White wins, Black wins and draws for any position.
- **Filesystem-style navigation.** Move through positions with `ls` and `cd`.
- **Tested.** A pytest suite and type checking run automatically on every push.

## Installation

You need Python 3.10 or newer.

```
git clone https://github.com/donuting/ChessScout.git
cd ChessScout
pip install .
chessscout
```

`python -m chessscout` works too.

## Choosing your games

When you start the app, you choose where the games come from:

| CHOICE | SOURCE |
| ------ | ------ |
| 1 | **Your own `.pgn` files**, as a comma-separated list of paths. |
| 2 | **Lichess tournament(s)**, downloaded by id or URL (e.g. `45UeSiXu` or `https://lichess.org/tournament/45UeSiXu`). |
| 3 | **A Lichess user's recent games**, optionally limited to some speeds (e.g. `blitz` or `bullet,blitz`). |
| 4 | **A moves table** made with `chessscout build-table` (see [Building the moves table](#building-the-moves-table)), for data too large to load each time. |

Games from choices 1 to 3 are stored as a temporary moves table for the session, so every choice is explored the same way.

**Lichess downloads.** Downloaded games are saved in `data/games/` under the folder you run from. A tournament is reused as it is. For a user, a later run asks Lichess only for the games played since, and for older ones if you ask for more games than are saved. Public games need no login. If you want a higher rate limit, set a personal token in the `LICHESS_TOKEN` environment variable.

**Time controls.** A time control is the length of a game in seconds. The explorer starts on the one most common in your games, and the `timecontrols` command lists all the ones present.

**Tournament tagging.** Each game is tagged with the Lichess tournament it was played in. The tag comes from the game's `Event` header, or from the file name for downloads such as `lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn`. If your games come from several tournaments, you're asked whether to restrict them to some of them.

**Opening names.** These ship with the package, in `src/chessscout/resources/openings/`. They come from [lichess-org/chess-openings](https://github.com/lichess-org/chess-openings), released under CC0.

## Using the explorer

### Starting

Follow the prompts:

- **Maximum # of opening moves:** how far each game is followed, from 1 to 20 (each player's move counts separately).
- **Games to load:** where the games come from (see above).

### Navigating

The explorer uses filesystem commands to move between positions. If you've used a terminal, it should feel familiar.

| COMMAND | DESCRIPTION | EXAMPLE |
| ------- | ----------- | ------- |
| `ls [asc\|desc\|played]` | **List the moves** played from the current position, optionally sorted by playrate. | `ls desc` |
| `cd (move)` | **Play moves** in algebraic notation, if they appear in the games. Chain several with `/`. A path starting with `/` begins from the initial position, so you can paste one straight from the prompt. If any move in the path isn't valid, you stay where you are. | `cd c4/e5` |
| `cd ..` | **Undo** the last move, going back the way you came (does nothing at the start). | `cd ..` |
| `cd ~` or `cd` | **Reset** to the initial position. | `cd ~` |
| `stats [tc]` | **Show data** (winrate, playrate) for the current position. Add a time control to override the current setting. | `stats 180` |
| `settc (tc)` | **Set the default time control** used by `ls`, `stats`, etc. | `settc 300` |
| `timecontrols` | **List the time controls** found in the loaded games. | `timecontrols` |
| `tree [depth]` | **Show the moves that follow** the current position. Less detail than `ls`, but goes deeper. Optionally limit the number of levels. | `tree 2` |
| `help` | Show the help menu. | `help` |
| `exit` | **Leave** the explorer (`quit` and Ctrl-D also work). | `exit` |

### Reading the numbers

- A **position's** numbers (`stats`) cover every game that reached it, by any move order. If several moves lead to it, `stats` says so.
- A **move's** numbers (a row of `ls`) cover the games that played that move from this position. Its playrate is the share of the games at this position that chose it.
- `ls` and `tree` list moves most played first, over all time controls.
- `tree` writes out each position's moves once. If a position comes up again through another move order, it's marked `(transposition, see above)`.
- A game counts once per position. If it returns to a position it has already visited, it stops being counted from there. The move that led back still counts, as it was played from the position before.

### Reading the prompt

The prompt shows the moves played so far, separated by `/`, and ends with a colon:

- `/:` is the starting position. No moves have been played.
- `/e4/e5/Nf3/Nc6:` means those moves have been played in order.

### Example

Suppose you want to find the most common reply to a first move of `Nf3`, in games with a time control of 300 seconds (5 minutes):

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

So _for these games, at this time control_, the most common reply to `Nf3` is `d5`, chosen about 33% of the time.

## Scouting a player

`chessscout scout <username>` downloads a Lichess player's most recent 500 games, fine-tunes the move-prediction network on them, and prints a scouting report. It needs the `ml` extra. It took about 70 seconds the first time on the development machine, and about 30 after that, as only new games are downloaded.

For each colour, it shows:

- **What they'll play:** a tree of their likely moves, each with its chance, and the replies they faced in at least 3 games.
- **How they score:** their points against what the ratings predicted, per 100 games, with a 95% range, for every line with at least 10 games.
- **Weak and strong spots:** the lines where that whole range is below (or above) zero.
- **Why:** with a chess engine, how good their position was after move 12 in each line. So a weak spot says whether the opening leaves them worse off, or they come out of it level and lose their points later.
- **Where their points go:** their score split into what the opening, the middlegame (to move 30) and the rest of the game added, how they score from winning and losing positions after move 30, and how many games they lose and win on time.

**The engine.** The position after the opening is evaluated by [Stockfish](https://stockfishchess.org), a separate program. Install it (on Windows, `winget install Stockfish.Stockfish`; on Debian or Ubuntu, `apt install stockfish`), and `scout` finds it on the `PATH`, or through the `STOCKFISH` environment variable, or `--engine <path>`. Without one, the report leaves this out and says so; `--no-engine` leaves it out on purpose. It adds about a minute for 500 games the first time. Evaluations are saved in `data/evals/`, so a later report on the same player only evaluates their new games.

An excerpt from a real report, on a player rated about 1870 (name left out):

```
MOVE                          CHANCE  GAMES  VS EXPECTED      OPENING
1. e4                            99%    246  -6 (-12 to 0)    King's Pawn Game
  1... e5                      (20%)     50  -5 (-19 to +8)
    2. Nf3                      100%     50  -5 (-19 to +8)   King's Knight Opening
      2... Nc6                 (56%)     28  -9 (-27 to +9)   King's Knight Opening: Normal Variation
        3. c3                    65%     19  -23 (-43 to -3)  Ponziani Opening
        3. Bc4                   34%      9                   Italian Game

Weak spots:
  1. e4 e5 2. Nf3 Nc6 3. c3 (Ponziani Opening): 19 games, scored 29% against 52% expected, -23 (-43 to -3)
```

With an engine, each line also gets an AFTER OPENING column, and each spot a reason, such as `; worse after the opening, -12 (-20 to -4)` or `; level or better after the opening, +3 (-4 to +10), so it goes later`.

`--speeds` picks the speeds (by default every one but correspondence), `--max-games` how many games, `--max-plies` how deep the tree goes, and `--out` saves the report as JSON. See [The scouting report](docs/architecture.md#the-scouting-report-phase-5).

### The web page and API

`chessscout serve` runs a web page and API for the same reports, on http://127.0.0.1:8000 by default. Open it, enter a username, and after about a minute you can walk through the player's likely moves on a board, with arrows sized by how likely each move is, and click their weak and strong spots to see them. A link such as `http://127.0.0.1:8000/?u=<username>` scouts straight away. It needs the `ml` and `web` extras:

```
pip install -e ".[ml,web]" --extra-index-url https://download.pytorch.org/whl/cpu
chessscout serve
```

The API on its own: a report takes up to a minute, so you ask for one, then check back:

```
curl -X POST http://127.0.0.1:8000/api/reports/<username>    # queued: 202
curl http://127.0.0.1:8000/api/reports/<username>            # its state, then the report when done
```

Reports are built one at a time and kept for 6 hours. `--host`, `--port`, `--network` and `--max-games` change the defaults. The routes are described at http://127.0.0.1:8000/docs, and in [The API](docs/architecture.md#the-api).

### Running it with Docker, and deploying it

```
docker build -t chessscout .
docker run -p 7860:7860 chessscout        # then open http://localhost:7860
```

To put it online, any Linux server with Docker will do. An [Oracle Cloud](https://www.oracle.com/cloud/free/) "Always Free" VM costs nothing and has plenty of memory (the app uses about 300 MB):

1. **Create the VM.** Sign up for Oracle Cloud, then under **Compute → Instances → Create instance** pick the **Ubuntu** image and the **VM.Standard.A1.Flex** shape (Ampere, ARM) with 1-4 OCPUs. If Oracle says it's out of capacity, try another availability domain, or the **VM.Standard.E2.1.Micro** shape (1 GB). Save the SSH private key it offers, and note the public IP address.
2. **Open the web ports in Oracle's firewall.** On the instance's page, open its subnet, then its **Default Security List**, and add two ingress rules: source `0.0.0.0/0`, TCP, destination port `80`, and the same for `443`.
3. **Set it up.** Log in with `ssh -i <the key> ubuntu@<the IP>` and run:
   ```
   curl -fsSL https://raw.githubusercontent.com/donuting/ChessScout/main/deploy/oracle-setup.sh | bash
   ```
   It installs Docker, opens the same ports in the VM's own firewall, clones this repository to `~/chessscout`, and builds and starts the demo. The first build takes several minutes. Then open `http://<the IP>`.
4. **Deploy from GitHub later.** Under the repository's **Settings → Secrets and variables → Actions**, add the secret `DEPLOY_SSH_KEY` (the whole private key file) and the variable `DEPLOY_HOST` (the IP). Then **Actions → Deploy → Run workflow** pulls the latest code on the server and rebuilds it. On the server itself, `~/chessscout/deploy/update.sh` does the same.

The demo runs with [Caddy](https://caddyserver.com) in front of it (see `deploy/compose.yaml`). For HTTPS, point a domain at the IP (a free one from [DuckDNS](https://www.duckdns.org) works), put `SITE_ADDRESS=<the domain>` in `~/chessscout/deploy/.env`, and run `update.sh` again: Caddy gets and renews the certificate itself. `LICHESS_TOKEN=...` in the same file gives a higher Lichess rate limit. Oracle may reclaim an Always Free VM that stays almost idle for a week; upgrading the account to pay-as-you-go stops that, and the free resources stay free. See [The public demo](docs/architecture.md#the-public-demo).

### The static demo

The [live demo](https://donuting.github.io/ChessScout/) is the same page without a server: reports on a few players are made ahead of time, and GitHub Pages serves them. It can't scout anyone new, but it never sleeps and costs nothing.

```
python deploy/static_site.py scout DrNykterstein Fins    # make or refresh reports (needs the ml extra)
python deploy/static_site.py build --out _site           # put the site together (needs only Python)
python -m http.server -d _site                           # look at it on http://localhost:8000
```

The reports are kept in `demo/reports/`. On every push to `main`, the **Static demo** workflow builds the site and publishes it. It needs **Settings → Pages → Build and deployment → Source: GitHub Actions** set once, and GitHub Pages needs the repository to be public (or a paid plan).

## Building the moves table

For larger data, such as the monthly dumps at [database.lichess.org](https://database.lichess.org), `build-table` writes a moves table of Parquet files that DuckDB queries directly. Explore it with choice 4.

```
chessscout build-table lichess_db_standard_rated_2026-10.pgn.zst --out data/moves --workers 4 --max-games 1000000
```

Each game is followed for 20 moves by default (`--max-plies`). Add `--allow-truncated` to read a partly downloaded file, and `--append` to add to an existing table. When it finishes, each month is merged into one sorted file, which makes lookups about 5 times faster. That needs free disk space about the size of the month, and `--no-compact` skips it.

## Picking test players

Predictors are scored on real players' games. `pick-players` picks them at random from a sample of games, 10 from each rating band by default, leaving out bots and anyone with fewer than 5 games in the sample:

```
chessscout pick-players lichess_db_standard_rated_2026-10.pgn.zst --allow-truncated
```

It saves them to `evaluation/players.csv`, so every predictor is tested on the same players. The list in this repository was picked with the default seed from the first 200 MB of the October 2026 dump.

## Evaluating the predictors

`evaluate` scores every baseline predictor on the test players' games, and saves the results in `evaluation/results.json`:

```
chessscout evaluate
```

It needs the population table built as described in [evaluation/README.md](evaluation/README.md), and downloads the pinned games by id the first time (about 20 minutes, then saved in `data/games/`). `--validation` scores the validation moves instead, for tuning, so the test moves stay untouched.

`--network data/nets/net_32x4_full.pt` also scores a network saved by `train`, alone and as what a player's own history leans on (see [Scoring the network](docs/architecture.md#scoring-the-network-against-the-baselines)). It needs the `ml` extra.

`learning-curve` scores the predictors that use a player's history with it cut to their most recent 0, 10, 25, 50, 100, 200 and all games, to show how quickly it pays off (see [The learning curve](docs/architecture.md#the-learning-curve)). It takes the same options, and `--sizes` changes the sizes.

`fine-tune` fine-tunes the network on each test player's earlier moves, at each learning rate and number of passes given, and scores it alone and behind their history (see [Fine-tuning per player](docs/architecture.md#fine-tuning-per-player)). The best setting is `--learning-rates 1e-4 --passes 4 --strengths 2`. `--strengths` tries several strengths for the history behind the fine-tuned network, and `--layers head` fine-tunes only the output layer. It needs the `ml` extra, and takes about 4 minutes per pass. `learning-curve --fine-tune 4 --tuned-strength 2` adds the fine-tuned network to the learning curve, fine-tuned again at each size, with a 95% range for its gain at each. `compare-maia` scores [Maia-2](https://github.com/CSSLab/maia2) on the same moves, beside the network and the fine-tuned network, and blends of them (see [Comparing with Maia-2](docs/writeup.md#comparing-with-maia-2) and [evaluation/README.md](evaluation/README.md#comparing-with-maia-2)). It needs the `maia` extra. Every results file also records calibration: how often moves given each probability were played (see [Calibration](docs/architecture.md#calibration)).

## Exporting training data

`export-training` replays every game in a moves table and writes one example per move played, the position before it and the player's rating, for training a move-prediction network:

```
chessscout export-training --population data/moves_2026-09-01 --out data/training_2026-09-01
```

About 5% of the games are held back in `validation/`, chosen by a hash of each game's id, so the same games are held back on any machine. `--validation-share` changes the share and `--max-games` stops early. See [Training data](docs/architecture.md#training-data-phase-3) for what's in each example and why it's safe to train on.

## Training the neural move predictor

`train` trains a small convolutional network on the exported examples, checking it on the validation games as it goes, and saves it with a JSON report of every check. It needs the `ml` extra (see [Development](#development)):

```
chessscout train --channels 32 --blocks 4 --examples 2000000 --out data/nets/net.pt
```

`--examples 0` uses all of them. On a 2-core CPU, the 32 × 4 network trains on about 1,100 examples a second. See [Training](docs/architecture.md#training) for the results so far.

## Development

Install the package in editable mode with the dev tools, then run the tests and the type checker:

```
pip install -e ".[dev]"
python -m pytest
pyright
lint-imports
```

The neural move predictor needs PyTorch, which is optional. Install the CPU-only build, which is much smaller than the default, with `pip install -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cpu`. Without it, its tests are skipped.

The tests need no game files. They cover command parsing, navigation, edge cases such as missing time controls and unusual PGN headers, and merging of positions. The moves table is also checked against a brute-force count that replays every game on a board. The Lichess download code is tested against a fake server.

`lint-imports` fails if an import breaks the layering described below. All three run on every push and pull request through GitHub Actions (`.github/workflows/ci.yml`), on Python 3.10, 3.11 and 3.12.

### Code layout

The code in `src/chessscout/` is organised in layers, and imports only point downwards. [docs/architecture.md](docs/architecture.md) explains the design and where it's heading, and [docs/handoff.md](docs/handoff.md) sums up where the project stands and what to do next.

| LAYER | ROLE |
| ----- | ---- |
| `interfaces/` | Ways of using the app: the CLI (prompts, commands and all text shown to the user), and the web API and page. |
| `services/` | What the app does: loading and choosing games, exploring positions, scoring predictors, fine-tuning, and scouting a player. |
| `ingest/` | Getting games and opening names in: PGN files (plain or `.zst`), the Lichess API and its cache. |
| `storage/` | The moves table: Parquet files, written and queried with DuckDB. |
| `models/` | Move predictors behind one `Predictor` interface: so far the uniform, popularity and player-history baselines, which can back off to one another. They don't read storage themselves; services hand them what they need. |
| `domain/` | Core chess concepts: games, results and position identity. |

## Roadmap

The goal is an opponent scout: enter a Lichess username, and see what that player is likely to play and where they underperform, with an honest measure of confidence.

- [x] **Foundation:** installable package, works from a fresh clone, position-based statistics.
- [x] **Data pipeline:** a Parquet moves table built from Lichess database files, queried with DuckDB, which the explorer runs on.
- [x] **Baselines:** on 31,554 test moves of 45 players, a player's own history blended with popularity predicts their move 45.7% of the time, against 30.5% for popularity alone (+15.2 points, 95% range +12.4 to +17.8). See [Phase 2 results](docs/architecture.md#phase-2-results).
- [x] **Neural model:** a small network trained on 12.1M positions, as the prior a player's own history leans on, predicts their move 59.7% of the time on the same test moves, against 45.7% with popularity (+14.0 points, 95% range +13.2 to +14.9). In moves 6-10 it more than doubles top-1, from 20.9% to 46.4%. See [Scoring the network](docs/architecture.md#scoring-the-network-against-the-baselines).
- [x] **Personalisation:** the network fine-tuned on each player's own earlier games, behind their history, predicts their move 64.6% of the time on the same test moves, against 59.7% with the untuned network (+4.9 points, 95% range +3.7 to +6.3). In moves 6-10, top-1 goes from 46.4% to 53.1%. On validation, 50 games were enough to match what the untuned network got with all of a player's games. See [Fine-tuning on the test moves](docs/architecture.md#scoring-fine-tuning-on-the-test-moves).
- [x] **Product:** a scouting report, an API and a web page, with a static demo on GitHub Pages. Stockfish evaluates each game's position after moves 12 and 30, so each weak or strong spot says whether the opening or the later game is the reason, and each colour's score splits by phase. See [The scouting report](docs/architecture.md#the-scouting-report-phase-5).
- [x] **Write-up:** [docs/writeup.md](docs/writeup.md).
