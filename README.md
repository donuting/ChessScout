# ChessScout

Know a player's openings before the game starts. Enter a Lichess username and ChessScout shows what that player is likely to play and where they lose points.

**Live site:** [chessscout.duckdns.org](https://chessscout.duckdns.org/): scout anyone on Lichess.

**Static demo:** [donuting.github.io/ChessScout](https://donuting.github.io/ChessScout/): ready-made reports on a few strong players (always available).

**Background:** [docs/writeup.md](docs/writeup.md) covers the problem, the method, and the results. [docs/architecture.md](docs/architecture.md) covers the design.

| Home | Scouting report | Documentation |
|---|---|---|
| [![The Home page: a username box, and a board with Fins's likeliest first moves](docs/screenshots/home.png)](docs/screenshots/home.png) | [![Fins's report as White: headline numbers, where their points go, the board and their likely moves](docs/screenshots/report.png)](docs/screenshots/report.png) | [![The Research page: the write-up with its contents and headline results](docs/screenshots/research.png)](docs/screenshots/research.png) |

## Background

Preparing for an opponent means reading their games, and an active player has thousands of them. An opening explorer shows what someone has played. ChessScout predicts what they are likely to play next, even in positions they have rarely reached, and shows where they lose points.

## What a report shows

- **Likely moves**, on a board you can step through, with arrows sized by probability.
- **Weak and strong spots:** lines where they score clearly worse or better than their rating predicts, with 95% ranges.
- **Why:** a chess engine shows whether the opening is the problem or the points are lost later.

## Results

A predictor is scored on how often it names the move a player actually made, on 31,554 moves from the later games of 45 players, which it never saw.

| PREDICTOR | ACCURACY |
| --------- | -------- |
| Popularity (the most common move) | 30.5% |
| Player's history + popularity | 45.7% |
| Player's history + neural network | 59.7% |
| Player's history + network fine-tuned on that player | **64.6%** |

## How it works

1. **Download** the player's recent games from the Lichess API, cached so later reports only fetch new ones.
2. **Fine-tune** a small neural network, trained on 12 million positions, on that player's moves.
3. **Evaluate** their positions with Stockfish after moves 12 and 30.
4. **Report** a tree of their likely moves, scored against what both players' ratings predicted.

**Built with** Python, PyTorch, FastAPI, DuckDB, Parquet and plain JavaScript, packaged with Docker, with CI and the static demo on GitHub Actions.

## Design

- **Honest evaluation.** Each player's games are split by date: learned from, tuned on, then tested on the latest.
- **Cheap to run.** The network is about 350 KB and fine-tunes on a CPU.
- **Layered code.** Imports only point downwards, and CI fails if one doesn't.
- **Slow work off the request.** Reports are built by a background worker: the page asks for one, follows its progress, and gets a cached result for 6 hours.
- **Tested.** Tests and type checks run on every push.

## Code

| FOLDER in `src/chessscout/` | ROLE |
| --------------------------- | ---- |
| `interfaces/` | The web page, API and commands |
| `services/` | Fine-tuning, evaluation and scouting reports |
| `models/` | Move predictors behind one interface |
| `ingest/` | Reading game files and the Lichess API |
| `storage/` | The moves table (Parquet, queried with DuckDB) |
| `domain/` | Games, results and positions |

## Run it locally

With Python 3.10 or newer:

```
git clone https://github.com/donuting/ChessScout.git
cd ChessScout
pip install -e ".[dev,ml,web]" --extra-index-url https://download.pytorch.org/whl/cpu
chessscout serve      # then open http://127.0.0.1:8000
python -m pytest      # run the tests
```

Install [Stockfish](https://stockfishchess.org) to include the engine's explanations.
