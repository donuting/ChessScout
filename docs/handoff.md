# Handoff: where ChessScout stands, and what to do next

This is for whoever picks the project up next, person or agent. It sums up what was built in Phases 0 to 3, how to get a working setup, what to watch out for, and a plan for Phase 4. [architecture.md](architecture.md) has the full design and every measurement. This document points into it rather than repeating it.

Written on 18 November 2026, at commit `e5c65f5` on branch `phase-3-training-data`, which is pushed. PRs #1 to #7 are merged into `main`. Phase 3 still needs a PR.

## The goal

ChessScout is becoming an **opponent scout**: enter a Lichess username, and see what that player is likely to play in the opening and where they do badly, with an honest measure of confidence. It started as a small opening explorer (ChessOpeningAnalyzer). The owner is revamping it, one phase at a time, into a project for ML and software engineering job applications.

| Phase | What | State |
| ----- | ---- | ----- |
| 0 | Foundation: installable package, fresh-clone fixes, identical positions merged | Done |
| 1 | Data pipeline: Lichess dumps into a Parquet moves table, queried with DuckDB | Done |
| 2 | Baselines, scored on a split by date | Done |
| 3 | A neural model that predicts human moves | Done |
| 4 | Personalisation: adapt the model to one player from few games | Done |
| 5 | Product: FastAPI and a web UI, with a public demo, and Stockfish evaluations that say why a spot happens and where the points go | Done |
| 6 | Write-up: [writeup.md](writeup.md) | Drafted |

**Phase 4's result.** Fine-tuning the network on each player's own earlier games, with their history in front, names their move **64.6%** of the time on the same test moves: **+4.9 points** over player history + network (95% range +3.7 to +6.3). In moves 6-10, top-1 goes from 46.4% to 53.1%. On validation, 50 games were enough to match what the untuned network got with all of a player's games. See [Scoring fine-tuning on the test moves](architecture.md#scoring-fine-tuning-on-the-test-moves). The Phase 4 plan below is kept as a record; every step of it is done.

**Phase 3's headline.** On 31,554 test moves of 45 players, a player's own history leaning on a small neural network names their move **59.7%** of the time. Phase 2's best, the same history leaning on popularity, got 45.7%: **+14.0 points**, with a 95% range of +13.2 to +14.9. Popularity alone gets 30.5%. The gain is in moves 6-10, where top-1 goes from 20.9% to 46.4%. In moves 1-5 it reaches 72.7%, mostly from the player's own history. See [Scoring the network](architecture.md#scoring-the-network-against-the-baselines).

## Working with the owner

- **Step by step.** Each phase is split into numbered steps. Propose a plan first, build one step, show measured results, then wait for a go-ahead. Each phase usually becomes one branch and PR.
- **Never add attribution** (no "Co-Authored-By" lines, no "Generated with" footers) to commits or PR text. The owner opens and merges PRs themselves.
- **Commit only when asked.** Use a short summary line, then a body written so a reader who wasn't there understands why. See `git log` for the style.
- **They are new to ML.** They know RAG and roughly how LLMs are trained, but not the algorithms behind them. Explain new ML ideas plainly (what log loss is, why the split is by date, what a bootstrap is, what fine-tuning does) rather than assuming them. They want the project to stand out without being overly hard.
- **Measured claims only.** Every speed-up and result in the docs was measured, with the conditions written down. Keep that up: it's a large part of what makes the project credible.
- **Ask before downloading** large files, such as dump slices.

## Getting set up

```
git clone https://github.com/donuting/ChessOpeningAnalyzer
cd ChessOpeningAnalyzer
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest                # 476 tests, about a minute
pyright
lint-imports
```

The `ml` extra (PyTorch and NumPy) is only needed for the network. The extra index installs the CPU-only build of PyTorch, about 550 MB instead of several GB. Without it, the network's tests are skipped. All three checks run in GitHub Actions on Python 3.10 to 3.12, plus a job with PyTorch on 3.12. If `pyright` reports missing imports such as `chess`, it isn't finding the virtual environment: run `pyright --pythonpath .venv\Scripts\python.exe`.

**The development machine** runs Windows 10, with 2 physical cores and 7.8 GB of memory, and no GPU. It reaches about 29 billion operations per second in training, which is what limits the network's size (see [The network](architecture.md#the-network)). Disk space has been tight: on 18 November about 22 GB was free, after a cleanup.

### Data, and how to get it back

Nothing under `data/` is in git. On the development machine it holds:

| Folder | Size | What | To rebuild |
| ------ | ---- | ---- | ---------- |
| `data/moves_2026-09-01/` | 514 MB | Population table: 648,377 games from midnight to 8 am UTC on 1 September 2026, first 20 plies | See [evaluation/README.md](../evaluation/README.md): download the first 200 MB of the September dump with `curl -r`, then `chessscout build-table` (about 50 minutes) |
| `data/training_2026-09-01/` | 122 MB | 12,123,100 training and 636,640 validation examples, exported from the table above | `chessscout export-training` (17 minutes) |
| `data/nets/` | 1 MB | Trained networks and their reports. `net_32x4_full.pt` is the one scored in Phase 3 | `chessscout train --examples 0 --validate-every 1000 --out data/nets/net_32x4_full.pt` (2 hours) |
| `data/games/` | 39 MB | Downloaded Lichess games: each test player's history, plus the pinned games by id | `chessscout evaluate` downloads them again (about 20 minutes) |

The October table was deleted on 17 November: nothing needs it, and some test players' validation games start before 1 October, so it isn't safe training data. The dump slices themselves (`.pgn.zst`) were deleted after the tables were built. `evaluation/players.csv` (the 50 test players) and `evaluation/games.csv` (the 23,350 games used, by id) are in git, so `chessscout evaluate` reproduces the results. A retrained network will differ slightly, as training on the CPU isn't exactly repeatable.

## What exists

The code is in layers, and `lint-imports` enforces that imports only point down:

```
interfaces/   cli: the interactive explorer, and build-table, pick-players, evaluate, export-training, train
services/     explorer, games, table_builder, evaluation, evaluation_players, evaluation_report,
              training_data, training
ingest/  storage/  models/      side by side; none imports another
domain/       Game, Result, position_key and position_hash
```

`models/` must not import `storage/`. A model that needs counts gets them through the `MoveCounts` interface in `models/base.py`, and `services/evaluation.py` hands it `TableCounts`, an adapter over the moves table. PyTorch is only imported by `models/neural.py`, `services/training.py` and their tests, and the CLI imports those lazily, so the app works without it.

**Main pieces, by phase:**

- **Phase 0:**
  - an installable `src/` package with a `chessscout` command;
  - bundled opening names;
  - positions identified by position, not by move order, so transpositions merge.
- **Phase 1:**
  - `ingest/pgn.py` reads plain and `.zst` PGN quickly, keeps titles, skips variants, and reports truncated files;
  - `ingest/lichess.py` downloads a user's games and keeps them up to date, fetching only what's new, and can download games by id;
  - `storage/moves_table.py` holds the moves table: one row per position per game, as Parquet partitioned by month and sorted by Zobrist hash, queried with DuckDB;
  - `build-table` builds it, and the explorer runs on it.
- **Phase 2:**
  - `models/base.py` has the `Predictor` interface: given a position and who's to move, return a probability for every legal move;
  - `models/baselines.py` has the baselines: uniform, popularity, and player history, each of which can lean on a broader predictor as its prior;
  - `services/evaluation.py` splits each player's games by date, takes their moves as examples, and scores top-1, top-3, log loss and coverage;
  - `services/evaluation_players.py` picks the test players, fetches and pins their games, and holds the tuned settings and `baseline_predictors`;
  - `services/evaluation_report.py` pools results across players and gives 95% ranges by resampling players;
  - the `pick-players` and `evaluate` commands drive it all.
- **Phase 3:**
  - `models/encoding.py` stores a board as eight 64-bit masks plus side to move, castling and en passant, and rebuilds it;
  - `storage/training_examples.py` writes and reads training examples as Parquet, and `MovesTable.games` replays the table game by game;
  - `services/training_data.py` (`export-training`) writes one example per move played, holding back 5% of games for validation by a hash of their id;
  - `models/neural.py` has the network: 18 input planes seen from the mover's side, a residual CNN, and a score for every from-square × to-square, softmaxed over the legal moves. `NeuralPredictor` implements `Predictor`;
  - `services/training.py` (`train`) trains it with AdamW and cosine decay, checking on validation positions and saving after every check;
  - `evaluate --network` scores a network alone and as the prior player history leans on (`network_strength`, tuned to 0.5).

**The evaluation rules**, which Phase 4 must follow too, so its numbers can be compared:

- Each player's games are sorted by date: the earliest 70% for learning, the next 15% for tuning (validation), and the latest 15% for testing.
- Nothing learns from games after the ones it predicts. Popularity only counts games before the player's validation games (`played_before`). The network was trained only on the September sample, and players whose validation games start before the sample ends are left out (`after_population`), which leaves 45 of 49.
- Tune on `--validation` only. Score the test moves once, at the end. They have been scored three times so far: once each for Phases 2, 3 and 4.
- Examples are the player's own moves in the first 20 plies, stopping where a game returns to a position it already reached.

## Gotchas found along the way

- **`evaluate --validation` overwrites `evaluation/results.json`** unless given `--out`. That file holds the committed test results, so tuning runs should write elsewhere.
- **A stopped training run can't be resumed.** `train` saves the network at every check but not the optimiser's state, so a stopped run starts again. Suspended processes also die when the Claude session that started them ends. Keep the machine awake for long runs.
- **Training speed varies by up to 25%** with what else the machine is doing. The full run took 0.60 s per batch, against 0.79 to 0.98 s in the timing runs.
- **Lichess changed its `Site` header** to `lichess.org/game/<id>`. The reader now takes the id from `GameId` first.
- **DuckDB needs `pytz`** to return time-zone-aware datetimes. `latest_played_at` asks for epoch seconds instead, rather than adding a dependency. DuckDB's progress bar is turned off, as it mixes into command output.
- **`zstandard`'s stream reader doesn't notice a truncated file.** `_ZstdReader` in `ingest/pgn.py` does. Pass `--allow-truncated` for partial downloads.
- **Python patch scripts in bash heredocs** have mangled `\n` escapes more than once. Prefer the Edit tool for code containing escapes.
- **The dump slices cover only the early hours of the 1st** (midnight to 8 am UTC), so they lean towards players in the Americas and Asia.
- **Parallel `build-table --workers` was slower** on the 2-core development machine, probably because of memory pressure.
- **`evaluate` takes about 9 minutes**, mostly repeated popularity lookups. The network adds little to that.
- **Git warns that LF will become CRLF** on every commit, on Windows. It's harmless.
- **Closing the laptop's lid sleeps it**, even while the session keeps it awake, and a run pauses until it wakes. Commands now print each line as it comes, so a run's progress shows in its log file.

## Next: Phase 4, personalisation

**The aim:** adapt predictions to one player from the games they've played, and measure how much that helps as a function of how many games there are. The current best already uses a player's history, but only by counting their moves in identical positions, which is why it adds little in moves 6-10 (42.5% for the network alone, 46.4% with history). A model that learns a player's *style* could generalise from their earlier games to positions they haven't reached before. The target is player history + network: 59.7% top-1 and 1.36 log loss on the test moves, 59.3% and 1.405 on validation.

Prior work to read first: **McIlroy-Young, Sen, Kleinberg and Anderson**, *Learning Models of Individual Behavior in Chess* (KDD 2022), which fine-tuned Maia on individual players' games and could tell players apart from their moves. They used players with thousands of games; the test players here have up to 500, so up to about 350 to learn from. Say clearly in the write-up what is borrowed, and that this is a much smaller version.

### Suggested steps

1. **A learning curve for what exists.**
   - **What:** score player history + network on the validation moves when each player's history is cut to their most recent 10, 25, 50, 100 and all of their training games.
   - **Why:** it shows how quickly a player's history pays off, and it is the curve a personalised model has to beat. A scout is most useful on players with few games.
2. **Fine-tune the network per player.**
   - **What:** for each player, copy the network and train it for a few passes on that player's own training moves only (a few thousand at most), with a small learning rate. On the CPU this takes seconds per player.
   - **Settings:** tune the learning rate and number of passes once for all players, on the validation moves. Too much and it memorises; too little and it changes nothing. Freezing all but the last layers is a cheaper version worth comparing.
   - **Where:** a service in `services/` that returns a `NeuralPredictor` for one player, so `evaluate` can score it like the rest.
3. **Combine and compare.**
   - **What:** score the fine-tuned network alone and behind player history, with the history strength tuned again, against player history + network, overall, by stage, by rating band and along the learning curve.
4. **Final run.** Score the test moves once, and report the difference from player history + network with its 95% range from `evaluation_report.difference`.

If fine-tuning doesn't help, that is a result worth reporting too. A cheaper alternative is to learn a handful of numbers per player, such as how strongly they follow the network (a temperature) or a bias towards the moves they favour.

### Smaller things worth doing on the way

- Make `evaluate --validation` write to its own file by default, so it can't overwrite the test results.
- Cache popularity lookups per player in `evaluate`, which would cut it to a few minutes.
- Let `train` resume a stopped run, by saving the optimiser's and schedule's state with the network.
- **More data:** the network was still improving at the end of its one pass, so a second month of games (before the test players' validation games) or a second pass would likely help. A bigger network costs more time on this CPU than it is likely to gain.
- ~~**Calibration**~~: done. First-choice probabilities are off by about 2 points on average, slightly overconfident. See [Calibration](architecture.md#calibration).
- The 2400+ band has only 6 test players. Adding reserve picks per band, drawn in the same random order, would balance it.
- Open questions are listed at the end of [architecture.md](architecture.md#open-questions-for-phase-1).
