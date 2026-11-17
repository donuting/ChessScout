# Handoff: where ChessScout stands, and what to do next

This is for whoever picks the project up next, person or agent. It sums up what was built in Phases 0 to 2, how to get a working setup, what to watch out for, and a plan for Phase 3. [architecture.md](architecture.md) has the full design and every measurement. This document points into it rather than repeating it.

Written on 15 November 2026, at commit `453e363` on branch `phase-2-test-data`. PRs #1 to #6 are merged into `main`. The last commit, step 4 of Phase 2, still needs pushing and a PR.

## The goal

ChessScout is becoming an **opponent scout**: enter a Lichess username, and see what that player is likely to play in the opening and where they do badly, with an honest measure of confidence. It started as a small opening explorer (ChessOpeningAnalyzer). The owner is revamping it, one phase at a time, into a project for ML and software engineering job applications.

| Phase | What | State |
| ----- | ---- | ----- |
| 0 | Foundation: installable package, fresh-clone fixes, identical positions merged | Done |
| 1 | Data pipeline: Lichess dumps into a Parquet moves table, queried with DuckDB | Done |
| 2 | Baselines, scored on a split by date | Done |
| 3 | A neural model that predicts human moves | **Next** |
| 4 | Personalisation: adapt the model to one player from few games | |
| 5 | Product: FastAPI and a web UI, with a public demo. Maybe an LLM layer that explains a report in words | |
| 6 | Write-up | |

**The headline so far.** On 31,554 test moves of 45 players, a player's own history blended with popularity names their move 45.7% of the time, against 30.5% for popularity alone: +15.2 points, with a 95% range of +12.4 to +17.8. In moves 1-5 it reaches 70%. In moves 6-10 every baseline is weak (21% at best), and that is the gap Phase 3 should close. See [Phase 2 results](architecture.md#phase-2-results).

## Working with the owner

- **Step by step.** Each phase is split into numbered steps. Propose a plan first, build one step, show measured results, then wait for a go-ahead. Each step usually becomes one branch and PR.
- **Never add attribution** (no "Co-Authored-By" lines, no "Generated with" footers) to commits or PR text. The owner opens and merges PRs themselves.
- **Commit only when asked.** Use a short summary line, then a body with grouped bullets, written so a reader who wasn't there understands why. See `git log` for the style.
- **They are new to ML.** They know RAG and roughly how LLMs are trained, but not the algorithms behind them. Explain new ML ideas plainly (what log loss is, why the split is by date, what a bootstrap is) rather than assuming them. They want the project to stand out without being overly hard.
- **Measured claims only.** Every speed-up and result in the docs was measured, with the conditions written down. Keep that up: it's a large part of what makes the project credible.
- **Ask before downloading** large files, such as dump slices. Disk space is tight (see below).

## Getting set up

```
git clone https://github.com/donuting/ChessOpeningAnalyzer
cd ChessOpeningAnalyzer
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest                # 429 tests, about a minute
pyright
lint-imports
```

All three checks run in GitHub Actions on Python 3.10 to 3.12. If `pyright` reports missing imports such as `chess`, it isn't finding the virtual environment: run `pyright --pythonpath .venv\Scripts\python.exe`.

**The development machine** runs Windows 10, with 2 physical cores and 7.8 GB of memory, and is often low on both memory and disk. On 15 November it had about 6 GB of disk free. That limits training to small models on the CPU, so plan for it.

### Data, and how to get it back

Nothing under `data/` is in git. On the development machine it holds:

| Folder | Size | What | To rebuild |
| ------ | ---- | ---- | ---------- |
| `data/moves_2026-09-01/` | 514 MB | Population table: 648,377 games from midnight to 8 am UTC on 1 September 2026, first 20 plies | See [evaluation/README.md](../evaluation/README.md): download the first 200 MB of the September dump with `curl -r`, then `chessscout build-table` (about 50 minutes) |
| ~~`data/moves_2026-10-01/`~~ | 512 MB | The same for 1 October. Deleted on 17 November to free disk: `evaluate` doesn't need it, and some test players' validation games start before 1 October, so it isn't safe training data for them either | The same, with the October dump |
| `data/games/` | 39 MB | Downloaded Lichess games: each test player's history, plus the pinned games by id | `chessscout evaluate` downloads them again (about 20 minutes) |

The dump slices themselves (`.pgn.zst`) were deleted after the tables were built. `evaluation/players.csv` (the 50 test players) and `evaluation/games.csv` (the 23,350 games used, by id) are in git, so `chessscout evaluate` reproduces the Phase 2 results exactly.

## What exists

The code is in layers, and `lint-imports` enforces that imports only point down:

```
interfaces/   cli: the interactive explorer, and build-table, pick-players, evaluate
services/     explorer, games, table_builder, evaluation, evaluation_players, evaluation_report
ingest/  storage/  models/      side by side; none imports another
domain/       Game, Result, position_key and position_hash
```

`models/` must not import `storage/`. A model that needs counts gets them through the `MoveCounts` interface in `models/base.py`, and `services/evaluation.py` hands it `TableCounts`, an adapter over the moves table.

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

**The evaluation rules**, which Phase 3 must follow too, so its numbers can be compared:

- Each player's games are sorted by date: the earliest 70% for learning, the next 15% for tuning (validation), and the latest 15% for testing.
- Nothing learns from games after the ones it predicts. Popularity only counts games before the player's validation games (`played_before`). Players whose validation games start before the population sample ends are left out (`after_population`), which leaves 45 of 49.
- Tune on `--validation` only. Score the test moves once, at the end. They have been scored once so far, for the Phase 2 results.
- Examples are the player's own moves in the first 20 plies, stopping where a game returns to a position it already reached.

## Gotchas found along the way

- **Lichess changed its `Site` header** to `lichess.org/game/<id>`. The reader now takes the id from `GameId` first. Before that fix, downloaded games had no ids.
- **DuckDB needs `pytz`** to return time-zone-aware datetimes. `latest_played_at` asks for epoch seconds instead, rather than adding a dependency.
- **`zstandard`'s stream reader doesn't notice a truncated file.** `_ZstdReader` in `ingest/pgn.py` does. Pass `--allow-truncated` for partial downloads.
- **Python patch scripts in bash heredocs** have mangled `\n` escapes more than once. Prefer the Edit tool for code containing escapes.
- **The dump slices cover only the early hours of the 1st** (midnight to 8 am UTC), so they lean towards players in the Americas and Asia. Fine for baselines, but worth knowing.
- **Parallel `build-table --workers` was slower** on the 2-core development machine, probably because of memory pressure. Untested on a bigger machine.
- **`evaluate` takes about 10 minutes**, mostly repeated table lookups: a predictor that leans on another asks for its prior's counts again. Caching each player's popularity lookups would make it a few minutes.
- **Git warns that LF will become CRLF** on every commit, on Windows. It's harmless.

## Next: Phase 3, a neural move predictor

**The aim:** a model that predicts a human's move from the position and their rating, by generalising from similar positions rather than looking up the identical one. That is what the baselines can't do, so the test is whether it beats them in moves 6-10, where the best baseline gets 20.9% top-1. Overall, the targets are popularity (30.5% top-1, 2.54 log loss) on its own, and the blend (45.7%, 2.05) once it's combined with the player's history.

Prior work to read first: **Maia** (McIlroy-Young, Sen, Kleinberg and Anderson, *Aligning Superhuman AI with Human Behavior: Chess as a Model System*, KDD 2020) trained networks on Lichess games for each rating band, and predicted human moves far better than chess engines did. Phase 3 is a small, honest version of that, and Phase 4's personalisation follows their later work on individual players. Say clearly in the write-up what is borrowed.

### Suggested steps

1. **Training data.**
   - **Positions:** export training positions and their moves from the population data, only from games before the test players' validation games. The September slice works, and more slices help: coverage nearly doubled with 6.5 times the data.
   - **Rebuild boards:** the moves table stores position hashes, not boards. Group rows by `game_id`, order them by `ply`, and replay the moves. Or read the PGN slice again with `ingest/pgn.py`.
   - **Storage:** save the examples compactly (NumPy or Parquet). Note how many positions fit in memory on the development machine.
   - **Sizing:** a few million positions is a realistic start.
2. **Encoding and model.**
   - **The board:** 12 planes of 8×8 (one per piece type and colour), plus side to move, castling rights and the rating as inputs.
   - **The output:** a probability for each move, from a fixed list of every possible move, as Maia and Leela do with about 1,858 entries, or simply from-square × to-square. Only legal moves count, so mask out the illegal ones before the softmax.
   - **Where it goes:** a small convolutional network in PyTorch, in `models/neural.py`, implementing `Predictor` like the baselines.
   - **Dependency:** add PyTorch as an optional extra (`pip install -e ".[ml]"`), so the core app and CI stay light. Tests for the model can be skipped when it isn't installed.
3. **Training.**
   - **Where:** a `chessscout train` command, or a service with a thin command over it.
   - **Validation:** use positions held back from training, from the population data and not from the test players.
   - **Measure:** record training time, model size and validation loss, as with every other measurement.
   - **Hardware:** plan for the CPU; a GPU is unlikely to be available.
4. **Evaluate and combine.**
   - **Score it:** run `chessscout evaluate` with the network as another predictor, first on `--validation`.
   - **Combine it:** use the network as the prior that player history leans on, in place of popularity, and tune the strength on validation.
   - **Final run:** score the test moves once, and record the results beside Phase 2's, by stage and by rating band.
   - **Report the range:** give the difference from the best baseline with its 95% range from `evaluation_report.difference`.

### Smaller things worth doing on the way

- Cache popularity lookups per player in `evaluate`, as above.
- Consider a token for faster Lichess downloads (`LICHESS_TOKEN`; the speed with one isn't measured yet).
- The 2400+ band has only 6 test players. Adding reserve picks per band, drawn in the same random order, would balance it.
- Open questions are listed at the end of [architecture.md](architecture.md#open-questions-for-phase-1).
