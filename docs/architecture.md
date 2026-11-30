# Architecture

This document describes ChessScout's design and why. Phase 1 is complete: the layers are in place, and the explorer runs on the moves table. Decisions marked **to validate** rest on assumptions that need measuring in Phase 1.

## What we're building

ChessScout takes a Lichess username and reports what that player is likely to play and where they underperform, with a measure of confidence. It needs to:

- Filter move statistics by player, colour, rating, time control and date.
- Train and evaluate models on far more games than fit in memory.
- Serve the same logic through a CLI now and a web API later.

## Design rules

1. **Dependencies point one way.** See [Layers](#layers). CI enforces this with `import-linter`.
2. **The moves table is the source of truth.** Anything else, such as aggregates, is derived from it and can be rebuilt.
3. **Interfaces hold no logic.** If the CLI and the API would both need something, it belongs in `services/`.
4. **Add structure when a phase needs it.** No empty folders, and no abstract class with only one implementation.

We are deliberately not using microservices, a dependency-injection framework, or a message queue. This is one deployable application with clean internal boundaries.

## Layers

```
interfaces/    cli, later the web API       no logic, only calls services
    |
services/      explorer, scouting report    what the app does
    |
ingest/        PGN parsing, Lichess client  getting games in
storage/       DuckDB and Parquet           reading and writing the table
models/        predictors                   baselines, later neural
    |
domain/        Game, Result, position key   imports nothing of ours
```

A module may import from layers below it, never from above. `ingest/`, `storage/` and `models/` sit side by side and don't import each other. `services/` combines them.

**Where a new function goes:**

| The function... | Layer |
| ------ | ----- |
| Is true of chess regardless of this app | `domain/` |
| Talks to the outside world to get games | `ingest/` |
| Contains SQL or knows about file layout | `storage/` |
| Produces a move prediction | `models/` |
| Answers a question a user would ask | `services/` |
| Parses input or formats output | `interfaces/` |

## Offline and online paths

Training and serving are separate paths with different needs. They share only `domain/` and the `Predictor` interface.

```
Offline (batch):  Lichess dumps -> moves table -> training -> evaluation -> saved model
Online (per player): username -> fetch new games -> update their cache -> load saved model -> report
```

`Predictor` is a small interface: given a position and context, return a probability for each move. A popularity baseline and a neural model both implement it, so they are scored by the same evaluation code.

A predictor that needs counts from the moves table gets them through `MoveCounts`, a one-method interface defined in `models/`. `services/` passes in an adapter over the table, and tests pass a dictionary. So `models/` never imports `storage/`, and the import check enforces it.

## Data model

### Moves table

Each row is one position in one game, and the move played from it. Implemented in `storage/moves_table.py`.

| Column | Notes |
| ------ | ----- |
| `game_id` | Lichess's id, or one derived from the game's contents |
| `ply` | How many moves were played before this position |
| `position_hash` | The position (see [Position identity](#position-identity)) |
| `move` | The move played from it. Empty on a game's last row: where it ended, or where we stopped reading |
| `previous_hash` | The position before, so "how many moves lead here" is a single lookup |
| `color`, `player`, `rating` | The side to move, and that player's name and rating |
| `time_control`, `increment` | In seconds |
| `played_at` | Used for time-based train/test splits |
| `result` | `white`, `black`, `draw`, or empty |
| `is_repeat` | True from the first position the game had already visited |
| `month` | The partition, from `played_at` (`unknown` without a date) |

The last row of each game makes "games that reached this position" a plain count: every row at a position is one game that got there.

**Counting rule:** a game counts once per position. Queries leave out rows with `is_repeat`, so playrates can't pass 100%. The rows stay available for models that want the full game.

This differs from the in-memory graph the explorer used before, in one case. When a move returns a game to a position it already visited, the table still counts that move from the position it was played in, while the graph dropped it. The move really was played there, and positions are still counted once. Tests check the table against a brute-force replay of every game.

A `max_plies` filter follows games for fewer moves than were stored: positions count up to that ply, and moves before it.

Clock times may be added in Phase 3 if a model needs them.

### Position identity

Positions are stored as a 64-bit Zobrist hash (`chess.polyglot.zobrist_hash`). It is compact, fast to compare, and works for grouping and filtering.

**Known difference from our current key:** the hash counts an en passant capture as available even when it's illegal because the capturing pawn is pinned, while our EPD key does not. We confirmed this with a test position. In those rare cases one position splits into two entries, slightly under-counting it but never giving a wrong result for the entries themselves. We accept this.

**Collisions:** with 64 bits, two different positions sharing a hash is very unlikely at the scale we expect, and would only blend the stats of two positions. We accept this too.

### Why a table instead of an in-memory graph

The graph precomputes counts for one fixed set of filters. Each new filter (player, colour, rating) would multiply the counts stored on every position. With a table, a filter is a `WHERE` clause. The graph also has to fit in memory, which the Lichess dumps won't.

Until Phase 1, the explorer used such a graph. Its rules carried over: position identity, merging of move orders, and counting a game once per position.

## Trade-offs of this design

### Concurrent writes

DuckDB is built for analytical queries, not many simultaneous writers. **This doesn't affect us for now, because we have no live write path:**

- Population data is written by a single batch job, into Parquet files that are never modified afterwards. Any number of processes can read them.
- A scouted player's games are cached in their own file, written by the one job fetching that player. They never go into the shared dataset.

Background fetches in Phase 5 will need transactional job status and a request queue (see [A scouted player](#a-scouted-player-online)). Those go in SQLite or Postgres as a separate small store, which we won't add until then.

### Partitioning

The dataset is partitioned by month (`month=2026-11/`), which matches how Lichess publishes its dumps and suits time-based splits. New months only add files.

**Partitioning alone won't make our main query fast.** "What is played from this position?" usually spans every month, so no partition can be skipped. What helps is sorting rows by `position_hash`, so DuckDB can skip row groups using Parquet's min/max statistics. Parquet has no indexes, so this sort order takes their place.

**Measured on the 648,323-game slice** (13.4 million rows, 520 MB, one month):

| Lookup: moves from a position | Shuffled rows | Sorted within each of 13 files | One sorted file |
| ----------------------------- | ------------- | ------------------------------ | --------------- |
| Starting position (647,308 games) | 429 ms | 208 ms | |
| A position from one game, at ply 18 | 286 ms | 172 ms | |
| After 1. e4, 180-second games rated 1500 to 1800 | 795 ms | 253 ms | |

Sorting each file halves lookup time. But each file still covers every hash, so a lookup reads a row group from each one. On 4 of the files (4.1 million rows), merging them into one sorted file took lookups from 88 to 123 ms down to 18 to 21 ms, whichever the position. So `build-table` finishes by merging each month into one sorted file (`storage.moves_table.compact`). Caching Parquet metadata between queries saved another 25% (204 to 153 ms), so queries do that too.

Compaction rewrites a month, so it needs free disk space about the size of that month's files. Appending more games later adds unsorted files, until the next compaction.

We won't partition by rating tier at first. Combined with months, it multiplies the number of small files, and it only helps queries that filter on rating. We'd revisit this if measurements show a need.

Queries over the whole population can use a derived aggregate table of counts by position, move, rating band, time-control band and month. At about 20 ms per lookup, we don't need one for the explorer. Phase 2 may, as training reads far more positions than a person browsing.

### Walking variations

Moving from pointers to SQL makes deep traversal more expensive, but the main use cases mostly avoid it:

- **Transpositions need no traversal.** Move orders that reach the same position share a hash, so a single lookup covers them all.
- **`ls` and `stats` are single-position lookups.** They need the current position's hash, and they can compute the next one in Python using the move.
- **`tree` fetches one level at a time** from Python: a single query returns the moves from every position at that depth, then Python works out the next level's positions. Each position's moves are written once, with an optional depth limit. On the 100,000-game table this took a depth-2 tree from the start (673 lines) from 5.7 s, asking for one position at a time, to 0.3 s, and a depth-3 tree after 1. e4 c5 (1,789 lines) from 14.2 s to 0.5 s, with identical output. Without a depth limit, a tree still follows every game to the end, so on a large table give it a depth. We'll use recursive SQL only if this proves too slow in practice.

## Speed limits

The offline and online paths are limited by different things, so they get different fixes. All figures below were measured on 2026-11-12, on one core of a 4-core development machine, with `python-chess` 1.11.

### What we measured

**A month of Lichess data.** The October 2026 dump is 31 GB compressed. Its first 200 MB holds 648,323 games, all played on 1 October, so the whole month is roughly 96 million games if the rest of the file is similar. Nearly every game has clock times (99.7%) and both players' ratings. The median game lasts 63 plies.

| Step, on 20,000 games from the dump | Games per second |
| ----------------------------------- | ---------------- |
| Decompress and scan the text, without parsing | 30,075 |
| Current reader (`ingest/pgn.py`: every move parsed and written in SAN) | 169 |
| Opening parser: a `python-chess` visitor that only works out the first 20 plies | 445 |
| Opening parser, plus a Zobrist hash per position | 202 |
| Opening parser, plus a Zobrist hash computed on the parser's own board | 212 |
| Opening parser, plus hashing with a `(parent hash, move)` cache | 273 |

The cache hit rate was 34% over these 20,000 games, and should rise with more games as common openings repeat. Decompression is not a bottleneck. Per move, writing SAN and hashing cost about as much as parsing, which is why the cache helps.

**Downloads.** Fetching the 200 MB took 96 seconds, about 2.2 MB/s on this connection, so a whole month would take about 4 hours. Downloading the 277 finished games of the Lichess user `polnocks` through our client, without a token, ran at 24 games per second. This agrees with informal reports of about 20.

### Population data (offline)

**Ingestion is the bottleneck here.** At 273 games per second, a whole month would take about 98 hours on one core, after a 4-hour download. Our options, in order:

1. **Use the opening parser.** It is 2.6 times faster than the current reader before hashing, and stores only what the moves table needs.
2. **Sample.** A model doesn't need 96 million games a month, and storing them would take about 77 GB at 20 plies (the slice used 0.8 KB per game). A million games takes about an hour on one core. Stratified sampling by rating and time control also gives better balance. Reading only the start of a file samples just the first day or two, so a fair monthly sample needs the whole file read, or slices from several months. **To decide in Phase 1.**
3. **Cache positions.** Measured above at 1.35 times faster than hashing without it.
4. **Run in parallel.** `build-table --workers` splits each file across processes. On this development machine it didn't help: 20,000 games took 80 seconds with one process, 128 with two and 165 with four, and the full slice ran at 301 games per second with four. The machine has 2 physical cores, and plain CPU work did scale on it (1.7 times on 2 processes, 2.6 on 4). But it had only 0.5 GB of its 7.8 GB of memory free, and each worker loads its own copy of the libraries, so memory pressure is the likely cause. **To retest** on a machine with more cores and memory before relying on it.
5. **Use a faster parser** in a compiled language. Only worth it if we need many millions of games.

### A scouted player (online)

**Ingestion isn't the problem here, but the download is.** Even a very active player has only tens of thousands of games, so parsing stays small next to the download:

| Games | Parse with the current reader (169 games/s) | Download at 24 games/s |
| ----- | ------------------------------------------- | ---------------------- |
| 277 (`polnocks`) | 2 seconds | 12 seconds |
| 1,000 | 6 seconds | 42 seconds |
| 10,000 | 1 minute | 7 minutes |
| 50,000 | 5 minutes | 35 minutes |

We haven't measured the rate with a token. Lichess also asks clients to make one request at a time, and to wait a full minute after an HTTP 429.

This shapes the online path:

- **Fetch a limited number of recent games by default.** Recent games best reflect what someone plays now, and most reports shouldn't need a player's full history. The right limit is an open question.
- **Cache each player's games, and fetch only what's new.** Repeat scouting then costs little. This is in place: each user and set of speeds has one file of games, newest first. A later fetch asks Lichess for the games started since the newest one saved (`since`, which includes that game, so the two overlap by one). If it wants more games than are saved, it asks for the older ones too (`until`), and marks the file once it holds the player's whole history. Tested against the real API with `polnocks`: the merged games matched a direct download exactly, with no gaps or repeats, and scouting all 277 games again took one request and 1–2 seconds instead of 8. If more new games arrive than were asked for, there could be a gap, so the saved games are replaced. One gap remains: `since` goes by when a game started, so a long game that was still running at the last fetch, and started before the newest saved game, is missed. That matters only for correspondence games.
- **Treat a first-time scout as a background job with visible progress**, as it can outlast a normal web request. This is a Phase 5 concern.
- **Keep Lichess requests in one queue** across the whole app, to respect the one-at-a-time limit. Several users scouting at once would wait their turn.

## Target layout

Folders appear when a phase needs them, so `models/` arrives in Phase 2 and `interfaces/api/` in Phase 5.

```
src/chessscout/
    domain/         game.py, position.py
    ingest/         pgn.py, lichess.py, cache.py, openings.py
    storage/        moves_table.py
    services/       explorer.py, evaluation.py, scouting.py
    models/         base.py (Predictor), baselines.py, ...
    interfaces/
        cli/        app.py, shell.py, views.py
        api/
    resources/      openings/
```

## Getting there

| Current | Moves to | Change |
| ------- | -------- | ------ |
| Dataframe rows, `-1` and `"N/A"` markers | `domain/game.py` | A typed `Game`, with `None` for missing values and a `Result` enum |
| `graph_builder.position_key` | `domain/position.py` | Add the hash |
| `game_reader.py` | `ingest/pgn.py` | Yields `Game` objects instead of building a dataframe, and keeps the increment |
| `lichess_api.py` | `ingest/lichess.py`, `ingest/cache.py` | Separate downloading from caching |
| `openings_reader.py` | `ingest/openings.py` | |
| `traverser.py` | `interfaces/cli/shell.py`, `services/explorer.py` | Sorting and filtering move to the service |
| `views.py`, `display_config.py` | `interfaces/cli/views.py` | Merge the two |
| `cli.py` | `interfaces/cli/app.py` | |
| `position_graph.py`, `graph_builder.py`, `stats.py` | Removed | Replaced by `storage/moves_table.py` and `services/explorer.py` |

All of these moves are done.

**Order of work:**

1. ~~Add `domain/`, move modules into their layers, and turn on `import-linter`.~~ Done, with no change in behaviour.
2. ~~Test the real Lichess API, and measure parsing speed on a real dump.~~ Done: see [What we measured](#what-we-measured). Fetching only new games is done too, and tested against the real API: see [A scouted player](#a-scouted-player-online). This also found that Lichess now writes `Site` as `lichess.org/game/<id>`, which the reader didn't recognise, so downloaded games had lost their Lichess ids. It now reads the `GameId` header, or either form of `Site`.
3. ~~Build `storage/`, then validate partitioning and sort order with real data.~~ Done: see [Partitioning](#partitioning). `chessscout build-table` builds the table.
4. ~~Move the explorer onto the table, carrying its tests over, then remove the graph.~~ Done. A scripted session gives the same output as before, apart from moves now being listed most played first, and the counting change above.

## Evaluating predictors (Phase 2)

The question: given a player and a position from their opening, how well does a predictor guess the move they chose? `services/evaluation.py` answers it the same way for every predictor.

- **Split by date.** A player's games are sorted by when they were played: the earliest 70% are for learning, the next 15% for tuning, and the latest 15% for testing. A random split would let a predictor learn from games played after the ones it is tested on.
- **No population data from the future either.** Popularity counts only games played before the first tuning or test game (`played_before`). The first run showed this matters: polnocks's test games start on 15 September, and our table holds 1 October, so the honest predictor had no data at all.
- **Examples** are the moves the player chose in the first 20 plies, stopping where a game returns to a position, as the table does.
- **Scores:** top-1 and top-3 accuracy, log loss (the average of -ln of the probability given to the move played; lower is better, and it rewards knowing when you're unsure), and how often the predictor had data. Moves with equal probability share the places they tie for, so a predictor isn't credited for the order ties happen to be listed in: a uniform guess scores exactly 1 in the number of legal moves. Scores are also given by stage of the opening (moves 1-5, 6-10, 11+).

**A first run**, on polnocks's 42 latest games (420 moves), with the 100,000-game table. The table holds games from after the test games, so this run switched the date guard off. It only checks that the pieces work, and its numbers are not results.

| Predictor | Top-1 | Top-3 | Log loss | Had data |
| --------- | ----- | ----- | -------- | -------- |
| Uniform | 3.6% | 10.7% | 3.40 | 0% |
| Popularity | 32.8% | 55.0% | 2.60 | 66% |
| Popularity, same 200-point rating band | 23.7% | 43.0% | 2.91 | 52% |
| Popularity, same band and time control | 21.2% | 41.4% | 2.97 | 50% |

On moves 1-5 popularity picked the move 43% of the time (79% in its top three); on moves 6-10 only 23%, as the table had data for only 35% of those positions. Narrowing to similar players made things worse, because the narrower counts often had no data and fell back to a uniform guess. A predictor should instead fall back to the broader counts: that, and the player's own history, come next.

### The test data

**Players.** `chessscout pick-players` picked 50 players at random (seed 0) from the first 200 MB of the October 2026 dump, 10 from each of five rating bands: under 1200, 1200-1599, 1600-1999, 2000-2399 and 2400+. It left out bots (Lichess marks them with the title `BOT`, about 1% of players in the sample) and players with fewer than 5 games in the sample, so everyone picked plays regularly. Reading only the game headers made picking from 648,000 games take 15 minutes. The list is saved in [`evaluation/players.csv`](../evaluation/players.csv), with how to rebuild everything in [`evaluation/README.md`](../evaluation/README.md).

**Their games.** Each player's 500 most recent games of standard chess (not correspondence) were downloaded on 14 November 2026: 23,350 games for 49 players in 19 minutes. One account no longer exists. Each player's games are then split by date as above.

**The population.** Popularity must only count games played before a player's validation games. Each player's split starts where their own latest 30% of games begins, which ranged from September 2025 to 13 November 2026. So the population has to be older than nearly all of those. We use the first 200 MB of the September 2026 dump: 648,377 games, all from **midnight to 8 am UTC on 1 September**. Players whose validation games start before it ends are left out (`after_population`), as popularity could only guess for them.

| Band | Players kept | Left out, as their validation games start before 1 September |
| ---- | ------------ | ------- |
| under 1200 | 10 | |
| 1200-1599 | 10 | |
| 1600-1999 | 10 | |
| 2000-2399 | 9 | 1 |
| 2400+ | 6 | 3 (and 1 closed account) |

That leaves 45 players, with 31,370 validation moves and 31,554 test moves. The October slice would have left out 9 players instead of 4.

**Sampling limits**, to keep in mind when reading results:

- **Eight hours of one day.** Each 200 MB slice covers only the early hours of the 1st, so it over-represents players for whom that is daytime or evening (the Americas and Asia), and might miss openings that are fashionable elsewhere.
- **Players who play less are under-represented.** They needed 5 games that morning to be picked, and the top band lost the most players to the date rule: strong players with 500 games spread over many months.
- **Recent games change.** A later download gets later games, so the games used are pinned by id in [`evaluation/games.csv`](../evaluation/games.csv). Re-downloading them by id reproduced the validation results exactly.

**How much population data is enough?** On the validation moves of the 40 players tested after 1 October, popularity from the October slice:

| Population | Had data | Moves 1-5 | Moves 6-10 | Top-1 |
| ---------- | -------- | --------- | ---------- | ----- |
| 100,000 games | 52% | 87% | 16% | 25.4% |
| 648,000 games | 62% | 93% | 29% | 30.1% |
| 648,000 games, same 200-point rating band | 51% | 86% | 16% | 26.1% |

6.5 times the games nearly doubled coverage on moves 6-10, and added about 5 points of top-1 accuracy. Most of what popularity misses after move 5 is missing data, not a weak method, so more population data would keep helping: worth knowing for Phase 3. With the September population and all 45 players, popularity scores 30.3% top-1, 49.2% top-3 and a log loss of 2.55 on the validation moves, against 3.9%, 11.4% and 3.38 for a uniform guess. These are validation figures. The test moves stay untouched until step 4.

### Backing off, and the player's own history

Narrowing popularity to players of a similar rating made it worse, because the narrower counts were often empty. The fix is one idea used at every level: **a narrow count is pulled towards a broader one, and the fewer games it has, the harder.** A predictor can take another as its prior:

p(move) = (games here that played the move + k × the prior's probability for it) / (games here + k)

k says how many games' worth of trust the prior gets. With no games here, the prediction is just the prior's. Chaining these gives a ladder from most personal to most general: **this player → players within the same 200 rating points → everyone**. The player's own counts come only from their games before the ones being predicted.

**Tuning**, on the 31,370 validation moves, choosing the k with the lowest log loss:

- Similar rating → everyone: best at k = 3 (log loss 2.509, against 2.548 for everyone alone). Tried 1 to 300.
- Player → similar rating: best at k = 0.5 to 1 (2.066 and 2.068). Tried 0.05 to 64. Backing off to everyone instead was slightly worse (2.079).

A small k means the player's own record outweighs the population almost at once: one earlier game in a position counts twice as much as the whole population's opinion. Players repeat themselves. The settings are saved in `services/evaluation_players.py`, and `baseline_predictors` builds the lineup.

**Validation results** (the test moves are still untouched):

| Predictor | Top-1 | Top-3 | Log loss | Had data |
| --------- | ----- | ----- | -------- | -------- |
| Uniform | 3.9% | 11.4% | 3.38 | 0% |
| Popularity | 30.3% | 49.2% | 2.55 | 62% |
| Popularity, similar rating | 30.7% | 49.4% | 2.51 | 62% |
| Player history alone | 36.7% | 44.0% | 2.69 | 41% |
| **Player history + popularity** | **45.6%** | **57.4%** | **2.07** | 63% |

| Moves 1-5 / Moves 6-10 | Top-1 | Top-3 | Log loss | Had data |
| ---------------------- | ----- | ----- | -------- | -------- |
| Popularity | 42.7% / 17.6% | 69.9% / 28.1% | 1.91 / 3.20 | 94% / 30% |
| Player history + popularity | 69.6% / 20.9% | 83.5% / 30.7% | 1.14 / 3.01 | 94% / 32% |

What this says:

- **Knowing the player is worth 15 points of top-1 accuracy** over popularity: 45.6% against 30.3%. In the first five moves, the blend names the move played 70% of the time.
- **History alone is risky.** Where the player has been before, it's often right (36.7% top-1 overall), but it has data for only 41% of moves, and it is overconfident: its log loss is worse than popularity's. Its top-3 is the worst of all, as most positions have only one move on record. The blend keeps the best of both.
- **After move 5, everything is weak.** By moves 6-10, the player has rarely reached the same position before (10%), and the population sample has data for only 30%. This is the gap a model that generalises across positions should close: Phase 3.
- **Rating barely matters to popularity**, once backed off properly (+0.4 points). Stronger players are more predictable, though: the blend scores 38% top-1 under 1200 and 53% at 2000-2399.

**Steps:**

1. ~~The `Predictor` interface, the evaluation service, and the uniform and popularity baselines, tested on games whose answers are worked out by hand.~~ Done.
2. ~~The test data: players across rating bands with their recent games, and population data from before their test games.~~ Done: see [The test data](#the-test-data).
3. ~~The player's own history, and a blend of it with popularity, tuned on the validation games.~~ Done: see [Backing off, and the player's own history](#backing-off-and-the-players-own-history).
4. ~~Run everything, record the results here, and add a `chessscout evaluate` command.~~ Done: see [Phase 2 results](#phase-2-results).

### Phase 2 results

`chessscout evaluate` scores every baseline on the test moves: the latest 15% of each player's games, untouched until this run. Each predictor learns only from what came before: the player's training and validation games, and population games from 1 September. It prints the tables below and saves them, with the settings used, in [`evaluation/results.json`](../evaluation/results.json). Run on 15 November 2026, on 31,554 test moves of 45 players:

| Predictor | Top-1 | Top-3 | Log loss | Had data |
| --------- | ----- | ----- | -------- | -------- |
| Uniform | 3.8% | 11.1% | 3.39 | 0% |
| Popularity | 30.5% | 49.3% | 2.54 | 62% |
| Popularity, similar rating | 30.8% | 49.6% | 2.50 | 62% |
| Player history alone | 37.0% | 44.6% | 2.67 | 42% |
| **Player history + popularity** | **45.7%** | **57.9%** | **2.05** | 64% |

**Knowing the player adds 15.2 points of top-1 accuracy over popularity (95% range +12.4 to +17.8), and lowers log loss by 0.50 (0.41 to 0.58).** The ranges come from resampling players, not moves: one player's moves aren't independent of each other, so resampling moves would make the ranges look narrower than they are.

Every test figure is within half a point of its validation figure, so the two strengths tuned on the validation moves didn't overfit them.

| Top-1 by stage | Popularity | Player history + popularity |
| -------------- | ---------- | --------------------------- |
| Moves 1-5 | 43.6% | 70.0% |
| Moves 6-10 | 17.2% | 20.9% |

| Top-1 by rating band | Players | Popularity | Player history + popularity |
| -------------------- | ------- | ---------- | --------------------------- |
| Under 1200 | 10 | 30.8% | 37.0% |
| 1200-1599 | 10 | 26.6% | 42.8% |
| 1600-1999 | 10 | 29.6% | 46.3% |
| 2000-2399 | 9 | 33.9% | 53.9% |
| 2400+ | 6 | 32.7% | 48.7% |

What Phase 2 leaves for the next phases:

- **The early opening is mostly solved by memory.** In the first five moves, the blend names the move played 70% of the time and has it in its top three 84% of the time. A scout can say "they almost always answer 1. e4 with c5" with confidence.
- **Moves 6-10 are the open problem.** At 21% top-1, every baseline is weak there, because they can only use positions seen before, and by move 6 most positions are new: the player had been in the same position before for 11% of moves, and the population sample for 31%. A model that generalises from similar positions, rather than looking up the same one, is what Phase 3 is for, and these figures are what it has to beat.
- **Stronger players are more predictable from their own games**, up to 2000-2399: personalisation adds 6 points under 1200, and 20 points at 2000-2399. Weaker players vary their openings more. The 2400+ band has only 6 players, so its figures are the least certain.
- **Rating hardly helps popularity** (+0.3 points), but a neural model taking rating as an input may use it better than a fixed band.
- **Speed.** A full run takes about 10 minutes, mostly repeated table lookups: each predictor that leans on another asks for its prior's counts again. Caching those would cut it to a few minutes.

## Training data (Phase 3)

Phase 3 trains a network to predict a human's move from the position and their rating, by learning from many similar positions rather than looking up the same one. Its first step, `chessscout export-training`, turns the population moves table into training examples.

**Getting the boards back.** The moves table stores a hash of each position, which a network can't learn from. `MovesTable.games()` reads each game's counted moves back in order, and `services/training_data.py` replays them on a board. Every counted move becomes an example. "Counted" means the same rule as the table and evaluation use: a game stops at the first move that returns it to a position it already reached. Games are read in 16 pieces, chosen by hashing their ids, so only one piece is in memory at a time and DuckDB never has to sort the whole table (which could spill gigabytes to a nearly full disk).

**What an example holds.** Each one has the position before the move, the player to move's rating, the time control, the ply, and the move played, in UCI (`e2e4`). The position is stored as eight 64-bit masks, one bit per square: where the pawns, knights, bishops, rooks, queens and kings are, and which squares are White's and which Black's. With the side to move, the castling rights and any legal en passant square, that is everything that decides the legal moves. The network's input planes (one 8×8 grid per piece type and colour) are unpacked from these masks when training, so the stored format doesn't tie us to one network design. `models/encoding.py` does the conversion both ways, and needs no machine-learning library.

**Held back for validation.** 5% of the games go to `validation/`, chosen by a hash of each game's id, so the same games are chosen on any machine. They're chosen by game, not by position: positions from one game are alike, so splitting a game between training and validation would make validation look better than it is. This validation set is for checking training. The Phase 2 test players' validation and test moves are still how the network will be scored and compared.

**Why the September sample is safe to train on.** Evaluation leaves out any test player whose validation games start before the population sample ends (`after_population`). So every game in the sample was played before every game the network will be scored on, and nothing learns from the future. The October table could not be used this way: some test players' validation games start before 1 October. It was deleted on 17 November to free disk space.

**What it produced.** Run on 17 November 2026 on the September table, on the 2-core development machine:

| | |
| - | - |
| Games | 647,429 (the table's 648,377, less 948 with no moves) |
| Examples | 12,759,740, the same as the table's count of counted moves; none failed to replay |
| Training / validation | 12,123,100 / 636,640 examples, from 615,121 / 32,308 games |
| On disk | 127.9 MB, about 10 bytes per example: Parquet with zstd compresses well, as opening positions repeat a lot |
| In memory | 985 MB for all the training examples as an Arrow table, loaded in 3.7 seconds |
| Time | 17 minutes: about 13 seconds for each of the 16 queries, and 58 µs per example to replay the move and encode the board |
| Different moves played | 1,798 in UCI, close to the 1,858 moves Maia's and Leela's output layers list |
| Ratings | 400 to 3214, none missing |

So all 12 million examples fit on this machine both on disk and in memory, and the next steps can use the whole sample rather than a subset.

### The network

`models/neural.py` has the network and `NeuralPredictor`, which implements `Predictor` like the baselines, so `evaluate` can score it the same way. It needs PyTorch, an optional install (`pip install -e ".[ml]"`), so the core app doesn't. Its tests are skipped without it, and a separate CI job runs them with the CPU-only build. The design follows Maia, and is smaller.

**Seen from the side to move.** When Black is to move, the board is mirrored top to bottom and the colours swapped, so the network always plays "up the board". It learns one game instead of two, as Maia and Leela do. A test checks that a position and its mirror image give the same input.

**Input: 18 planes of 8×8.** Six for the mover's pieces (one per piece type), six for the opponent's, four for castling rights, one for the en passant square, and one for the mover's rating, scaled as (rating − 1500) / 500. They're unpacked from the stored masks at about 6.4 µs per example, about 77 seconds for all 12 million, so they're built for each batch rather than stored. Stored as 32-bit numbers, they'd take 4.6 KB per example, 56 GB for all of them.

**Output: a score for every from-square × to-square, 4,096 in all.** Only the legal moves are turned into probabilities, with a softmax over their scores. The four pieces a pawn can promote to share one score, as promotions are very rare in the first 20 plies. The scores come from a 1×1 convolution with 64 output channels: at each square, channel c scores the move from that square to square c. An early test version used a fully connected layer instead, which has 17 million weights by itself and took 1.2 seconds per batch of 512.

**The body.** A 3×3 convolution, then residual blocks: each is two 3×3 convolutions whose result is added back to its input, which lets deeper networks train. Batch normalisation follows each convolution. Four blocks of 32 channels make 81,600 weights. Maia's networks are much larger, with 6 blocks of 64 channels, trained on GPUs.

**Speed on the development machine** (2 cores, CPU only), training on batches of 1,024. These are medians of the last 6 of 8 steps. Times varied by up to 25% between runs on the same settings, as the machine was doing other work:

| Channels × blocks | Weights | Seconds per batch | Examples per second | One pass over 12.1M |
| ----------------- | ------- | ----------------- | ------------------- | ------------------- |
| 16 × 4 | 22,400 | 0.38 | 2,700 | 74 min |
| 32 × 4 | 81,600 | 0.79 to 0.98 | 1,000 to 1,300 | 2.6 to 3.2 hours |
| 32 × 6 | 118,720 | 1.23 | 830 | 4.1 hours |
| 64 × 4 | 310,592 | 2.24 | 460 | 7.4 hours |

Storing each square's channels together in memory ("channels last") made training 1.65 times faster (1.30 to 0.79 seconds per batch, 32 × 4), with the same outputs, so the network always does it. Four threads instead of two made no difference on 2 cores.

The cost is in the arithmetic: about 29 billion operations per second, which is what this CPU can do. So the budget decides the size. Training on part of the data, or for less than one pass, is the realistic choice. The next step compares sizes on the validation positions before a longer run.

### Training

`chessscout train` trains a network on the exported examples (`services/training.py`).

- **How it trains.** It draws the examples at random, shuffles them on each pass, and lowers the cross-entropy over all 4,096 move scores, using the AdamW optimiser. The learning rate starts at 0.002 and falls smoothly to zero over the run (cosine decay).
- **How it's checked.** Every 250 batches, it scores a fixed draw of 50,000 validation positions, from games it never trains on, in the same way `evaluate` scores predictors: log loss and top-1 over the legal moves only.
- **Saving.** The network is saved after every check, so a long run that's stopped keeps its progress. A JSON report with every check is saved beside it.
- **The check on the scoring.** A test confirms that these scores match `NeuralPredictor`'s probabilities position by position, so the training figures and the evaluation figures measure the same thing.

**Two sizes compared**, each trained for one pass over the same 2,000,000 examples drawn from the 12.1M, on 17 November 2026:

| Channels × blocks | Weights | Time | Log loss | Top-1 | Top-1, moves 1-5 | Top-1, moves 6-10 |
| ----------------- | ------- | ---- | -------- | ----- | ---------------- | ----------------- |
| Untrained | | | 3.40 to 3.45 | 3 to 4% | | |
| 16 × 4 | 22,400 | 15.7 min | 2.109 | 39.7% | 44.6% | 34.7% |
| **32 × 4** | 81,600 | 31.0 min | **1.933** | **42.8%** | 46.2% | **39.2%** |

The larger network is better by 3.1 points of top-1 and 0.18 of log loss, and gains most in moves 6-10 (+4.5 points), where positions are least likely to have been seen before. Neither had stopped improving: the last checks still gained a little even as the learning rate fell to zero, so more data should help.

**All the data.** The 32 × 4 network was then trained for one pass over all 12,123,100 examples, on 18 November 2026, checked every 1,000 batches on the same 50,000 validation positions:

| 32 × 4, trained on | Time | Log loss | Top-1 | Top-1, moves 1-5 | Top-1, moves 6-10 |
| ------------------ | ---- | -------- | ----- | ---------------- | ----------------- |
| 2,000,000 examples | 31.0 min | 1.933 | 42.8% | 46.2% | 39.2% |
| **12,123,100 examples** | 118.4 min | **1.801** | **44.9%** | **47.5%** | **42.1%** |

Six times the data gained 2.1 points of top-1 and 0.13 of log loss, again most in moves 6-10 (+2.9 points). The run took 0.60 seconds per batch, faster than the timings above, as the machine was doing less else. Gains slowed towards the end: the last 3 million examples added 0.4 points, with the learning rate near zero. This network, `data/nets/net_32x4_full.pt`, is the one taken forward.

These figures aren't comparable with Phase 2's: they're scored on population validation games from the same 8 hours as the training games, not on the test players' later games. The next section is the fair comparison.

### Scoring the network against the baselines

`chessscout evaluate --network data/nets/net_32x4_full.pt` scores the network with the baselines, on the same moves of the same players, in two ways:

- **network:** the network alone. It answers for any position, so it always "has data".
- **player history + network:** the player's own history, leaning on the network instead of popularity where they have few games, as if the network's prediction had been seen in `--network-strength` extra games.

The network can't have learned from the test players' later games: it was trained only on the September sample, and `evaluate` leaves out anyone whose validation games don't all start after the sample ends.

**On the validation moves** (31,370 moves of 45 players, 18 November 2026):

| Predictor | Top-1 | Top-3 | Log loss | Top-1, moves 1-5 | Top-1, moves 6-10 |
| --------- | ----- | ----- | -------- | ---------------- | ----------------- |
| popularity | 30.3% | 49.2% | 2.55 | 42.7% | 17.6% |
| player history + popularity | 45.6% | 57.4% | 2.07 | 69.6% | 20.9% |
| network | 44.2% | 72.0% | 1.83 | 45.7% | 42.5% |
| **player history + network** | **59.3%** | **79.7%** | **1.40** | **72.3%** | **46.0%** |

With 95% ranges from resampling players:

- The network alone beats popularity by +13.9 points of top-1 (+12.8 to +15.0) and 0.72 of log loss (0.65 to 0.79).
- Player history + network beats player history + popularity by +13.8 points (+12.8 to +14.7) and 0.66 of log loss (0.60 to 0.72), in every rating band (by 13 to 15 points).

Most of the gain is in moves 6-10, where popularity had counts for only 30% of positions: top-1 there goes from 20.9% to 46.0%. In moves 1-5, which popularity mostly covers, the gain is 2.7 points.

**Tuning the strength.** Player history + network was scored at seven strengths on the validation moves:

| Strength | 0.1 | 0.25 | 0.5 | 1 | 2 | 4 | 8 |
| -------- | --- | ---- | --- | - | - | - | - |
| Top-1 | 59.3% | 59.3% | 59.3% | 59.3% | 59.2% | 58.4% | 57.0% |
| Log loss | 1.436 | 1.414 | **1.405** | **1.405** | 1.417 | 1.440 | 1.474 |

0.5 and 1 tie (a difference of 0.000, range −0.004 to +0.004), and both beat every other strength on log loss, so the default is 0.5. Top-1 hardly changes below 2: a player's own moves decide the first choice wherever they have any history. The strength mostly sets how confident the probabilities are.

**On the test moves**, scored once with the strength fixed at 0.5 (31,554 moves of 45 players, 18 November 2026). The baselines' scores are exactly those of Phase 2, so the comparison is like for like:

| Predictor | Top-1 | Top-3 | Log loss | Top-1, moves 1-5 | Top-1, moves 6-10 |
| --------- | ----- | ----- | -------- | ---------------- | ----------------- |
| popularity | 30.5% | 49.3% | 2.54 | 43.6% | 17.2% |
| player history + popularity | 45.7% | 57.9% | 2.05 | 70.0% | 20.9% |
| network | 44.7% | 72.8% | 1.79 | 46.2% | 43.1% |
| **player history + network** | **59.7%** | **80.8%** | **1.36** | **72.7%** | **46.4%** |

| Against | Top-1 (95% range) | Log loss (95% range) |
| ------- | ----------------- | -------------------- |
| network against popularity | +14.1 points (+13.2 to +15.2) | −0.75 (−0.80 to −0.70) |
| player history + network against player history + popularity | **+14.0 points (+13.2 to +14.9)** | −0.68 (−0.72 to −0.64) |

By rating band, player history + network gets 52.3% (under 1200), 57.2% (1200-1599), 61.3% (1600-1999), 67.1% (2000-2399) and 59.8% (2400+), beating player history + popularity by 11 to 15 points in each. The test figures are within 0.5 points of the validation ones, so tuning didn't overfit the validation moves.

What it means: a network of 81,600 weights, trained for two hours on a CPU, more than doubles top-1 in moves 6-10 (20.9% to 46.4%), the gap the baselines left. In moves 1-5 the player's own history still does most of the work, and the network adds 2.7 points. All of this is on a 2-core CPU, with one pass over one 8-hour sample of September games; a larger network or more months of games would likely do better, as the gains hadn't stopped (see [Training](#training)).

## Personalisation (Phase 4)

Phase 4 adapts predictions to one player. It follows the same rules as Phases 2 and 3: tune on validation moves, and score the test moves once at the end.

### The learning curve

How much does a player's own history help, by how many of their games it has? A scout is most useful on players with few games, so this is the curve a personalised model has to beat.

`chessscout learning-curve` (`services/learning_curve.py`) cuts each player's history to their most recent N games from before the ones being predicted, as if they had played no more, and scores the predictors that use it. The players are the same at every size. A player with fewer than N games uses all of theirs, and the FEWER column counts them: of the 45, 1 has fewer than 100 training games and 3 fewer than 200, and most have 350. The popularity and network predictions don't depend on N, so each is worked out once per player and reused (`CachedPredictor` in `models/base.py`). All 7 sizes took 14 minutes, against about 9 for one `evaluate` run.

**On the validation moves** (31,370 moves of 45 players, 19 November 2026), top-1:

| Games of history | 0 | 10 | 25 | 50 | 100 | 200 | all |
| ---------------- | - | -- | -- | -- | --- | --- | --- |
| player history alone | 3.9% | 18.5% | 23.2% | 26.6% | 30.2% | 33.7% | 36.7% |
| player history + popularity | 30.7% | 37.6% | 39.5% | 41.1% | 42.6% | 44.1% | 45.6% |
| **player history + network** | 44.2% | 51.3% | 53.3% | 55.0% | 56.6% | 58.0% | **59.3%** |
| … log loss | 1.825 | 1.643 | 1.588 | 1.539 | 1.491 | 1.447 | 1.405 |
| … top-1, moves 1-5 | 45.7% | 59.5% | 63.3% | 66.2% | 68.5% | 70.6% | 72.3% |
| … top-1, moves 6-10 | 42.5% | 42.8% | 43.1% | 43.5% | 44.4% | 45.0% | 46.0% |

With no history, each predictor is its prior alone, and with all of it, the scores are exactly those of `evaluate`. Three things stand out:

- **The first games count most.** Ten games add 7.1 points of top-1 to the network alone, nearly half of the 15.1 that all of a player's games add. After that, each doubling of the history adds about 1.5 to 2 points.
- **The network's lead holds at every size**, at 13.5 to 14.0 points over player history + popularity. The network and the player's history help in different places, so they add up.
- **History hardly helps in moves 6-10.** It adds 3.5 points there with all of a player's games, against 26.6 in moves 1-5, because a player rarely reaches the same position twice after the first few moves: with all their games, their history had the position for only 10% of those moves. This is the gap Phase 4 targets. A model that learns a player's style from their earlier games, rather than counting their moves in identical positions, could help where counting can't.

### Fine-tuning per player

The network learned how people in general play. Fine-tuning carries on training a copy of it on a single player's earlier moves, with a small learning rate and for only a few passes, so it shifts towards that player's habits while keeping what it knew. This follows McIlroy-Young, Sen, Kleinberg and Anderson, *Learning Models of Individual Behavior in Chess* (KDD 2022), who fine-tuned Maia on individual players with thousands of games each. Here each player has a median of 3,457 moves to learn from, from about 350 games.

`chessscout fine-tune` (`services/fine_tuning.py`) does it for each test player, at every combination of the learning rates and numbers of passes asked for, and scores the result alone and behind the player's history (at the same strength, 0.5), next to the untuned network:

- **What it learns from:** the player's own moves in their training games, and nothing later. For the test moves, the training and validation games.
- **The optimiser:** AdamW at a constant learning rate, in batches of 64, without weight decay.
- **Batch normalisation keeps the statistics** it learned from 12 million positions. Re-estimating them from one player's few thousand moves would shift every layer at once.
- **The cost:** 674 moves a second on the development machine, so one pass over all 45 players' moves takes about 3.7 minutes. Passes are counted up as it goes, so 1, 2 and 4 passes cost 4 passes, not 7.

**On the validation moves** (31,370 moves of 45 players, 19 November 2026), top-1 and log loss of player history + fine-tuned network:

| Learning rate | 1 pass | 2 passes | 4 passes | 6 passes | 8 passes |
| ------------- | ------ | -------- | -------- | -------- | -------- |
| 0.00003 | 61.9%, 1.30 | 62.6%, 1.27 | 63.3%, 1.25 | | |
| **0.0001** | 62.9%, 1.26 | 63.5%, 1.24 | **63.9%, 1.232** | 64.0%, 1.232 | 64.1%, 1.239 |
| 0.0003 | 63.1%, 1.26 | 63.7%, 1.25 | 63.9%, 1.26 | | |
| 0.001 | 62.3%, 1.32 | 62.6%, 1.34 | 62.6%, 1.40 | | |
| (untuned network) | 59.3%, 1.40 | | | | |

Every setting beats the untuned network. The highest learning rate starts memorising: its log loss rises with more passes, most in moves 6-10 (1.78 to 1.91). At 0.0001, gains level off by 4 passes: 4 and 6 have the same log loss (1.2317 and 1.2315), and 8 is slightly worse. **The setting taken forward is 0.0001 for 4 passes**, the cheaper of the two. Fine-tuning only the output layer helps less; see below.

At that setting:

| Predictor | Top-1 | Top-3 | Log loss | Top-1, moves 1-5 | Top-1, moves 6-10 |
| --------- | ----- | ----- | -------- | ---------------- | ----------------- |
| network | 44.2% | 72.0% | 1.83 | 45.7% | 42.5% |
| player history + network | 59.3% | 79.7% | 1.40 | 72.3% | 46.0% |
| fine-tuned network | 62.2% | 83.5% | 1.28 | 73.0% | 51.1% |
| **player history + fine-tuned network** | **63.9%** | **84.1%** | **1.23** | **75.7%** | **51.8%** |

Player history + fine-tuned network beats player history + network by **+4.6 points of top-1** (95% range +3.4 to +5.9) and 0.17 of log loss (0.13 to 0.23).

- **It helps where history couldn't.** In moves 6-10, top-1 goes from 46.0% to 51.8%. History only counts moves in identical positions, which a player rarely reaches twice after the first few moves; the fine-tuned network carries their habits over to positions they haven't played.
- **The fine-tuned network alone beats history + network** (62.2% against 59.3%). The history on top adds 1.7 points more, mostly in moves 1-5, where it has the positions.

**By rating band**, the gain holds in every band, and is largest in the middle:

| Band | Moves | Player history + network | Player history + fine-tuned network |
| ---- | ----- | ------------------------ | ----------------------------------- |
| under 1200 | 6,047 | 53.2%, 1.62 | 55.3%, 1.52 |
| 1200-1599 | 6,885 | 57.4%, 1.43 | 62.5%, 1.24 |
| 1600-1999 | 7,374 | 60.0%, 1.46 | 67.1%, 1.20 |
| 2000-2399 | 6,575 | 65.1%, 1.21 | 69.9%, 1.01 |
| 2400+ | 4,489 | 61.1%, 1.27 | 63.6%, 1.21 |

Each band has only 9 to 10 players (6 at 2400+), so the differences between bands are rough.

#### The history's strength, again

The strength (how many games' worth the network's prediction weighs against the player's own moves) was tuned for the untuned network, at 0.5. The fine-tuned network already knows the player, so it may deserve more weight. On the validation moves (20 November 2026), behind the network fine-tuned at 0.0001 for 4 passes:

| Strength | 0.1 | 0.25 | 0.5 | 1 | **2** | 4 |
| -------- | --- | ---- | --- | - | ----- | - |
| Top-1 | 63.9% | 63.9% | 63.9% | 63.9% | **63.9%** | 63.8% |
| Log loss | 1.272 | 1.246 | 1.232 | 1.223 | **1.221** | 1.225 |

The strength hardly changes which move comes first, so top-1 stays put; it changes how sure the prediction is. **Strength 2 is taken forward for the fine-tuned network**, against 0.5 for the untuned one. It gains only 0.011 of log loss over 0.5, and 1 is nearly as good.

#### Fine-tuning only the output layer

`--layers head` keeps everything the network learned about positions and changes only its last layer, which turns that into a score for each move. It needs higher learning rates, as it has fewer weights to move. On the validation moves (20 November 2026), player history + fine-tuned network, at strength 0.5:

| Learning rate | 1 pass | 2 passes | 4 passes |
| ------------- | ------ | -------- | -------- |
| **0.001** | 61.4%, 1.32 | 61.8%, 1.30 | **62.3%, 1.29** |
| 0.003 | 61.6%, 1.32 | 61.8%, 1.32 | 62.1%, 1.31 |
| 0.01 | 60.9%, 1.40 | 61.2%, 1.41 | 60.9%, 1.44 |

Its best, 62.3%, beats player history + network by 2.9 points (95% range +2.0 to +4.0), but falls short of fine-tuning all the weights (63.9%). In moves 6-10 it reaches 49.8%, against 51.8%. Fine-tuning all the weights is kept. It is cheaper: its grid, 12 passes in all, took 21 minutes with scoring, against 41 for the full grid's 16 passes.

#### Along the learning curve

`learning-curve --fine-tune 4` fine-tunes the network again at each size of [the learning curve](#the-learning-curve), on only the player's most recent that many games, and puts it behind the history cut to the same games. The setting is the one chosen above: learning rate 0.0001, 4 passes, all the weights, strength 2. On the validation moves (31,370 moves of 45 players, 20 November 2026), top-1 and log loss:

| Games of history | Player history + network | Fine-tuned network | Player history + fine-tuned network | Gain in top-1 (95% range) | Top-1, moves 6-10: history + network, history + fine-tuned |
| ---------------- | ------------------------ | ------------------ | ----------------------------------- | ------------------------- | ----------------------------------------------------------- |
| 0 | 44.2%, 1.83 | 44.2%, 1.83 | 44.2%, 1.83 | 0 | 42.5%, 42.5% |
| 10 | 51.3%, 1.64 | 50.5%, 1.66 | 54.2%, 1.57 | +2.9 (+1.8 to +4.1) | 42.8%, 44.6% |
| 25 | 53.3%, 1.59 | 53.5%, 1.56 | 56.8%, 1.48 | +3.5 (+2.2 to +4.8) | 43.1%, 46.0% |
| 50 | 55.0%, 1.54 | 56.9%, 1.47 | 59.4%, 1.39 | +4.4 (+3.1 to +5.8) | 43.5%, 47.8% |
| 100 | 56.6%, 1.49 | 59.4%, 1.39 | 61.4%, 1.32 | +4.8 (+3.5 to +6.4) | 44.4%, 49.5% |
| 200 | 58.0%, 1.45 | 61.1%, 1.33 | 62.9%, 1.26 | +4.9 (+3.6 to +6.4) | 45.0%, 51.0% |
| all | 59.3%, 1.40 | 62.2%, 1.28 | 63.9%, 1.22 | +4.5 (+3.4 to +5.9) | 46.0%, 51.8% |

One player had fewer than 100 earlier games and three fewer than 200, so they used all of theirs. The player history + network column matches the earlier curve exactly. The gain is player history + fine-tuned network against player history + network, with its 95% range from resampling players. The ranges came from a second run, which repeated these numbers exactly; see below. (With all games the gain is +4.5 at strength 2, against +4.6 at 0.5 in the first table: top-1 hardly moves with strength.)

- **Fine-tuning helps from 10 games on**, and its gain grows to about 5 points by 100 games, then holds. Even at 10 games, the whole 95% range is above zero.
- **With 50 games, player history + fine-tuned network (59.4%) matches player history + network with all of a player's games (59.3%)**, a median of about 350. For a scout, that means a fair read on a player with a seventh of the games.
- **The fine-tuned network alone needs about 50 games to beat history + network.** It is level at 10 and 25 games (−0.8, range −2.4 to +0.9; and +0.2, range −1.4 to +1.7), and ahead from 50 (+1.9, range +0.3 to +3.6). With fewer games, it is the two together that gain.
- **In moves 6-10, the gap widens with more games**, from 1.8 points at 10 games to 5.8 with all of them. That's where counting moves in identical positions can't help, and learning habits can.

The first run took 77 minutes on the development machine, not counting 2¼ hours when it was asleep.

#### More passes for small histories

With few games, 4 passes are only a few steps of training: 10 games are about 100 moves, two batches a pass. So 8 and 16 passes were tried at 10, 25 and 50 games (`learning-curve --sizes 10,25,50 --fine-tune 4,8,16 --tuned-strength 2`, 20 November 2026, 24 minutes). Player history + fine-tuned network, top-1 and log loss on the validation moves:

| Games of history | 4 passes | 8 passes | 16 passes |
| ---------------- | -------- | -------- | --------- |
| 10 | 54.2%, 1.565 | 54.1%, 1.565 | 53.9%, 1.593 |
| 25 | 56.8%, 1.476 | 57.3%, 1.463 | 57.9%, 1.480 |
| 50 | 59.4%, 1.390 | 60.0%, 1.378 | 60.0%, 1.405 |

8 passes are a little better at 25 and 50 games (0.5 points of top-1, 0.01 of log loss), well inside the ranges above, and no better at 10. 16 passes start to memorise: log loss rises again, and the probabilities become overconfident (a first-choice calibration error of 4.7% to 5.5%, against 1.3% to 2.6% at 4 passes; see [Calibration](#calibration)). The fine-tuned network alone gains more from extra passes (50.5% to 52.5% at 10 games), but behind the history the difference disappears. **4 passes are kept for every size.** A rule that depends on the number of games would gain too little to be worth it.

#### Calibration

A scout shows probabilities ("they play 1. e4 about 70% of the time"), so they need to be taken at their word. A predictor is **calibrated** if, of the moves it gives about 70%, about 70% are played. To check, the moves are sorted into ten bins by the probability given (0-10%, 10-20%, ...). For each bin, the average probability given is compared with how often those moves were played. The **calibration error** is the gap between the two, averaged over all the moves (the expected calibration error); 0 is perfect. There are two views:

- **First choice:** the probability of the predictor's most likely move, and whether it was played. This is what a scout would lead with.
- **Every move:** every move given a probability, and whether it was the one played. Most moves get tiny probabilities and are rightly never played, so this error is always small.

Every results file now has both, bin by bin, under `calibration`. On the validation moves (from the two learning-curve runs, 20 November 2026), calibration error:

| Games of history | Player history + network | Fine-tuned network | Player history + fine-tuned network |
| ---------------- | ------------------------ | ------------------ | ----------------------------------- |
| 0 (the network alone) | 2.2%, 0.17% | 2.2%, 0.17% | 2.2%, 0.17% |
| 10 | 1.8%, 0.13% | 2.8%, 0.17% | 2.6%, 0.15% |
| 50 | 2.0%, 0.16% | 3.2%, 0.17% | 1.3%, 0.10% |
| all | 2.4%, 0.20% | 2.0%, 0.11% | 2.5%, 0.20% |

(First choice, then every move.) With all of a player's games, first choice, bin by bin:

| Probability given | Moves | Player history + network: said, played | Player history + fine-tuned network: said, played |
| ----------------- | ----- | -------------------------------------- | ------------------------------------------------- |
| 10-20% | 874, 559 | 17.5%, 16.1% | 17.4%, 13.1% |
| 20-30% | 3,829, 2,144 | 25.5%, 24.1% | 25.6%, 21.9% |
| 30-40% | 4,467, 3,373 | 34.8%, 32.2% | 35.1%, 31.0% |
| 40-50% | 3,739, 3,770 | 44.8%, 41.7% | 45.0%, 41.0% |
| 50-60% | 2,750, 3,617 | 54.9%, 50.1% | 54.9%, 52.2% |
| 60-70% | 2,584, 3,065 | 65.6%, 60.5% | 65.0%, 62.3% |
| 70-80% | 2,598, 3,039 | 74.6%, 70.4% | 75.0%, 71.4% |
| 80-90% | 2,914, 3,406 | 85.2%, 82.9% | 85.2%, 83.7% |
| 90-100% | 7,614, 8,396 | 96.8%, 96.8% | 96.9%, 96.4% |

(One move in each fell below 10%.)

- **The probabilities can be shown as they are.** Each predictor's first-choice probability is off by about 2 points on average, and by at most about 5 in any one bin.
- **The combined predictors are slightly overconfident.** When they say 65%, the move is played about 61% of the time. The untuned network alone is too (it says 64%, and 60% is played), while the fine-tuned network alone leans the other way above 50% (it says 75%, and 78% is played). Why isn't known.
- **A fix exists if it matters.** Temperature scaling softens or sharpens all the probabilities with one number tuned on validation, and is the usual remedy. It wasn't tried: at 2 to 3 points, it isn't needed yet.

### Scoring fine-tuning on the test moves

The test moves were scored once, with the settings chosen on validation: learning rate 0.0001, 4 passes, all the weights, and strength 2 for the history behind the fine-tuned network. For the test moves, each player's network is fine-tuned on their training and validation games. The baselines are scored with the same games, at strength 0.5 as before. `chessscout fine-tune --learning-rates 1e-4 --passes 4 --strengths 2`, 20 November 2026, 15 minutes on the development machine; results in `evaluation/fine_tune_test.json`.

On the 31,554 test moves of 45 players:

| Predictor | Top-1 | Top-3 | Log loss | Top-1, moves 1-5 | Top-1, moves 6-10 |
| --------- | ----- | ----- | -------- | ---------------- | ----------------- |
| network | 44.7% | 72.8% | 1.79 | 46.2% | 43.1% |
| player history + network | 59.7% | 80.8% | 1.36 | 72.7% | 46.4% |
| fine-tuned network | 63.1% | 84.3% | 1.24 | 73.6% | 52.4% |
| **player history + fine-tuned network** | **64.6%** | **85.0%** | **1.18** | **75.9%** | **53.1%** |

**Player history + fine-tuned network beats player history + network by +4.9 points of top-1** (95% range +3.7 to +6.3) and 0.18 of log loss (0.13 to 0.24). Player history + network scores exactly as in [Scoring the network](#scoring-the-network-against-the-baselines).

By rating band:

| Band | Moves | Player history + network | Player history + fine-tuned network | Gain in top-1 |
| ---- | ----- | ------------------------ | ----------------------------------- | ------------- |
| under 1200 | 6,108 | 52.3%, 1.57 | 55.2%, 1.48 | +2.8 |
| 1200-1599 | 6,945 | 57.2%, 1.45 | 62.7%, 1.26 | +5.5 |
| 1600-1999 | 7,420 | 61.3%, 1.31 | 68.9%, 1.01 | +7.7 |
| 2000-2399 | 6,595 | 67.1%, 1.16 | 72.1%, 0.95 | +5.0 |
| 2400+ | 4,486 | 59.8%, 1.33 | 62.0%, 1.27 | +2.2 |

What it means:

- **The validation result holds on the test moves.** The gain is +4.9 points, against +4.6 on validation, with ranges that overlap. Nothing was tuned on these moves.
- **It helps most where counting couldn't.** In moves 6-10, top-1 goes from 46.4% to 53.1%, so a player's earlier games now help in positions they haven't reached before. Over the two phases, moves 6-10 went from 20.9% (player history + popularity) to 53.1%.
- **It helps in every band**, most in the middle bands and least at the two ends. Each band has only 9 or 10 players (6 at 2400+), so this pattern is rough.
- **The cost is small:** fine-tuning and scoring all 45 players took 15 minutes on a 2-core CPU, about 20 seconds a player.

This is a much smaller version of McIlroy-Young et al.'s fine-tuning of Maia: a network of 81,600 weights, players with hundreds of games rather than thousands, and only the first 20 plies.

## The scouting report (Phase 5)

Phase 5 turns the predictor into a product: enter a Lichess username, get a report. Step 1 is the report itself, in `services/scouting.py`, with `chessscout scout <username>` to print it. The API and web page come next and will serve the same report.

**What it runs on.** The best predictor from Phase 4, the player's history leaning on the network fine-tuned on their games, never touches the popularity table. So the report needs only the network (350 KB, shipped in `resources/nets/` as `BUNDLED_NETWORK`) and the Lichess API, not the 514 MB moves table. `fine_tuning.personalised_predictor` builds it with the settings chosen on validation, kept as `TUNED` and `TUNED_STRENGTH` (learning rate 0.0001, 4 passes, strength 2). In the product, every one of the player's games is learned from, as there's nothing later to predict.

**The tree.** For each colour, starting from the first move:

- At the player's turn, their most likely moves: at most 3, each with a chance of at least 5%. A move they've never played can appear, if the fine-tuned network expects it.
- At the opponent's turn, the replies the player actually faced: at most 4, each in at least 3 games. So every position the tree goes through is one the player has reached, and the report never guesses what their opponents do.
- It stops at 10 plies, or where fewer than 3 games went that way.

Lines are followed by move order, not by position. Two move orders reaching the same position are separate branches here, unlike in the explorer, because a report is read as lines.

**How they score.** At every move, the player's points in the games that went that way are compared with the Elo expectation from both players' ratings at the time: `1 / (1 + 10^((opponent − player) / 400))`. The difference, in points per 100 games, says whether they did better or worse than their rating would predict. Comparing with the expectation, not the raw score, keeps a line from looking weak just because they played it against stronger opponents.

- **The 95% range** is the mean difference ± 1.96 standard errors, from the spread of the games. It's given only with at least 10 games (`RANGE_GAMES`): with 3, the spread is unreliable and the range would look far surer than it is. In the first real report, one 3-game line showed "+52 (+45 to +59)".
- **A weak spot** is a line with at least 10 games whose whole range is below zero; a strong spot, above. At most 5 of each per colour, worst (or best) first. A line that overlaps one already listed, inside it or containing it, is left out, so each spot is a separate finding.
- **Some spots are luck.** A report checks dozens of lines, and about one 95% range in twenty misses by chance alone. So a spot is a lead to check, not a verdict. The report doesn't correct for this; a stricter level would hide real weaknesses in players with few games.

**Speed.** On the development machine (21 November 2026), for two of the evaluation players with 500 games each:

| Stage | Time |
| ----- | ---- |
| Download 500 games, none cached | 44 s |
| Download, with earlier games cached | 3 to 22 s |
| Fine-tune | 23 to 24 s |
| Build the report | under 1 s |

A first report takes about 70 seconds, most of it waiting on Lichess and fine-tuning. The API will need to build reports in the background, show progress, and keep the fine-tuned network and report for a while.

Downloads default to every speed but correspondence (`DEFAULT_SPEEDS`), as in the evaluation; the PGN reader already leaves out variants such as Chess960.

### The position after the opening

A weak spot says a player scores badly after some line, but not why. The result mixes the opening with everything played after it: a line can leave them worse off, or they can come out of it fine and lose later. Those call for different preparation, so the report asks an engine.

**What's evaluated.** One position per game: the position after Black's 12th move (`OPENING_PLIES` = 24), or the last one if the game was over sooner. The tree goes 10 plies deep, and stopping there would often catch a piece mid-exchange; by move 12 both players have mostly developed. Games that ended sooner are included at their last position, so a line that gets them mated or resigning by move 10 counts as clearly worse, as it should.

**The engine.** Stockfish, a separate program found on the `PATH`, through `STOCKFISH`, or with `--engine`, and driven over UCI by python-chess (`ingest/engine.py`). Each position is searched with one thread to 50,000 nodes, after `ucinewgame` clears the engine's memory. So a position gets the same evaluation whatever came before it, with any number of engines side by side. One runs at a time (`ENGINE_WORKERS`): on the free 1 GB server, a second only pushed memory into swap. Evaluations are kept in `data/evals/engine_50000.sqlite`, by position, so a later report on the same player only evaluates their new games; a report reads and adds only its own positions, however many the cache holds.

**How many nodes.** On 100 positions after move 12 from one player's games, on the development machine (Stockfish 19, universal build, one thread):

| Nodes | Time per position |
| ----- | ----------------- |
| 50,000 | 0.23 s |
| 200,000 | 0.81 s |
| 500,000 | 1.22 s |

50,000 nodes usually landed within about 20 centipawns of 500,000; the largest gap in the first dozen was 68, in a position already worth −8.4 pawns. That's small next to the spread between games, and the report averages over at least 10.

**From an evaluation to a value.** Centipawns aren't averaged directly: one game where the opponent dropped a queen would outweigh ten level ones. Each evaluation becomes a win chance with the curve Lichess fits to its players' games, `1 / (1 + e^(-0.00368208 × centipawns))`, from the player's side, with draws as half. A line's value is the mean over its games, with a 95% range from their spread, as for the score (`RANGE_GAMES`). It's shown against a level position, in points per 100 games, the same units as the score against the ratings: −10 means they come out of the opening with a position worth 10 points per 100 games less than a level one.

**Why a spot happens** (`cause`):

- **opening**: the whole range of the position's value is below level (above, for a strong spot). The line leaves them worse (better) off.
- **later**: the value is level or better (worse) on average. Their position after the opening was fine, so the points went in the middlegame or endgame.
- **unclear**: in between: somewhat worse on average, but the range reaches level.

The baseline is a level position, not their own average after the opening. A strong player usually comes out of the opening ahead, because weaker opponents go wrong early; judging against that would call a line where they come out level a problem with the opening, when it's the opponents in that line who hold up better. The colour's summary gives their usual value after the opening, for that comparison.

**Measured on the development machine** (26 November 2026), remaking the 7 static demo reports with Stockfish 19 and two engines: evaluating took 46 to 54 s per player of about 500 games, none cached, against 15 to 19 s for fine-tuning. All 7 took 8.5 minutes, downloads included. Each report file grew by about 30% (Halaow11's from 254 KB to 329 KB), partly from new games since the last refresh.

**What it found.** The page shows each spot's reason, including the three leaning spots it falls back to when no line is clear. On those reports:

- Players come out of the opening ahead on average as White, by +4 to +16 per 100 games, and about level as Black (−3 to +9). These are strong players, mostly against weaker opponents.
- With about 250 games a colour, a single line has 10 to 70 games, and its value's range is often ±7 or wider. So most spots come out **unclear**: in the only clear weak spot, DrNykterstein's 1. e4 e5 2. Nc3 (11 games, −34 against the ratings), the position after move 12 was −2 (−8 to +4). That's far too small to explain −34, but not clearly level either.
- More games per player would narrow the ranges. That's the cheapest way to make the reasons sharper; the rule itself shouldn't loosen to give more verdicts.

**What it doesn't say.** The win chance curve is fitted on games between players of similar strength, so it says how good the position is, not how likely this player is to win it. And "later" covers everything after move 12; it doesn't yet say whether the points go in time trouble, the middlegame or the endgame.

### Where the points go

The position after the opening says whether a line hurts them; it doesn't say where the rest of their points come from. So each game's position after Black's 30th move (`MIDDLEGAME_PLIES` = 60), or its last, is evaluated too, the same way. That's one more position per game, so it roughly doubles the evaluating time the first time, and nothing after that.

**The split** (`phases`). For each game with both positions and a result, from the player's side:

- **opening**: the win chance after move 12, less 0.5 (a level start)
- **middlegame**: the win chance after move 30, less the one after move 12
- **after move 30**: the points scored, less the win chance after move 30

The three add up to the score less half a point, game by game, so their averages add up to the colour's score less half a point. Each gets a 95% range from the spread of the games. A game over before move 12 puts everything in the opening and the rest; one over before move 30, in the first two and the rest.

Like the position after the opening, it's against a level start, not against the ratings: a strong player against weaker opponents gains in every part. What it shows is *where* they gain or lose, as against what they score.

**From winning and losing positions** (`conversion`). Of the games still going after move 30, those where they were winning (a win chance of at least 0.75, about 3 pawns up) and the points they scored from them, and the same for losing (0.25 or less). Games already over by move 30 are left out, as there was nothing left to convert.

**On time** (`time_results`). How many games they lost, and won, and how many of each Lichess ended as a "Time forfeit" (its `Termination` header). This needs no engine.

**On the reports.** Each line in the tree also gets the position after move 30, and each spot shows it next to the position after move 12, so a weak spot marked "later" says whether the points went by move 30 or after it.

**Measured on the development machine** (26 November 2026), remaking the 7 static demo reports on 1,000 games each (`static_site.py scout --max-games 1000`): 22 minutes in all. Per player: 26 s downloading the 500 older games, 25 to 44 s fine-tuning, 114 to 141 s evaluating about 1,500 new positions (the 500 after move 12 from the last run were cached), and 1 to 3 s building the report. The report files grew to 680 KB to 1 MB, mostly because more lines now have the 3 games the tree needs to follow them.

**What 1,000 games changed.** With twice the games, each range is about 30% narrower, and more lines pass the 10 games a spot needs. The 7 reports went from 1 clear weak spot, with an unclear reason, to 8 weak and 26 strong spots, and 22 of the 34 now say why: 14 "opening" and 8 "later", against 12 "unclear". The split by phase shows patterns a scout can use:

- **penguingim1 and alireza2003 as White** gain +12 and +6 in the opening and +7 and +8 in the middlegame, but only +1 after move 30 (ranges −2 to +5, −2 to +4). They build their edge before move 30, and add almost nothing after it.
- **As Black, every player comes out of the opening about level** (−3 to +10) and gains +10 to +17 in the middlegame.
- **Many losses are on time:** 24% to 46% of each player's losses, and over 40% for four of the seven.

So the live server's 500 games are enough for the tree, but a report that explains itself wants about 1,000. Downloading and evaluating twice as many would make a first report take about 4 minutes on the development machine, so the server stays at 500 for now.

### The API

`chessscout serve` runs the scouting API with FastAPI and uvicorn (the `web` extra, with `ml`). A report takes up to a minute, too long to hold a request open, so asking for one and getting it are separate calls:

| Route | What it does |
| ----- | ------------ |
| `POST /api/reports/{username}` | Asks for a report: 202 while it's queued or being built, 200 once it's done. A bad username or speed is refused at once with 400, and a full queue with 503 and `Retry-After: 120`. |
| `GET /api/reports/{username}` | The report's state (`queued`, then `download`, `fine-tune`, `report`, and `done` or `failed`), its place in the queue, any error, and the report itself when done. 404 if it was never asked for. |
| `GET /api/health` | `ok`, and how many reports are waiting. |

Both report routes take `?speeds=blitz,rapid`, for example. FastAPI also serves its generated documentation at `/docs`.

**The queue** is `services/report_jobs.py`, which knows nothing of FastAPI:

- **One report at a time,** built by a single worker thread. Fine-tuning keeps both cores of the development machine busy, so two at once would each take about twice as long, and Lichess asks API clients to make one request at a time.
- **Reports are kept for 6 hours.** Asking again for the same player and speeds in that time returns the same job, whether it's waiting, being built or done, so a page that polls, or two people scouting the same player, never builds it twice. Names are matched ignoring case, as on Lichess, and speeds in a fixed order.
- **A failed job is kept** with its error, such as Lichess's 404 for an unknown player, and asking again tries once more.
- **At most 20 waiting.** Beyond that, the API asks the caller to come back later, rather than promising a report an hour away.
- **Only in memory.** A restart loses the queue and the reports. Downloaded games stay cached on disk, so rebuilding a report after a restart skips most of the download.

**Measured on the development machine** (21 November 2026), asking for two evaluation players' reports at once, with most of their games cached:

| | First player | Second player |
| - | ------------ | ------------- |
| Waited in the queue | 0 s | 27 s |
| Download | 3 s | 10 s |
| Fine-tune | 23 s | 20 s |
| Build the report | 1 s | 1 s |
| Done after | 27 s | 57 s |
| Response with the report | 74 KB | 76 KB |

Asking for the first player again returned the kept report straight away.

### The web page

`chessscout serve` also serves a page at `/`, from `interfaces/web/static/` (`index.html`, `style.css`, `app.js`). It's plain HTML, CSS and JavaScript: no framework, no build step, and nothing loaded from another site, so it works offline and needs no second server.

- **Asking:** a username box and a choice of speeds. While the report is built, the page polls every 1.5 seconds and ticks off the stages (waiting, downloading, fine-tuning, building), with its place in the queue. Errors from the API, such as Lichess's 404 for an unknown player, are shown as they come.
- **The report:** a tab for each colour, opening on the one they've played more, with their games, rating and score against the ratings' prediction. A board shows the current position, with an arrow for each move on offer, thicker and stronger the likelier it is: green for the player's moves, grey for the replies they've faced. Beside it, a table of those moves with their chance, games and score; clicking a row plays it. A line of the moves so far, with back (or the left arrow key) and start, walks back.
- **Spots:** the weak and strong spots are listed under the table; clicking one goes to that line on the board.
- **Sharing:** the address becomes `/?u=<username>&speeds=…`, and opening it scouts straight away, or shows the kept report at once.

**No rules of chess in the page.** Each move in the report now carries its squares (`uci`, e.g. `e2e4`) and the position after it (`fen`), worked out by python-chess on the server. The page only draws a FEN and an arrow between two squares. That keeps the JavaScript small, and it can't disagree with the server about the rules. The extra fields add 30% to a report: one player's went from 73 KB to 95 KB.

**Safety.** Names in the report come from Lichess, so the page only ever sets text, never HTML.

**Checked in a browser** (22 November 2026), on an evaluation player's report: the progress steps, both colours with the board turned for Black, clicking moves and spots, the shared link, a phone-width screen (375 px, no sideways scrolling), dark mode, and an unknown player's error. The console showed no errors. The JavaScript itself has no automated tests yet; the Python tests check that the page and its files are served, and that the report carries each position.

### The public demo

**The image.** The `Dockerfile` builds the page and API on Python 3.12 slim, with the CPU-only build of PyTorch, running as an ordinary user (uid 1000) on port 7860. Only `pyproject.toml`, `README.md` and `src/` go in (see `.dockerignore`).

**The network ships with the package.** It used to live only in `data/nets/`, which git ignores, so a fresh clone or an image had none. A byte-for-byte copy (350 KB) is now in `src/chessscout/resources/nets/`, as `scouting.BUNDLED_NETWORK`, and `scout`, `serve` and `fine-tune` use it by default.

**Measured with Docker on the development machine** (22 November 2026):

| | |
| - | - |
| Build, from nothing | 5 min 40 s |
| Image size | 1.89 GB, of which PyTorch is 809 MB installed |
| Ready to answer after starting | 4.5 s |
| Memory, after a report | 286 MB |
| A first report, with nothing cached | 60 s: 44 s downloading 500 games, 15 s fine-tuning, 0.4 s building it |

Fine-tuning took 15 s in the container, against 23 s directly on Windows; the container's Linux machine was given 4 CPUs. How fast it runs on the host depends on the hardware it gets.

**Hosting.** The first plan was a Hugging Face Docker Space, but Hugging Face now only lets paid accounts create Docker Spaces. The demo runs instead on any Linux server with Docker, such as an Oracle Cloud "Always Free" VM, which has far more memory than the 286 MB the app needs. `deploy/compose.yaml` runs the image with Caddy in front of it: plain HTTP by default, or HTTPS with a certificate Caddy fetches itself once `SITE_ADDRESS` names a domain. Downloaded games live in a Docker volume, so they survive restarts and rebuilds. `deploy/oracle-setup.sh` sets up a fresh Ubuntu VM in one go: Docker, the VM's own firewall (Oracle's images reject everything but SSH), the clone and the first build. `deploy/update.sh` pulls a branch and rebuilds, and the "Deploy" workflow (`.github/workflows/deploy.yml`) runs it over SSH from GitHub's Actions tab, with the key kept as a repository secret. The compose file was built and run with Docker on the development machine; the Oracle VM itself needs an account, so the setup script hasn't been run there yet.

**The static demo.** A server needs somewhere to run, and Oracle's free Ampere VMs were out of capacity when this was set up, so there is also a version with no server at all. `deploy/static_site.py scout` saves reports on a few well-known titled players in `demo/reports/`, which are committed; `build` copies the page next to them and sets `window.CHESSSCOUT_DEMO` to the list of players, before `app.js` loads. When that's set, the page reads a player's report from its file instead of asking the API, and offers only those players. The page's own files are linked relatively (`static/app.js`, not `/static/app.js`), so the same page works at the server's root and under GitHub Pages' `/ChessScout/`. The "Static demo" workflow builds and publishes it on every push to `main`. It shows reports from the day they were made, so they're refreshed by running `scout` again.

**What a public demo changes.** Anyone can now ask for a report, so the limits matter more: reports are built one at a time, at most 20 wait, and Lichess's own rate limits (HTTP 429) come back to the page as an error. Downloaded games are cached on the server's disk, so a player scouted again only downloads their new games.

## Open questions for Phase 1

- How many games and what ply limit give enough data at a reasonable size?
- Does sorting by `position_hash` make lookups fast enough, or do we need the aggregate table?
- ~~How does the cache hit rate grow beyond 20,000 games?~~ 34% at 20,000 games, 41.6% at 100,000 and 44.2% at 648,000: it levels off.
- Does parallel building help on a machine with more cores and free memory?
- How fast are downloads with a token?
- How many recent games does a useful report need? That sets the default fetch limit and the wait for a first-time scout.
