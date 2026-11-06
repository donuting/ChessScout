# Architecture

This document describes where ChessScout is heading and why. The layers are in place, but the moves table isn't built yet: [Getting there](#getting-there) lists the remaining steps. Decisions marked **to validate** rest on assumptions that need measuring in Phase 1.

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

## Data model

### Moves table

Each row is one move in one game:

| Column | Notes |
| ------ | ----- |
| `game_id` | |
| `ply` | Move number, counting each player's move separately |
| `position_hash` | The position before the move (see [Position identity](#position-identity)) |
| `move` | |
| `player`, `color` | Who played this move |
| `rating` | The player's rating at the time |
| `time_control`, `increment` | The increment is currently dropped, and needs fixing |
| `played_at` | Used for partitioning and for time-based train/test splits |
| `result` | |
| `is_repeat` | True if this game already visited the position |

Queries filter on `is_repeat = false` to keep today's rule that a game counts once per position, so playrates can't pass 100%. The rows stay available for models that want the full game.

Clock times may be added in Phase 3 if a model needs them.

### Position identity

Positions are stored as a 64-bit Zobrist hash (`chess.polyglot.zobrist_hash`). It is compact, fast to compare, and works for grouping and filtering.

**Known difference from our current key:** the hash counts an en passant capture as available even when it's illegal because the capturing pawn is pinned, while our EPD key does not. We confirmed this with a test position. In those rare cases one position splits into two entries, slightly under-counting it but never giving a wrong result for the entries themselves. We accept this.

**Collisions:** with 64 bits, two different positions sharing a hash is very unlikely at the scale we expect, and would only blend the stats of two positions. We accept this too.

### Why a table instead of the in-memory graph

The graph precomputes counts for one fixed set of filters. Each new filter (player, colour, rating) would multiply the counts stored on every position. With a table, a filter is a `WHERE` clause. The graph also has to fit in memory, which the Lichess dumps won't.

The graph's rules carry over: position identity, merging of move orders, and counting a game once per position.

## Trade-offs of this design

### Concurrent writes

DuckDB is built for analytical queries, not many simultaneous writers. **This doesn't affect us for now, because we have no live write path:**

- Population data is written by a single batch job, into Parquet files that are never modified afterwards. Any number of processes can read them.
- A scouted player's games are cached in their own file, written by the one job fetching that player. They never go into the shared dataset.

Background fetches in Phase 5 will need transactional job status and a request queue (see [A scouted player](#a-scouted-player-online)). Those go in SQLite or Postgres as a separate small store, which we won't add until then.

### Partitioning

The dataset is partitioned by month (`played_at_month=2026-11/`), which matches how Lichess publishes its dumps and suits time-based splits. New months only add files.

**Partitioning alone won't make our main query fast.** "What is played from this position?" usually spans every month, so no partition can be skipped. What helps is sorting rows by `position_hash` within each file, so DuckDB can skip row groups using Parquet's min/max statistics. Parquet has no indexes, so this sort order takes their place. **To validate.**

We won't partition by rating tier at first. Combined with months, it multiplies the number of small files, and it only helps queries that filter on rating. We'd revisit this if measurements show a need.

Queries over the whole population can use a derived aggregate table of counts by position, move, rating band, time-control band and month. We'll add it only if the raw table proves too slow. **To validate.**

### Walking variations

Moving from pointers to SQL makes deep traversal more expensive, but the main use cases mostly avoid it:

- **Transpositions need no traversal.** Move orders that reach the same position share a hash, so a single lookup covers them all.
- **`ls` and `stats` are single-position lookups.** They need the current position's hash, and they can compute the next one in Python using the move.
- **`tree` runs level by level** from Python, with a depth limit and one query per level. We'll use recursive SQL only if this proves too slow.

## Speed limits

The offline and online paths are limited by different things, so they get different fixes.

Parsing and hashing throughput, measured on one core of a development machine with 3,000 synthetic 80-ply games using `chess.pgn.read_game` and a Zobrist hash per move. Real games may differ. **To validate.**

| Work per game | Games per second |
| ------------- | ---------------- |
| Parse only | 205 |
| Parse, then hash the first 20 plies | 146 |
| Parse, then hash the first 40 plies | 107 |
| Parse, then hash all 80 plies | 53 |

Parsing the whole game sets the ceiling, even when we only keep its opening.

### Population data (offline)

**Ingestion is the bottleneck here.** Lichess publishes tens of millions of games a month, and 10 million games at 146 games per second is about 19 hours on one core. Our options, in the order we'd try them:

1. **Sample.** A model doesn't need every game. Stratified sampling by rating and time control also gives better balance.
2. **Limit depth, and stop parsing there.** Store moves up to a fixed ply, and try a `python-chess` visitor that skips the rest of each game, which could lift the parsing ceiling.
3. **Run in parallel.** Split each month's file across processes, with one Parquet file per worker.
4. **Cache.** Look up `(parent hash, move)` before setting up a board. Openings repeat heavily, so this should cut hashing, though not parsing.
5. **Use a faster parser** in a compiled language, if the above aren't enough.

### A scouted player (online)

**Ingestion isn't the problem here, but the download probably is.** Even a very active player has only tens of thousands of games, so parsing is bounded and stays small next to the download:

| Games | Parse and hash 20 plies (one core) | Download at about 20 games per second |
| ----- | ---------------------------------- | ------------------------------------- |
| 1,000 | 7 seconds | 50 seconds |
| 10,000 | 70 seconds | 8 minutes |
| 50,000 | 6 minutes | 42 minutes |

The 20 games per second comes from informal reports, as we haven't found an official figure. Lichess also asks clients to make one request at a time and to wait a full minute after an HTTP 429. **To validate** with a real download.

This shapes the online path:

- **Fetch a limited number of recent games by default.** Recent games best reflect what someone plays now, and most reports shouldn't need a player's full history. The right limit is an open question.
- **Cache each player's games, and fetch only what's new.** Repeat scouting then costs little.
- **Treat a first-time scout as a background job with visible progress**, as it can outlast a normal web request. This is a Phase 5 concern.
- **Keep Lichess requests in one queue** across the whole app, to respect the one-at-a-time limit. Several users scouting at once would wait their turn.

## Target layout

Folders appear when a phase needs them, so `models/` arrives in Phase 2 and `interfaces/api/` in Phase 5.

```
src/chessscout/
    domain/         game.py, position.py
    ingest/         pgn.py, lichess.py, cache.py, openings.py
    storage/        moves_table.py
    services/       explorer.py, scouting.py
    models/         base.py (Predictor), popularity.py, ...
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
| `position_graph.py`, `graph_builder.py`, `stats.py` | `services/` for now, then removed | Replaced by `storage/` and `services/explorer.py` |

The moves above are done, apart from adding the hash, which arrives with `storage/` when something uses it. The graph lives in `services/` until the table replaces it.

**Order of work:**

1. ~~Add `domain/`, move modules into their layers, and turn on `import-linter`.~~ Done, with no change in behaviour.
2. Test the real Lichess API, including its download rate and fetching only new games, and measure parsing speed on a real dump.
3. Build `storage/`, then validate partitioning and sort order with real data.
4. Move the explorer onto the table, carrying its tests over, then remove the graph.

## Open questions for Phase 1

- How many games and what ply limit give enough data at a reasonable size?
- Does sorting by `position_hash` make lookups fast enough, or do we need the aggregate table?
- How high is the cache hit rate during ingestion on real games?
- What is the real Lichess download rate, with and without a token?
- How many recent games does a useful report need? That sets the default fetch limit and the wait for a first-time scout.
