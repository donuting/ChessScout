# Evaluation data

`players.csv` lists the players that predictors are tested on: 10 from each rating band, picked at random (seed 0) from the first 200 MB of the October 2026 Lichess dump. Bots and players with fewer than 5 games in that sample were left out. The `rating` column is each player's median rating in the sample, and `games` is how many games they had in it.

The games themselves aren't stored in the repository. Lichess publishes them, so anyone can rebuild the same data:

1. **The players' games.** Each player's 500 most recent standard games are downloaded from the Lichess API, and saved in `data/games/`. Later runs only download what's new.
2. **The population.** Popularity counts come from a moves table built from the first 200 MB of the September 2026 dump. It only covers the start of 1 September, so it was played before nearly all of the players' validation and test games.

```
curl -r 0-209715199 -o sep.pgn.zst https://database.lichess.org/standard/lichess_db_standard_rated_2026-09.pgn.zst
chessscout build-table sep.pgn.zst --out data/moves_2026-09-01 --allow-truncated
```

To pick the players again, the same way:

```
curl -r 0-209715199 -o oct.pgn.zst https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst
chessscout pick-players oct.pgn.zst --allow-truncated
```

`games.csv` pins which games were used, by Lichess id: 23,350 games of 49 players, downloaded on 14 November 2026. `chessscout evaluate` downloads exactly these games again, so its results don't change as the players keep playing. Without `games.csv`, it downloads each player's 500 most recent games and pins those.

`results.json` holds the results of the last `chessscout evaluate` run on the test moves: pooled scores overall, by stage of the opening and by rating band, and the differences between predictors with their 95% ranges. The saved run includes the network (`--network data/nets/net_32x4_full.pt`), whose weights aren't in the repository: `chessscout train --examples 0 --validate-every 1000 --out data/nets/net_32x4_full.pt` trains it again with the same settings.
