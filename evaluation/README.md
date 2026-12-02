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

## Comparing with Maia-2

The `maia2_*.json` files compare [Maia-2](https://github.com/CSSLab/maia2) with ChessScout's network, on the same players and moves (see [Comparing with Maia-2](../docs/writeup.md#comparing-with-maia-2)):

| File | Moves | What's scored |
| --- | --- | --- |
| `maia2_opening_validation.json` | validation, plies 1-20 | Maia-2, the network and the fine-tuned network, alone and behind player history |
| `maia2_late_validation.json` | validation, plies 11-60 | the same, skipping the first 10 plies as the Maia papers do |
| `maia2_blend_validation.json` | validation, plies 1-20 | blends of Maia-2 and the fine-tuned network: 3 weights, geometric or linear, at 4 history strengths |
| `maia2_blend_test.json` | test, plies 1-20 | the blend chosen on validation only (geometric, weight 0.5, strength 1), against both networks |

They were made by the scripts that became `chessscout compare-maia`, which gives the same numbers (checked on two players). It needs the `maia` extra, which pins PyTorch 2.8, so it may need an environment of its own. Maia-2's weights are downloaded into `data/maia2_models/` the first time. Each run takes from about 25 minutes to a few hours on a 4-core laptop CPU, mostly running Maia-2:

```
chessscout compare-maia --validation
chessscout compare-maia --validation --span late
chessscout compare-maia --validation --blends 0.25,0.5,0.75,0.25:linear,0.5:linear,0.75:linear --strengths 0.5,1,2,4
chessscout compare-maia --blends 0.5 --strengths 1,2
```

The validation runs above score history at strengths 0.5, 1 and 2 by default; the saved opening and late files also include 0.25 and 4.
