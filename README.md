# ChessScout

Know a player's openings before the game starts. Enter a Lichess username and ChessScout shows what that player is likely to play, where they lose points, and why.

**Live site:** [chessscout.duckdns.org](https://chessscout.duckdns.org/): scout anyone on Lichess.

**Static demo:** [donuting.github.io/ChessScout](https://donuting.github.io/ChessScout/): ready-made reports on a few strong players (see [The static demo](#the-static-demo)).

**Background:** [docs/writeup.md](docs/writeup.md) explains how the evaluation is done, the baselines and network, fine-tuning per player, and the final product with results.

| Home | Scouting report | Documentation |
|---|---|---|
| [![The Home page: a username box, and a board with Fins's likeliest first moves](docs/screenshots/home.png)](docs/screenshots/home.png) | [![Fins's report as White: headline numbers, where their points go, the board and their likely moves](docs/screenshots/report.png)](docs/screenshots/report.png) | [![The Research page: the write-up with its contents and headline results](docs/screenshots/research.png)](docs/screenshots/research.png) |

## What a report shows

Pick a username and, on the live site, which speeds to include. For each colour, the report has:

- **Their likely moves.** Step through them on a board, with arrows sized by how likely each move is, and see the replies their opponents played.
- **How they score.** Their results against what the ratings predicted, with a 95% range.
- **Weak and strong spots.** The lines where they do clearly worse or better than expected. Click one to see it on the board. If no line is clear, the ones that lean that way most are shown and marked.
- **Why.** Stockfish evaluates their positions after move 12, to show whether the opening is the problem or the points go later.
- **Where their points go.** Their score split between the opening, the middlegame and the rest of the game.

## How it works

1. **Download** the player's recent games from Lichess.
2. **Fine-tune** a small network, trained on 12 million positions, on that player's moves.
3. **Evaluate** their positions with Stockfish after moves 12 and 30.
4. **Report** a tree of their likely moves, scored against what their ratings predicted.

A first report takes about a minute, and longer on a small server. See [The scouting report](docs/architecture.md#the-scouting-report-phase-5) for the details.

## Results

How often each predictor names the move played, on 31,554 test moves of 45 players:

| PREDICTOR | ACCURACY |
| --------- | -------- |
| Popularity | 30.5% |
| Player's history + popularity | 45.7% |
| Player's history + network | 59.7% |
| Player's history + fine-tuned network | **64.6%** |

See [docs/writeup.md](docs/writeup.md) for how these were measured.

## Running it yourself

You need Python 3.10 or newer.

```
git clone https://github.com/donuting/ChessScout.git
cd ChessScout
pip install -e ".[ml,web]" --extra-index-url https://download.pytorch.org/whl/cpu
chessscout serve
```

Then open http://127.0.0.1:8000. A link such as `http://127.0.0.1:8000/?u=<username>` scouts straight away.

**Stockfish** is needed for the "why" and "where their points go" parts. Install it (on Windows, `winget install Stockfish.Stockfish`; on Debian or Ubuntu, `apt install stockfish`). It is found on the `PATH` or through the `STOCKFISH` environment variable. Without it, the report leaves those parts out.

### The API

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

## Development

Install the package in editable mode with the dev tools, then run the tests and the type checker:

```
pip install -e ".[dev]"
python -m pytest
pyright
lint-imports
```

The neural move predictor needs PyTorch, which is optional. Install the CPU-only build, which is much smaller than the default, with `pip install -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cpu`. Without it, its tests are skipped.

The tests need no game files. They cover the web API, the commands, edge cases such as missing time controls and unusual PGN headers. The moves table is also checked against a brute-force count that replays every game on a board. The Lichess download code is tested against a fake server.

`lint-imports` fails if an import breaks the layering described below. All three run on every push and pull request through GitHub Actions (`.github/workflows/ci.yml`), on Python 3.10, 3.11 and 3.12.

### Code layout

The code in `src/chessscout/` is organised in layers, and imports only point downwards. [docs/architecture.md](docs/architecture.md) explains the design and every measurement behind it.

| LAYER | ROLE |
| ----- | ---- |
| `interfaces/` | Ways of using the app: the web API and page, and the command-line app. |
| `services/` | What the app does: loading games, scoring predictors, fine-tuning, and scouting a player. |
| `ingest/` | Getting games and opening names in: PGN files (plain or `.zst`), the Lichess API and its cache. |
| `storage/` | The moves table: Parquet files, written and queried with DuckDB. |
| `models/` | Move predictors behind one `Predictor` interface: so far the uniform, popularity and player-history baselines, which can back off to one another. They don't read storage themselves; services hand them what they need. |
| `domain/` | Core chess concepts: games, results and position identity. |
