# The ChessScout web page and API, ready to deploy (Phase 5).
#
#   docker build -t chessscout .
#   docker run -p 7860:7860 chessscout        # then open http://localhost:7860
#
# It listens on port 7860; set PORT to change it. deploy/compose.yaml runs it on a server.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860

# Stockfish evaluates each game's position after the opening. Debian puts it in /usr/games.
RUN apt-get update \
    && apt-get install -y --no-install-recommends stockfish \
    && rm -rf /var/lib/apt/lists/*
ENV STOCKFISH=/usr/games/stockfish

# Run as an ordinary user, not root.
RUN useradd --create-home --uid 1000 scout

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# The CPU-only build of PyTorch: much smaller than the default, which bundles CUDA.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[ml,web]" \
    && rm -rf /app/src

USER scout
# Downloaded games are cached under ./data/games, here in the user's home. The folder is made
# here so that a volume mounted on it belongs to this user.
WORKDIR /home/scout
RUN mkdir -p data
EXPOSE 7860
CMD ["sh", "-c", "exec chessscout serve --host 0.0.0.0 --port \"$PORT\""]
