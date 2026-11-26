# The ChessScout web page and API, ready to deploy (Phase 5).
#
#   docker build -t chessscout .
#   docker run -p 7860:7860 chessscout        # then open http://localhost:7860
#
# Port 7860 is what Hugging Face Spaces expects; set PORT to change it.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860

# Run as an ordinary user (uid 1000, as Hugging Face Spaces requires), not root.
RUN useradd --create-home --uid 1000 scout

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# The CPU-only build of PyTorch: much smaller than the default, which bundles CUDA.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[ml,web]" \
    && rm -rf /app/src

USER scout
# Downloaded games are cached under ./data/games, here in the user's home.
WORKDIR /home/scout
EXPOSE 7860
CMD ["sh", "-c", "exec chessscout serve --host 0.0.0.0 --port \"$PORT\""]
