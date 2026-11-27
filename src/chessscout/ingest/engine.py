"""
Evaluate positions with a chess engine that speaks UCI, such as Stockfish
(https://stockfishchess.org), through python-chess.

The engine is a separate program, not a Python package, so find_engine looks for it. Each
position is searched with one thread to a fixed number of nodes, after clearing the engine's
memory, so a position gets the same evaluation whatever was evaluated before it, on any machine
with the same engine. Several engines can run side by side, one per worker.

Evaluations are in centipawns from White's point of view. A forced mate counts as MATE, less the
plies to it, and a position that is already over counts as MATE (checkmate) or 0 (a draw).
"""
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Mapping, Optional, Sequence

import chess
import chess.engine

from chessscout.ingest.cache import read_text, write_text

# 50,000 nodes takes about 0.2 s a position on one core of the development machine, and lands
# within about 20 centipawns of a search ten times as long in most middlegame positions.
DEFAULT_NODES = 50_000
MATE = 100_000

DEFAULT_CACHE_DIR = "data/evals"

# Anything that opens an engine from its path (replaced with a fake in tests).
EngineOpener = Callable[[str], Any]


def open_uci(path: str) -> chess.engine.SimpleEngine:
    """Start the UCI engine at path."""
    return chess.engine.SimpleEngine.popen_uci(path)


def find_engine(path: Optional[str] = None) -> Optional[str]:
    """
    Return the engine to use: path if given, else the STOCKFISH environment variable, else
    stockfish on the PATH. None if there is none.
    """
    for candidate in (path, os.environ.get("STOCKFISH")):
        if candidate:
            return candidate
    return shutil.which("stockfish")


def engine_name(path: str, open_engine: EngineOpener = open_uci) -> str:
    """Return the name the engine at path gives itself, e.g. 'Stockfish 19'."""
    engine = open_engine(path)
    try:
        return str(engine.id.get("name", os.path.basename(path)))
    finally:
        engine.quit()


def centipawns(board: chess.Board, engine: Any, nodes: int = DEFAULT_NODES) -> int:
    """Return the engine's evaluation of board, in centipawns for White."""
    if board.is_checkmate():
        return -MATE if board.turn == chess.WHITE else MATE
    if board.is_game_over():
        return 0
    # A new game object each time makes python-chess send ucinewgame, which clears the engine's memory.
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes), game=object())
    score = info["score"].white().score(mate_score=MATE)
    return int(score)


def evaluate(boards: Sequence[chess.Board], path: str, nodes: int = DEFAULT_NODES, workers: int = 1,
             open_engine: EngineOpener = open_uci) -> list[int]:
    """Return the evaluation of each board, in order, with workers engines side by side."""
    workers = max(1, min(workers, len(boards)))
    results: list[int] = [0] * len(boards)

    def work(start: int) -> None:
        engine = open_engine(path)
        try:
            engine.configure({"Threads": 1})
            for i in range(start, len(boards), workers):
                results[i] = centipawns(boards[i], engine, nodes)
        finally:
            engine.quit()

    if boards:
        with ThreadPoolExecutor(workers) as pool:
            for done in [pool.submit(work, start) for start in range(workers)]:
                done.result()
    return results


def evaluate_cached(boards: Mapping[str, chess.Board], path: str, nodes: int = DEFAULT_NODES, workers: int = 1,
                    cache_dir: Optional[str] = DEFAULT_CACHE_DIR, open_engine: EngineOpener = open_uci) -> dict[str, int]:
    """
    Return the evaluation of each board, by the same keys. Positions already evaluated with as
    many nodes are read from cache_dir (None turns the cache off), and new ones are added to it.
    """
    cache = os.path.join(cache_dir, f"engine_{nodes}.json") if cache_dir else None
    known: dict[str, int] = json.loads(read_text(cache) or "{}") if cache else {}
    by_fen = {key: board.fen() for key, board in boards.items()}
    missing = list(dict.fromkeys(fen for fen in by_fen.values() if fen not in known))
    if missing:
        known.update(zip(missing, evaluate([chess.Board(fen) for fen in missing], path, nodes, workers, open_engine)))
        if cache:
            write_text(cache, json.dumps(known, separators=(",", ":")))
    return {key: known[fen] for key, fen in by_fen.items()}


__all__ = ["DEFAULT_CACHE_DIR", "DEFAULT_NODES", "MATE", "centipawns", "engine_name", "evaluate", "evaluate_cached",
           "find_engine", "open_uci"]
