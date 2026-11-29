"""ingest.engine: evaluating positions, with a fake engine so Stockfish isn't needed (one test uses it if it's there)."""
import json
import threading
from contextlib import closing

import chess
import chess.engine
import pytest

from chessscout.ingest import engine


class FakeEngine:
    """Evaluates a position as 10 centipawns for White per piece White has more than Black."""
    opened = 0
    lock = threading.Lock()

    def __init__(self):
        with FakeEngine.lock:
            FakeEngine.opened += 1
        self.id = {"name": "Fake 1"}
        self.analysed = []
        self.options = {}
        self.closed = False

    def configure(self, options):
        self.options.update(options)

    def analyse(self, board, limit, game=None):
        self.analysed.append((board.fen(), limit.nodes))
        balance = chess.popcount(board.occupied_co[chess.WHITE]) - chess.popcount(board.occupied_co[chess.BLACK])
        return {"score": chess.engine.PovScore(chess.engine.Cp(10 * balance), chess.WHITE)}

    def quit(self):
        self.closed = True


def board(*moves):
    b = chess.Board()
    for move in moves:
        b.push_san(move)
    return b


def test_find_engine_prefers_the_path_then_the_environment(monkeypatch):
    monkeypatch.setenv("STOCKFISH", "/from/env")
    assert engine.find_engine("/given") == "/given"
    assert engine.find_engine() == "/from/env"
    monkeypatch.delenv("STOCKFISH")
    monkeypatch.setattr(engine.shutil, "which", lambda name: None)
    assert engine.find_engine() is None


def test_positions_that_are_over_need_no_search():
    fake = FakeEngine()
    mated = board("f3", "e5", "g4", "Qh4")
    assert engine.centipawns(mated, fake) == -engine.MATE
    stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert engine.centipawns(stalemate, fake) == 0
    assert fake.analysed == []


def test_evaluate_keeps_the_order_across_workers():
    engines = []

    def open_fake(path):
        engines.append(FakeEngine())
        return engines[-1]

    boards = [board(), board("e4", "d5", "exd5"), board("e4", "d5", "exd5", "Qxd5"), board("d4")] * 3
    assert engine.evaluate(boards, "fake", nodes=1000, workers=3, open_engine=open_fake) == [0, 10, 0, 0] * 3
    assert len(engines) == 3 and all(e.closed and e.options == {"Threads": 1} for e in engines)
    assert {nodes for e in engines for _, nodes in e.analysed} == {1000}
    assert engine.evaluate([], "fake", open_engine=open_fake) == []


def test_evaluate_cached_only_asks_for_new_positions(tmp_path):
    engines = []

    def open_fake(path):
        engines.append(FakeEngine())
        return engines[-1]

    first = {"a": board("e4", "d5", "exd5"), "b": board("e4"), "c": board("e4")}
    assert engine.evaluate_cached(first, "fake", 500, 1, str(tmp_path), open_fake) == {"a": 10, "b": 0, "c": 0}
    assert len(engines[0].analysed) == 2  # b and c are the same position
    with closing(engine.open_cache(str(tmp_path), 500)) as cache:
        saved = dict(cache.execute("SELECT fen, centipawns FROM evaluations"))
    assert saved[first["a"].fen()] == 10 and len(saved) == 2

    again = engine.evaluate_cached({"a": first["a"], "d": board("d4")}, "fake", 500, 1, str(tmp_path), open_fake)
    assert again == {"a": 10, "d": 0}
    assert [fen for fen, _ in engines[1].analysed] == [board("d4").fen()]
    # Nothing new: no engine is started at all.
    engine.evaluate_cached({"d": board("d4")}, "fake", 500, 1, str(tmp_path), open_fake)
    assert len(engines) == 2


def test_a_new_cache_starts_with_the_evaluations_saved_as_json(tmp_path):
    old = board("e4", "d5", "exd5")
    (tmp_path / "engine_500.json").write_text(json.dumps({old.fen(): 123}))

    def no_engine(path):
        raise AssertionError("the saved evaluation should be used")

    assert engine.evaluate_cached({"a": old}, "fake", 500, 1, str(tmp_path), no_engine) == {"a": 123}


def test_without_a_cache_nothing_is_saved(tmp_path):
    assert engine.evaluate_cached({"a": board("e4")}, "fake", 500, 1, None, lambda path: FakeEngine()) == {"a": 0}
    assert list(tmp_path.iterdir()) == []


def test_many_positions_are_looked_up_in_pieces(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "_LOOKUP_SIZE", 7)
    boards = {}
    for move in board().legal_moves:  # 20 first moves, then each of Black's 20 replies
        after = board()
        after.push(move)
        for reply in after.legal_moves:
            position = after.copy()
            position.push(reply)
            boards[f"{move}{reply}"] = position
    first = engine.evaluate_cached(boards, "fake", 500, 2, str(tmp_path), lambda path: FakeEngine())

    def no_engine(path):
        raise AssertionError("every position is saved already")

    assert engine.evaluate_cached({**boards, **boards}, "fake", 500, 2, str(tmp_path), no_engine) == first


def test_with_the_real_engine_if_there_is_one():
    path = engine.find_engine()
    if path is None:
        pytest.skip("no chess engine installed")
    assert engine.engine_name(path)
    up_a_queen = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3")
    score, again, mated = engine.evaluate([up_a_queen, up_a_queen, board("f3", "e5", "g4")], path, nodes=5000, workers=2)
    assert score > 500 and score == again  # the same position, the same evaluation, in either engine
    assert mated < -engine.MATE // 2  # Black mates in one
