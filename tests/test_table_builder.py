"""services.table_builder: serial and parallel builds give the same table."""
import zstandard
import pytest

from chessscout.services import table_builder
from chessscout.services.table_builder import TableExistsError, build_moves_table
from chessscout.storage.moves_table import MoveFilter, MovesTable
from tests.test_moves_table import START, hash_after

OPENINGS = ["1. e4 e5 2. Nf3 Nc6", "1. d4 d5 2. c4", "1. e4 c5 2. Nf3", "1. c4 Nf6 2. d4 e6", "1. d4 Nf6 2. c4 e6"]


def write_pgn(path, count):
    text = "".join(f'[Site "https://lichess.org/g{i:07d}"]\n[TimeControl "180+0"]\n[Result "1-0"]\n'
                   f'[UTCDate "2026.10.01"]\n[UTCTime "00:00:{i % 60:02d}"]\n\n{OPENINGS[i % len(OPENINGS)]} 1-0\n\n'
                   for i in range(count))
    path.write_text(text, encoding="utf-8")
    return str(path)


def summary(root):
    with MovesTable(root) as table:
        return (table.count_rows(),
                [(m.move, m.outcomes.games) for m in table.move_outcomes(START)],
                table.position_outcomes(hash_after("d4", "Nf6", "c4"), MoveFilter(max_plies=3)).games)


def test_serial_build_reports_games_rows_and_cache(tmp_path):
    report = build_moves_table([write_pgn(tmp_path / "g.pgn", 50)], str(tmp_path / "moves"))
    assert report.games == 50
    assert report.rows == summary(str(tmp_path / "moves"))[0]
    assert report.cache_hit_rate is not None and report.cache_hit_rate > 0.5


def test_parallel_build_gives_the_same_table(tmp_path, monkeypatch):
    monkeypatch.setattr(table_builder, "GAMES_PER_CHUNK", 7)
    pgn = write_pgn(tmp_path / "g.pgn", 50)
    build_moves_table([pgn], str(tmp_path / "serial"))
    report = build_moves_table([pgn], str(tmp_path / "parallel"), workers=2)
    assert report.games == 50
    assert report.cache_hit_rate is None
    assert summary(str(tmp_path / "serial")) == summary(str(tmp_path / "parallel"))


@pytest.mark.parametrize("workers", [1, 2])
def test_max_games_stops_part_way_through_a_chunk(tmp_path, monkeypatch, workers):
    monkeypatch.setattr(table_builder, "GAMES_PER_CHUNK", 7)
    pgn = write_pgn(tmp_path / "g.pgn", 50)
    report = build_moves_table([pgn, pgn], str(tmp_path / "moves"), max_games=10, workers=workers)
    assert report.games == 10
    with MovesTable(str(tmp_path / "moves")) as table:
        assert table.position_outcomes(START).games == 10


def test_max_games_counts_across_files(tmp_path, monkeypatch):
    monkeypatch.setattr(table_builder, "GAMES_PER_CHUNK", 7)
    first, second = write_pgn(tmp_path / "a.pgn", 5), write_pgn(tmp_path / "b.pgn", 50)
    assert build_moves_table([first, second], str(tmp_path / "moves"), max_games=12, workers=2).games == 12


def test_refuses_to_add_to_an_existing_table_unless_appending(tmp_path):
    pgn = write_pgn(tmp_path / "g.pgn", 5)
    build_moves_table([pgn], str(tmp_path / "moves"))
    with pytest.raises(TableExistsError):
        build_moves_table([pgn], str(tmp_path / "moves"))
    build_moves_table([pgn], str(tmp_path / "moves"), append=True)
    with MovesTable(str(tmp_path / "moves")) as table:
        assert table.position_outcomes(START).games == 10


def test_builds_from_a_compressed_file(tmp_path):
    plain = write_pgn(tmp_path / "g.pgn", 20)
    compressed = tmp_path / "g.pgn.zst"
    compressed.write_bytes(zstandard.ZstdCompressor().compress(open(plain, "rb").read()))
    assert build_moves_table([str(compressed)], str(tmp_path / "moves"), workers=2).games == 20


def test_build_compacts_unless_asked_not_to(tmp_path, monkeypatch):
    import glob
    monkeypatch.setattr(table_builder, "BATCH_ROWS", 20)  # forces several files
    pgn = write_pgn(tmp_path / "g.pgn", 30)
    build_moves_table([pgn], str(tmp_path / "loose"), compact_after=False)
    build_moves_table([pgn], str(tmp_path / "compact"))
    assert len(glob.glob(str(tmp_path / "loose" / "**" / "*.parquet"), recursive=True)) > 1
    assert len(glob.glob(str(tmp_path / "compact" / "**" / "*.parquet"), recursive=True)) == 1
    assert summary(str(tmp_path / "loose")) == summary(str(tmp_path / "compact"))
