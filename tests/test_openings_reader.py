"""ingest.openings: parsing the ECO .tsv files."""
import chess
import pytest

from chessscout.domain.position import position_key
from chessscout.ingest.openings import _clean_moves, get_openings
from chessscout.services.graph_builder import index_openings_by_position


def write_eco(folder, rows_by_letter):
    for letter in "abcde":
        lines = ["eco\tname\tpgn"] + [f"{eco}\t{name}\t{pgn}" for eco, name, pgn in rows_by_letter.get(letter, [])]
        (folder / f"{letter}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_clean_moves_drops_move_numbers():
    assert _clean_moves("1. e4 e5 2. Nf3 Nc6") == ["e4", "e5", "Nf3", "Nc6"]


def test_clean_moves_keeps_castling():
    assert _clean_moves("4. O-O Nf6 5. O-O-O") == ["O-O", "Nf6", "O-O-O"]


def test_get_openings_maps_move_tuples_to_names(tmp_path):
    write_eco(tmp_path, {"b": [("B00", "King's Pawn", "1. e4")], "c": [("C20", "Open Game", "1. e4 e5")]})
    assert get_openings(str(tmp_path)) == {("e4",): "King's Pawn", ("e4", "e5"): "Open Game"}


def test_get_openings_reads_names_as_utf8(tmp_path):
    """Regression: without an explicit encoding, Windows read this as GrÃ¼nfeld."""
    write_eco(tmp_path, {"d": [("D80", "Grünfeld Defense", "1. d4 Nf6 2. c4 g6 3. Nc3 d5")]})
    assert list(get_openings(str(tmp_path)).values()) == ["Grünfeld Defense"]


def test_get_openings_respects_max_moves(tmp_path):
    write_eco(tmp_path, {"c": [("C20", "Open Game", "1. e4 e5"), ("C44", "Scotch", "1. e4 e5 2. Nf3 Nc6 3. d4")]})
    assert list(get_openings(str(tmp_path), 2)) == [("e4", "e5")]
    assert len(get_openings(str(tmp_path), 5)) == 2
    assert len(get_openings(str(tmp_path), -1)) == 2


def test_bundled_openings_ship_with_the_package():
    openings = get_openings()
    assert openings[("e4", "e5")] == "King's Pawn Game"
    assert any("Grünfeld" in name for name in openings.values())


def test_every_bundled_opening_is_a_legal_line():
    """A line that can't be played would silently lose its name when indexed by position."""
    for sequence in get_openings():
        board = chess.Board()
        for move in sequence:
            board.push_san(move)


def test_bundled_openings_name_a_position_however_it_is_reached():
    names = index_openings_by_position(get_openings())
    board = chess.Board()
    for move in ("c4", "Nf6", "d4", "g6", "Nc3", "d5"):  # the Grünfeld, by an English move order
        board.push_san(move)
    assert "Grünfeld" in names[position_key(board)]


def test_get_openings_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_openings(str(tmp_path))
