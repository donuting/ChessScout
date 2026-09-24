"""openings_reader: parsing the ECO .tsv files."""
import pytest

from openings_reader import _clean_moves, get_openings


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


def test_get_openings_respects_max_moves(tmp_path):
    write_eco(tmp_path, {"c": [("C20", "Open Game", "1. e4 e5"), ("C44", "Scotch", "1. e4 e5 2. Nf3 Nc6 3. d4")]})
    assert list(get_openings(str(tmp_path), 2)) == [("e4", "e5")]
    assert len(get_openings(str(tmp_path), 5)) == 2
    assert len(get_openings(str(tmp_path), -1)) == 2


def test_get_openings_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_openings(str(tmp_path))
