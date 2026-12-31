"""services.explorer: opening names, and checking for a moves table."""
import pytest

from chessscout.services import explorer as explorer_module
from chessscout.services.explorer import has_table, opening_names, opening_names_by_hash
from chessscout.storage.moves_table import write_games
from tests.conftest import make_games


def test_opening_index_uses_the_shortest_line():
    names = opening_names_by_hash({("Nf3", "Nf6", "Ng1", "Ng8", "e4"): "long way round", ("e4",): "King's Pawn Game"})
    assert list(names.values()) == ["King's Pawn Game"]


def test_opening_index_skips_illegal_lines():
    assert opening_names_by_hash({("e4", "Ke5"): "nonsense"}) == {}


def test_opening_names_respects_the_limit():
    assert ("e4", "e5") in opening_names(2)
    assert all(len(sequence) <= 2 for sequence in opening_names(2))


def test_opening_names_reports_missing_files(monkeypatch):
    def missing(max_moves):
        raise FileNotFoundError("a.tsv")

    monkeypatch.setattr(explorer_module, "get_openings", missing)
    with pytest.raises(FileNotFoundError):
        opening_names(2)


def test_has_table(tmp_path):
    folder = str(tmp_path / "moves")
    assert not has_table(folder)
    write_games(folder, make_games(), 20)
    assert has_table(folder)
