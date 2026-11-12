"""services.explorer: the questions any interface can ask."""
import pytest

from chessscout.services.explorer import available_time_controls, list_moves, opening_names
from chessscout.services.graph_builder import build_graph
from tests.conftest import follow, make_games


def sans(moves) -> list[str]:
    return [edge.san for edge in moves]


def test_list_moves_defaults_to_the_order_first_seen(graph):
    assert sans(list_moves(graph, 180)) == ["e4", "d4"]


def test_list_moves_sorts_by_playrate(graph):
    assert sans(list_moves(graph, 180, "desc")) == ["e4", "d4"]
    assert sans(list_moves(graph, 180, "asc")) == ["d4", "e4"]


def test_list_moves_played_keeps_moves_with_games_at_this_time_control(graph):
    assert sans(list_moves(follow(graph, "e4"), 60, "played")) == ["e5"]
    assert sans(list_moves(follow(graph, "e4"), 180, "played")) == ["e5", "c5"]
    assert list_moves(graph, 300, "played") == []


def test_available_time_controls_leaves_out_unknown_and_zero():
    root = build_graph(make_games([(["e4"], 180, "white", "x"), (["e4"], None, "white", "x"), (["e4"], 0, "white", "x")]))
    assert available_time_controls(root) == [180]


def test_opening_names_respects_the_limit():
    assert ("e4", "e5") in opening_names(2)
    assert all(len(sequence) <= 2 for sequence in opening_names(2))


def test_opening_names_reports_missing_files(monkeypatch):
    def missing(max_moves):
        raise FileNotFoundError("a.tsv")

    monkeypatch.setattr("chessscout.services.explorer.get_openings", missing)
    with pytest.raises(FileNotFoundError):
        opening_names(2)
