"""MoveTree: the structure only."""
from chess_data import ChessData
from move_tree import MoveTree


def make_root() -> MoveTree:
    return MoveTree("", ChessData([]))


def test_root_has_empty_path_and_no_parent():
    root = make_root()
    assert root.get_path() == []
    assert root.parent is None
    assert root.next_moves == []


def test_add_child_links_parent_and_builds_path():
    root = make_root()
    e4 = root.add_child("e4", ChessData(["e4"]))
    e5 = e4.add_child("e5", ChessData(["e4", "e5"]))
    assert e5.parent is e4
    assert e4.parent is root
    assert e5.get_path() == ["e4", "e5"]
    assert e4.get_path() == ["e4"]


def test_add_child_twice_returns_the_existing_child():
    root = make_root()
    first = root.add_child("e4", ChessData(["e4"], name="first"))
    second = root.add_child("e4", ChessData(["e4"], name="second"))
    assert second is first
    assert first.data.name == "first"
    assert len(root.next_moves) == 1


def test_get_child_missing_returns_none():
    assert make_root().get_child("e4") is None


def test_next_moves_keep_insertion_order():
    root = make_root()
    for move in ("d4", "e4", "c4"):
        root.add_child(move, ChessData([move]))
    assert [child.move for child in root.next_moves] == ["d4", "e4", "c4"]
