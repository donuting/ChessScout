"""build_tree: shape, names, and agreement with a brute-force count over the dataframe."""
import pandas as pd
import pytest

from move_tree import MoveTree
from tests.conftest import GAME_ROWS, OPENINGS, make_games
from tree_builder import build_tree


def brute_plays(games: pd.DataFrame, sequence: list[str], tc: int) -> int:
    return sum(1 for moves, game_tc in zip(games["moves"], games["time_control"])
               if game_tc == tc and moves[:len(sequence)] == sequence)


def brute_wins(games: pd.DataFrame, sequence: list[str], tc: int, winner: str) -> int:
    return sum(1 for moves, game_tc, result in zip(games["moves"], games["time_control"], games["winner"])
               if game_tc == tc and result == winner and moves[:len(sequence)] == sequence)


def all_nodes(node: MoveTree):
    yield node
    for child in node.next_moves:
        yield from all_nodes(child)


def test_every_node_matches_brute_force_counts(games, tree):
    for node in all_nodes(tree):
        sequence = node.get_path()
        for tc in (60, 180, 300):
            plays = brute_plays(games, sequence, tc)
            assert node.data.get_plays(tc) == plays
            for winner in ("white", "black", "draw"):
                expected = brute_wins(games, sequence, tc, winner) / plays if plays else 0.0
                assert node.data.get_winrate(winner, tc) == pytest.approx(expected)
            previous = brute_plays(games, sequence[:-1], tc)
            expected_rate = plays / previous if (sequence and previous) else (1.0 if plays else 0.0)
            assert node.data.get_playrate(tc) == pytest.approx(expected_rate)


def test_tree_contains_exactly_the_played_positions(tree):
    assert sorted(child.move for child in tree.next_moves) == ["d4", "e4"]
    e4 = tree.get_child("e4")
    assert e4 is not None
    assert sorted(child.move for child in e4.next_moves) == ["c5", "e5"]
    e5 = e4.get_child("e5")
    assert e5 is not None
    assert [child.move for child in e5.next_moves] == ["Nf3"]


def test_move_sequences_are_stored_on_the_nodes(tree):
    e4 = tree.get_child("e4")
    assert e4 is not None
    e5 = e4.get_child("e5")
    assert e5 is not None
    assert e5.data.move_sequence == ["e4", "e5"]


def test_names_attach_only_to_documented_openings(tree):
    e4 = tree.get_child("e4")
    assert e4 is not None
    assert e4.data.name == "King's Pawn Game"
    e5 = e4.get_child("e5")
    assert e5 is not None
    assert e5.data.name == "Open Game"
    c5 = e4.get_child("c5")
    assert c5 is not None
    assert c5.data.name is None


def test_max_plies_limits_depth(games):
    shallow = build_tree(games, OPENINGS, max_plies=1)
    assert sorted(child.move for child in shallow.next_moves) == ["d4", "e4"]
    for child in shallow.next_moves:
        assert child.next_moves == []
    # but the counts still cover every game that reached that position
    e4 = shallow.get_child("e4")
    assert e4 is not None
    assert e4.data.get_plays(180) == 4


def test_zero_plies_gives_just_the_root(games):
    root = build_tree(games, OPENINGS, max_plies=0)
    assert root.next_moves == []
    assert root.data.get_plays(180) == 6


def test_games_shorter_than_max_plies_are_fine(games):
    root = build_tree(games, OPENINGS, max_plies=20)
    assert root.data.get_plays(60) == 2


def test_unplayed_openings_are_left_out_by_default(games):
    openings = {**OPENINGS, ("c4",): "English Opening"}
    root = build_tree(games, openings, max_plies=5)
    assert root.get_child("c4") is None


def test_include_unplayed_openings_adds_them_with_zero_plays(games):
    openings = {**OPENINGS, ("c4",): "English Opening", ("c4", "e5", "Nc3", "Nf6", "Nf3", "Nc6"): "too deep"}
    root = build_tree(games, openings, max_plies=5, include_unplayed_openings=True)
    c4 = root.get_child("c4")
    assert c4 is not None
    assert c4.data.name == "English Opening"
    assert c4.data.get_plays(180) == 0
    assert c4.data.get_playrate(180) == 0.0
    assert c4.get_child("e5") is None  # deeper than max_plies


def test_empty_games_give_an_empty_root():
    empty = make_games([])
    root = build_tree(empty, OPENINGS)
    assert root.next_moves == []
    assert root.data.time_controls == []


def test_rows_without_a_move_list_are_skipped():
    rows = GAME_ROWS + [(float("nan"), 180, "white", "AAAAAAAA")]
    root = build_tree(make_games(rows), OPENINGS)
    assert root.data.get_plays(180) == 6  # unchanged


def test_no_openings_means_no_names(games):
    root = build_tree(games)
    e4 = root.get_child("e4")
    assert e4 is not None
    assert e4.data.name is None
