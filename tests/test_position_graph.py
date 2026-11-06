"""Position and MoveEdge: the structure only."""
import pytest

from chessscout.domain.game import Result
from chessscout.services.position_graph import Position


def test_new_position_has_no_moves():
    position = Position("start")
    assert position.moves == []
    assert position.get_move("e4") is None
    assert position.incoming == 0


def test_add_move_links_source_and_target():
    start, after = Position("start"), Position("after")
    edge = start.add_move("e4", after)
    assert edge.source is start
    assert edge.target is after
    assert start.get_move("e4") is edge
    assert after.incoming == 1


def test_add_move_twice_returns_the_existing_move():
    start, first, second = Position("start"), Position("first"), Position("second")
    edge = start.add_move("e4", first)
    assert start.add_move("e4", second) is edge
    assert edge.target is first
    assert first.incoming == 1
    assert second.incoming == 0
    assert len(start.moves) == 1


def test_moves_keep_insertion_order():
    start = Position("start")
    for move in ("d4", "e4", "c4"):
        start.add_move(move, Position(move))
    assert [edge.san for edge in start.moves] == ["d4", "e4", "c4"]


def test_a_position_can_have_several_incoming_moves():
    a, b, shared = Position("a"), Position("b"), Position("shared")
    a.add_move("x", shared)
    b.add_move("y", shared)
    assert shared.incoming == 2


def test_playrate_is_relative_to_the_source_position():
    start, after = Position("start"), Position("after")
    edge = start.add_move("e4", after)
    for winner in (Result.WHITE, Result.BLACK, Result.WHITE):
        start.stats.record_game(180, winner)
    edge.stats.record_game(180, Result.WHITE)
    edge.stats.record_game(180, Result.WHITE)
    assert edge.get_playrate(180) == pytest.approx(2 / 3)


def test_playrate_is_zero_when_the_source_has_no_games_for_that_tc():
    start, after = Position("start"), Position("after")
    edge = start.add_move("e4", after)
    edge.stats.record_game(180, Result.WHITE)
    assert edge.get_playrate(180) == 0.0


def test_playrate_per_time_control_is_independent():
    start, after = Position("start"), Position("after")
    edge = start.add_move("e4", after)
    start.stats.record_game(180, Result.WHITE)
    start.stats.record_game(180, Result.WHITE)
    start.stats.record_game(60, Result.WHITE)
    edge.stats.record_game(180, Result.WHITE)
    edge.stats.record_game(60, Result.WHITE)
    assert edge.get_playrate(180) == 0.5
    assert edge.get_playrate(60) == 1.0
