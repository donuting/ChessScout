"""build_graph: shape, names, merging of positions, and agreement with a brute-force count."""
from typing import Iterator

import chess
import pytest

from chessscout.domain.game import Game, Result
from chessscout.domain.position import position_key
from chessscout.services.graph_builder import build_graph, index_openings_by_position
from chessscout.services.position_graph import MoveEdge, Position
from tests.conftest import CYCLE_ROWS, GAME_ROWS, OPENINGS, TRANSPOSITION_ROWS, follow, make_games


def keys_of_game(moves: tuple[str, ...]) -> list[str]:
    """Return the key of every position a game passes through, by replaying it on a board."""
    board = chess.Board()
    keys = [position_key(board)]
    for move in moves:
        board.push_san(move)
        keys.append(position_key(board))
    return keys


def brute_position(games: list[Game], key: str, tc: int, result: Result | None = None) -> int:
    """Count the games that passed through the position, the slow and obvious way."""
    return sum(1 for game in games
               if game.time_control == tc and (result is None or game.result == result)
               and key in keys_of_game(game.moves))


def brute_move(games: list[Game], source: str, target: str, tc: int) -> int:
    """Count the games that went directly from source to target, the slow and obvious way."""
    count = 0
    for game in games:
        keys = keys_of_game(game.moves)
        if game.time_control == tc and any(pair == (source, target) for pair in zip(keys, keys[1:])):
            count += 1
    return count


def all_edges(position: Position, seen: set[str] | None = None) -> Iterator[MoveEdge]:
    seen = set() if seen is None else seen
    if position.key in seen:
        return
    seen.add(position.key)
    for edge in position.moves:
        yield edge
        yield from all_edges(edge.target, seen)


@pytest.mark.parametrize("rows", [GAME_ROWS, TRANSPOSITION_ROWS, CYCLE_ROWS])
def test_every_position_and_move_matches_brute_force_counts(rows):
    games = make_games(rows)
    root = build_graph(games, max_plies=20)
    edges = list(all_edges(root))
    assert edges
    for edge in edges:
        for tc in (60, 180, 300):
            target = edge.target.key
            plays = brute_position(games, target, tc)
            assert edge.target.stats.get_plays(tc) == plays
            for result in Result:
                expected = brute_position(games, target, tc, result) / plays if plays else 0.0
                assert edge.target.stats.get_winrate(result, tc) == pytest.approx(expected)
            through = brute_move(games, edge.source.key, target, tc)
            assert edge.stats.get_plays(tc) == through
            reached = brute_position(games, edge.source.key, tc)
            assert edge.get_playrate(tc) == pytest.approx(through / reached if reached else 0.0)


def test_graph_contains_exactly_the_played_moves(graph):
    assert sorted(edge.san for edge in graph.moves) == ["d4", "e4"]
    assert sorted(edge.san for edge in follow(graph, "e4").moves) == ["c5", "e5"]
    assert [edge.san for edge in follow(graph, "e4", "e5").moves] == ["Nf3"]


# ---------------------------------------------------------------- merging positions

def test_different_move_orders_reach_the_same_position_object(transposed):
    assert follow(transposed, "d4", "Nf6", "c4") is follow(transposed, "c4", "Nf6", "d4")
    assert follow(transposed, "d4", "Nf6", "c4", "e6") is follow(transposed, "c4", "Nf6", "d4", "e6")


def test_stats_of_a_merged_position_combine_all_move_orders(transposed):
    merged = follow(transposed, "d4", "Nf6", "c4")  # the point where the two move orders meet
    assert merged.stats.get_plays(180) == 3
    assert merged.incoming == 2


def test_moves_from_a_merged_position_combine_all_move_orders(transposed):
    merged = follow(transposed, "d4", "Nf6", "c4", "e6")
    nc3, nf3 = merged.get_move("Nc3"), merged.get_move("Nf3")
    assert nc3 is not None and nf3 is not None
    assert nc3.stats.get_plays(180) == 2
    assert nc3.get_playrate(180) == pytest.approx(2 / 3)
    assert nc3.stats.get_winrate(Result.WHITE, 180) == 0.5
    assert nf3.get_playrate(180) == pytest.approx(1 / 3)


def test_playrate_of_each_incoming_move_is_about_its_own_source(transposed):
    """Merging doesn't blur what came before: each route keeps its own count."""
    after_d4_line = follow(transposed, "d4", "Nf6").get_move("c4")
    after_c4_line = follow(transposed, "c4", "Nf6").get_move("d4")
    assert after_d4_line is not None and after_c4_line is not None
    assert after_d4_line.stats.get_plays(180) == 1
    assert after_c4_line.stats.get_plays(180) == 2


def test_same_pieces_with_different_castling_rights_stay_separate():
    # The pieces end up on the same squares, but moving the rook lost White's kingside castling.
    lost_rights = ["Nf3", "Nf6", "Rg1", "Ng8", "Rh1", "Nf6"]
    kept_rights = ["Nf3", "Nf6"]
    root = build_graph(make_games([(lost_rights, 180, "white", "A"), (kept_rights, 180, "black", "A")]), max_plies=20)
    assert follow(root, *lost_rights) is not follow(root, *kept_rights)


def test_en_passant_only_matters_when_it_is_legal():
    # After 1. e4 no black pawn can capture en passant, so it is the same as reaching it by
    # transposition: the key must not contain a capture square that can't be used.
    board = chess.Board()
    board.push_san("e4")
    assert position_key(board).endswith(" b KQkq -")
    # After 1. e4 d5 2. e5 f5, the capture exf6 is possible, so the position is different.
    board = chess.Board()
    for move in ("e4", "d5", "e5", "f5"):
        board.push_san(move)
    assert position_key(board).endswith(" w KQkq f6")


def test_en_passant_moves_can_be_followed_through_the_graph():
    moves = ["e4", "d5", "e5", "f5", "exf6"]
    root = build_graph(make_games([(moves, 180, "white", "A")]), max_plies=20)
    assert follow(root, *moves).stats.get_plays(180) == 1


def test_a_game_returning_to_a_position_stops_counting_there():
    """Otherwise it would count twice, and play rates from a position could pass 100%."""
    shuffling = ["Nf3", "Nf6", "Ng1", "Ng8", "e4"]  # back at the start after four moves
    root = build_graph(make_games([(shuffling, 180, "white", "A")]), max_plies=20)
    assert root.stats.get_plays(180) == 1
    assert root.get_move("e4") is None
    edge = follow(root, "Nf3", "Nf6", "Ng1").get_move("Ng8")
    assert edge is None


def test_play_rates_from_a_position_never_add_up_to_more_than_one():
    shuffling = (["Nf3", "Nf6", "Ng1", "Ng8", "e4"], 180, "white", "A")
    root = build_graph(make_games([shuffling, (["d4"], 180, "white", "A")]), max_plies=20)
    assert sum(edge.get_playrate(180) for edge in root.moves) <= 1.0


def test_cycle_across_different_games_can_be_built_and_walked():
    root = build_graph(make_games(CYCLE_ROWS), max_plies=20)
    knights_home = follow(root, "e4", "e5", "Nf3", "Nc6", "Ng1")
    after_shuffle = follow(knights_home, "Nf6", "Nc3", "Ng8")
    assert follow(after_shuffle, "Nb1") is knights_home  # going round really does come back
    assert list(all_edges(root))  # and walking it still ends


def test_an_illegal_move_ends_the_game_keeping_what_came_before():
    root = build_graph(make_games([(["e4", "Ke5", "Nf3"], 180, "white", "A")]), max_plies=5)
    after_e4 = follow(root, "e4")
    assert after_e4.stats.get_plays(180) == 1
    assert after_e4.moves == []


# ---------------------------------------------------------------- names

def test_names_attach_only_to_documented_openings(graph):
    assert follow(graph, "e4").name == "King's Pawn Game"
    assert follow(graph, "e4", "e5").name == "Open Game"
    assert follow(graph, "e4", "c5").name is None


def test_an_opening_is_named_however_it_was_reached():
    openings = {("d4", "Nf6", "c4", "e6"): "Indian Game"}
    root = build_graph(make_games(TRANSPOSITION_ROWS), openings, max_plies=5)
    assert follow(root, "c4", "Nf6", "d4", "e6").name == "Indian Game"


def test_index_uses_the_shortest_line_when_several_reach_a_position():
    openings = {("Nf3", "Nf6", "Ng1", "Ng8", "e4"): "long way round", ("e4",): "King's Pawn Game"}
    names = index_openings_by_position(openings)
    assert list(names.values()) == ["King's Pawn Game"]


def test_index_skips_a_line_with_an_illegal_move():
    assert index_openings_by_position({("e4", "Ke5"): "nonsense"}) == {}


def test_no_openings_means_no_names(games):
    assert follow(build_graph(games), "e4").name is None


# ---------------------------------------------------------------- limits and odd input

def test_max_plies_limits_depth(games):
    shallow = build_graph(games, OPENINGS, max_plies=1)
    assert sorted(edge.san for edge in shallow.moves) == ["d4", "e4"]
    for edge in shallow.moves:
        assert edge.target.moves == []
    # but the counts still cover every game that reached that position
    assert follow(shallow, "e4").stats.get_plays(180) == 4


def test_zero_plies_gives_just_the_root(games):
    root = build_graph(games, OPENINGS, max_plies=0)
    assert root.moves == []
    assert root.stats.get_plays(180) == 6


def test_games_shorter_than_max_plies_are_fine(games):
    root = build_graph(games, OPENINGS, max_plies=20)
    assert root.stats.get_plays(60) == 2


def test_empty_games_give_an_empty_root():
    root = build_graph(make_games([]), OPENINGS)
    assert root.moves == []
    assert root.stats.time_controls == []


def test_games_with_no_time_control_are_followed_but_counted_apart():
    root = build_graph(make_games([(["e4"], None, "white", "A")]))
    assert follow(root, "e4").stats.get_plays(None) == 1
    assert root.stats.time_controls == []
