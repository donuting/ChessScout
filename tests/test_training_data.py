"""models.encoding, storage.training_examples, MovesTable.games and services.training_data."""
from datetime import datetime, timezone

import chess
import pytest

from chessscout.domain.game import Game
from chessscout.domain.position import position_key
from chessscout.models.encoding import NO_SQUARE, BoardFields, board_fields, board_from_fields
from chessscout.services.training_data import (TRAIN_FILE, VALIDATION_FILE, ExportExistsError, export_training_data,
                                               game_examples, is_validation_game)
from chessscout.storage.moves_table import GameMoves, MoveFilter, MovesTable, write_games
from chessscout.storage.training_examples import SCHEMA, ExampleWriter, read_examples

SEPTEMBER = datetime(2026, 9, 1, 1, 0, tzinfo=timezone.utc)
LATER = datetime(2026, 9, 1, 5, 0, tzinfo=timezone.utc)


def board_after(*moves: str) -> chess.Board:
    board = chess.Board()
    for move in moves:
        board.push_san(move)
    return board


def game(game_id, moves, played_at=SEPTEMBER, white_rating=1500, black_rating=1700, time_control=180):
    return Game(moves=tuple(moves), white="w", black="b", white_rating=white_rating, black_rating=black_rating,
                time_control=time_control, played_at=played_at, game_id=game_id)


# ---------------------------------------------------------------- encoding

@pytest.mark.parametrize("moves", [
    (),
    ("e4",),  # a double push with no pawn to capture it: no en passant square
    ("e4", "Nf6", "e5", "d5"),  # en passant possible
    ("e4", "e5", "Ke2"),  # White lost both castling rights
    ("h4", "a5", "Rh3", "Ra6"),  # each side lost one
    ("e4", "d5", "exd5", "c6", "dxc6", "Nf6", "cxb7", "e6", "bxa8=Q"),  # a promotion
])
def test_fields_rebuild_the_same_position(moves):
    board = board_after(*moves)
    assert position_key(board_from_fields(board_fields(board))) == position_key(board)


def test_fields_mark_each_piece_and_colour():
    fields = board_fields(chess.Board())
    assert fields.white == chess.BB_RANK_1 | chess.BB_RANK_2
    assert fields.black == chess.BB_RANK_7 | chess.BB_RANK_8
    assert fields.kings == chess.BB_E1 | chess.BB_E8
    assert fields.white_to_move


def test_en_passant_only_when_a_capture_is_possible():
    assert board_fields(board_after("e4")).en_passant == NO_SQUARE
    assert board_fields(board_after("e4", "Nf6", "e5", "d5")).en_passant == chess.D6


def test_castling_bits():
    assert board_fields(board_after("e4", "e5", "Ke2")).castling == 4 | 8
    assert board_fields(board_after("h4", "a5", "Rh3", "Ra6")).castling == 2 | 4


# ---------------------------------------------------------------- example files

def test_writer_and_reader_round_trip(tmp_path):
    path = str(tmp_path / "out" / "examples.parquet")
    rows = [(1, 2, 3, 4, 5, 6, 7, 8, True, 15, -1, 1500, 180, 0, "e2e4"),
            (1, 2, 3, 4, 5, 6, 7, 2**63, False, 0, 20, None, None, 1, "e7e5")]
    with ExampleWriter(path, rows_per_group=1) as writer:
        for row in rows:
            writer.add(row)
    assert writer.rows == 2
    table = read_examples(str(tmp_path / "out"))
    assert table.schema == SCHEMA
    assert [tuple(r.values()) for r in table.to_pylist()] == rows


# ---------------------------------------------------------------- reading games back

def test_games_returns_each_games_counted_moves_in_order(tmp_path):
    write_games(str(tmp_path / "moves"), [game("g1", ["e4", "e5", "Nf3"]), game("g2", ["d4"])], max_plies=20)
    with MovesTable(str(tmp_path / "moves")) as table:
        found = sorted(table.games(buckets=3), key=lambda g: g.game_id)
    assert [(g.game_id, g.moves, g.ratings, g.time_control) for g in found] == [
        ("g1", ["e4", "e5", "Nf3"], [1500, 1700, 1500], 180),
        ("g2", ["d4"], [1500], 180),
    ]
    assert found[0].played_at == SEPTEMBER


def test_games_stop_where_the_table_stops_counting(tmp_path):
    # The knights go out and back: the 4th move returns to the start, so what follows isn't counted.
    write_games(str(tmp_path / "moves"), [game("g1", ["Nf3", "Nf6", "Ng1", "Ng8", "e4", "e5"])], max_plies=20)
    with MovesTable(str(tmp_path / "moves")) as table:
        assert [g.moves for g in table.games()] == [["Nf3", "Nf6", "Ng1", "Ng8"]]


def test_games_respect_played_before_and_max_plies(tmp_path):
    write_games(str(tmp_path / "moves"), [game("early", ["e4", "e5", "Nf3"]), game("late", ["d4"], LATER)],
                max_plies=20)
    with MovesTable(str(tmp_path / "moves")) as table:
        found = list(table.games(MoveFilter(played_before=LATER, max_plies=2)))
    assert [(g.game_id, g.moves) for g in found] == [("early", ["e4", "e5"])]


def test_games_refuse_filters_that_would_leave_holes(tmp_path):
    write_games(str(tmp_path / "moves"), [game("g1", ["e4"])], max_plies=20)
    with MovesTable(str(tmp_path / "moves")) as table, pytest.raises(ValueError):
        list(table.games(MoveFilter(player="w")))


# ---------------------------------------------------------------- exporting

def test_game_examples_hold_the_position_before_each_move():
    rows, skipped = game_examples(GameMoves("g1", ["e4", "e5", "Qh5"], [1500, 1700, 1500], 180, None))
    assert skipped == 0
    assert [(row[11], row[12], row[13], row[14]) for row in rows] == [
        (1500, 180, 0, "e2e4"), (1700, 180, 1, "e7e5"), (1500, 180, 2, "d1h5")]
    rebuilt = board_from_fields(BoardFields(*rows[2][:11]))
    assert position_key(rebuilt) == position_key(board_after("e4", "e5"))


def test_game_examples_stop_at_an_illegal_move():
    rows, skipped = game_examples(GameMoves("g1", ["e4", "e4", "Nf3"], [1, 2, 3], None, None))
    assert len(rows) == 1 and skipped == 2


def test_validation_games_are_chosen_by_id_and_in_about_the_share_asked():
    ids = [f"game{i}" for i in range(4000)]
    chosen = [i for i in ids if is_validation_game(i, 0.1)]
    assert chosen == [i for i in ids if is_validation_game(i, 0.1)]
    assert 300 < len(chosen) < 500
    assert set(chosen) <= {i for i in ids if is_validation_game(i, 0.2)}


def test_export_writes_every_counted_move_once(tmp_path):
    games = [game(f"g{i}", ["e4", "e5", "Nf3", "Nc6"] if i % 2 else ["d4", "d5"]) for i in range(40)]
    write_games(str(tmp_path / "moves"), games, max_plies=20)
    report = export_training_data(str(tmp_path / "moves"), str(tmp_path / "out"), validation_share=0.3, buckets=4)
    train = read_examples(str(tmp_path / "out" / TRAIN_FILE))
    validation = read_examples(str(tmp_path / "out" / VALIDATION_FILE))
    assert report.games == 40
    assert (report.train_examples, report.validation_examples) == (train.num_rows, validation.num_rows)
    assert train.num_rows + validation.num_rows == 20 * 4 + 20 * 2
    assert 0 < report.validation_games < 40
    assert report.bytes > 0
    first_moves = [m for m, p in zip(train["move"].to_pylist(), train["ply"].to_pylist()) if p == 0]
    assert set(first_moves) == {"e2e4", "d2d4"}


def test_export_can_hold_back_nothing_or_everything(tmp_path):
    write_games(str(tmp_path / "moves"), [game(f"g{i}", ["e4"]) for i in range(5)], max_plies=20)
    none_held = export_training_data(str(tmp_path / "moves"), str(tmp_path / "a"), validation_share=0.0)
    all_held = export_training_data(str(tmp_path / "moves"), str(tmp_path / "b"), validation_share=1.0)
    assert (none_held.train_examples, none_held.validation_examples) == (5, 0)
    assert (all_held.train_examples, all_held.validation_examples) == (0, 5)


def test_export_stops_after_max_games_and_refuses_a_used_folder(tmp_path):
    write_games(str(tmp_path / "moves"), [game(f"g{i}", ["e4"]) for i in range(5)], max_plies=20)
    report = export_training_data(str(tmp_path / "moves"), str(tmp_path / "out"), max_games=2)
    assert report.games == 2
    with pytest.raises(ExportExistsError):
        export_training_data(str(tmp_path / "moves"), str(tmp_path / "out"))
