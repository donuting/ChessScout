"""storage.moves_table: rows, writing, and queries, checked against the position graph."""
import glob
from datetime import datetime, timezone

import chess
import duckdb
import pytest

from chessscout.domain.game import Game, Result
from chessscout.domain.position import position_hash
from chessscout.storage.moves_table import (HashCache, MoveFilter, MovesTable, compact, game_key, rows_for_game,
                                            rows_to_table, write_games, write_rows)
from tests.conftest import CYCLE_ROWS, GAME_ROWS, TRANSPOSITION_ROWS, make_games

OCTOBER = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
SEPTEMBER = datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc)


def hash_after(*moves: str) -> int:
    board = chess.Board()
    for move in moves:
        board.push_san(move)
    return position_hash(board)


START = hash_after()


def table_of(tmp_path, games, max_plies=20) -> MovesTable:
    write_games(str(tmp_path / "moves"), games, max_plies)
    return MovesTable(str(tmp_path / "moves"))


# ---------------------------------------------------------------- rows

def test_rows_follow_the_game_and_end_with_the_position_reached():
    game = Game(moves=("e4", "e5", "Nf3"), result=Result.WHITE, time_control=180, increment=2,
                white="alice", black="bob", white_rating=1500, black_rating=1600, played_at=OCTOBER, game_id="AbCd1234")
    rows = rows_for_game(game, max_plies=20)
    assert [(row[1], row[2], row[3], row[4], row[5], row[6]) for row in rows] == [
        (0, START, "e4", "white", "alice", 1500),
        (1, hash_after("e4"), "e5", "black", "bob", 1600),
        (2, hash_after("e4", "e5"), "Nf3", "white", "alice", 1500),
        (3, hash_after("e4", "e5", "Nf3"), None, "black", "bob", 1600),
    ]
    assert {row[0] for row in rows} == {"AbCd1234"}
    assert {(row[7], row[8], row[10], row[11], row[12]) for row in rows} == {(180, 2, "white", False, "2026-10")}


def test_rows_stop_at_max_plies():
    rows = rows_for_game(Game(moves=("e4", "e5", "Nf3")), max_plies=2)
    assert [row[3] for row in rows] == ["e4", "e5", None]


def test_a_game_with_no_moves_has_one_row():
    rows = rows_for_game(Game(), max_plies=20)
    assert [(row[1], row[2], row[3]) for row in rows] == [(0, START, None)]
    assert rows[0][12] == "unknown"


def test_rows_end_before_an_illegal_move():
    rows = rows_for_game(Game(moves=("e4", "Ke5", "Nf3")), max_plies=20)
    assert [row[3] for row in rows] == ["e4", None]


def test_rows_after_returning_to_a_position_are_marked():
    rows = rows_for_game(Game(moves=("Nf3", "Nf6", "Ng1", "Ng8", "e4")), max_plies=20)
    # The move back to the start (Ng8) still counts; from the repeated start position on, nothing does.
    assert [(row[3], row[11]) for row in rows] == [
        ("Nf3", False), ("Nf6", False), ("Ng1", False), ("Ng8", False), ("e4", True), (None, True)]


def test_cache_gives_the_same_rows():
    games = make_games(GAME_ROWS + TRANSPOSITION_ROWS + CYCLE_ROWS)
    cache = HashCache()
    first = [rows_for_game(game, 20, cache) for game in games]
    again = [rows_for_game(game, 20, cache) for game in games]
    assert first == again == [rows_for_game(game, 20) for game in games]
    assert cache.hits > 0


def test_game_key_uses_the_source_id_or_the_contents():
    assert game_key(Game(game_id="AbCd1234")) == "AbCd1234"
    assert game_key(Game(moves=("e4",))) == game_key(Game(moves=("e4",)))
    assert game_key(Game(moves=("e4",))) != game_key(Game(moves=("d4",)))


# ---------------------------------------------------------------- files

def test_files_are_partitioned_by_month_and_sorted_by_position(tmp_path):
    games = [Game(moves=("e4", "e5", "Nf3", "Nc6"), played_at=OCTOBER), Game(moves=("d4", "d5"), played_at=SEPTEMBER),
             Game(moves=("c4",))]
    write_games(str(tmp_path / "moves"), games, 20)
    files = glob.glob(str(tmp_path / "moves" / "**" / "*.parquet"), recursive=True)
    assert sorted(path.split("month=")[1].split("\\")[0].split("/")[0] for path in files) == ["2026-09", "2026-10", "unknown"]
    for path in files:
        hashes = [row[0] for row in duckdb.connect().execute(f"SELECT position_hash FROM read_parquet('{path}')").fetchall()]
        assert hashes == sorted(hashes)


def test_writing_again_adds_files(tmp_path):
    root = str(tmp_path / "moves")
    write_games(root, [Game(moves=("e4",))], 20)
    write_games(root, [Game(moves=("d4",))], 20)
    with MovesTable(root) as table:
        assert table.position_outcomes(START).games == 2


def test_writing_no_rows_does_nothing(tmp_path):
    write_rows(str(tmp_path / "moves"), rows_to_table([]))
    assert not (tmp_path / "moves").exists()


def test_write_games_reports_what_it_wrote(tmp_path):
    result = write_games(str(tmp_path / "moves"), [Game(moves=("e4", "e5")), Game()], 20, batch_rows=2)
    assert (result.games, result.rows) == (2, 4)
    with MovesTable(str(tmp_path / "moves")) as table:
        assert table.count_rows() == 4


# ---------------------------------------------------------------- agreement with a brute-force count

def counted_rows(game: Game) -> list[tuple[int, object]]:
    """
    Return (position hash, move) for each position the game counts at, the slow and obvious way:
    replay it, and stop counting at the first position it had already visited. The move that led
    back there still counts. The last position has no move.
    """
    board = chess.Board()
    positions, moves = [position_hash(board)], list(game.moves)
    for move in moves:
        board.push_san(move)
        positions.append(position_hash(board))
    rows = []
    for i, current in enumerate(positions):
        if current in positions[:i]:
            break
        rows.append((current, moves[i] if i < len(moves) else None))
    return rows


SHUFFLE_ROWS = [(["Nf3", "Nf6", "Ng1", "Ng8", "e4"], 180, "white", "A"), (["Nf3", "d5"], 180, "black", "A")]


@pytest.mark.parametrize("rows", [GAME_ROWS, TRANSPOSITION_ROWS, CYCLE_ROWS, SHUFFLE_ROWS])
def test_counts_match_a_brute_force_replay(tmp_path, rows):
    games = make_games(rows)
    with table_of(tmp_path, games) as table:
        positions = {position for game in games for position, _ in counted_rows(game)}
        for position in positions:
            for tc in (60, 180, 300):
                at_tc = [game for game in games if game.time_control == tc]
                reached = [game for game in at_tc if any(p == position for p, _ in counted_rows(game))]
                outcomes = table.position_outcomes(position, MoveFilter(time_controls=[tc]))
                assert outcomes.games == len(reached)
                for result in Result:
                    expected = sum(game.result == result for game in reached) / len(reached) if reached else 0.0
                    assert outcomes.rate(result) == pytest.approx(expected)
                expected_moves: dict[str, int] = {}
                for game in at_tc:
                    for p, move in counted_rows(game):
                        if p == position and isinstance(move, str):
                            expected_moves[move] = expected_moves.get(move, 0) + 1
                found = table.move_outcomes(position, MoveFilter(time_controls=[tc]))
                assert {m.move: m.outcomes.games for m in found} == expected_moves


def test_max_plies_filter_follows_games_for_fewer_moves(tmp_path):
    with table_of(tmp_path, make_games(GAME_ROWS)) as table:
        where = MoveFilter(time_controls=[180], max_plies=1)
        assert table.position_outcomes(hash_after("e4"), where).games == 4
        assert table.move_outcomes(hash_after("e4"), where) == []
        assert {m.move: m.outcomes.games for m in table.move_outcomes(START, where)} == {"e4": 4, "d4": 1}


def test_the_move_back_to_an_earlier_position_counts(tmp_path):
    shuffle = make_games([(["Nf3", "Nf6", "Ng1", "Ng8", "e4"], 180, "white", "A")])
    with table_of(tmp_path, shuffle) as table:
        assert table.position_outcomes(START).games == 1  # still once per position
        assert [m.move for m in table.move_outcomes(START)] == ["Nf3"]
        back = table.move_outcomes(hash_after("Nf3", "Nf6", "Ng1"))
        assert [(m.move, m.outcomes.games) for m in back] == [("Ng8", 1)]


def test_transposed_positions_are_one_position(tmp_path):
    with table_of(tmp_path, make_games(TRANSPOSITION_ROWS)) as table:
        assert table.position_outcomes(hash_after("d4", "Nf6", "c4")).games == 3
        assert hash_after("d4", "Nf6", "c4") == hash_after("c4", "Nf6", "d4")
        assert table.incoming_moves(hash_after("d4", "Nf6", "c4")) == 2
        assert table.incoming_moves(hash_after("d4", "Nf6", "c4", "e6")) == 1
        assert table.incoming_moves(START) == 0


def test_rows_record_the_previous_position():
    rows = rows_for_game(Game(moves=("e4", "e5")), max_plies=20)
    assert [row[13] for row in rows] == [None, START, hash_after("e4")]


def test_an_empty_folder_answers_without_errors(tmp_path):
    with MovesTable(str(tmp_path / "nothing")) as table:
        assert not table.has_data()
        assert table.position_outcomes(START).games == 0
        assert table.move_outcomes(START) == []
        assert table.incoming_moves(START) == 0
        assert table.most_common_time_control() is None
        assert table.time_controls() == [] and table.count_rows() == 0
        assert table.moves_from([START]) == {}
        assert table.latest_played_at() is None


def test_moves_from_answers_many_positions_like_move_outcomes(tmp_path):
    with table_of(tmp_path, make_games(GAME_ROWS)) as table:
        positions = [START, hash_after("e4"), hash_after("e4", "e5"), hash_after("d4", "d5")]
        where = MoveFilter(time_controls=[180])
        found = table.moves_from(positions, where)
        for position in positions:
            assert found.get(position, []) == table.move_outcomes(position, where)
        assert hash_after("d4", "d5") not in found  # games ended there: left out
        assert table.moves_from([]) == {}


# ---------------------------------------------------------------- filters

@pytest.fixture
def players(tmp_path):
    games = [
        Game(moves=("e4", "e5"), result=Result.WHITE, time_control=180, white="Alice", black="bob",
             white_rating=1500, black_rating=2000, played_at=OCTOBER),
        Game(moves=("d4", "d5"), result=Result.BLACK, time_control=60, white="bob", black="alice",
             white_rating=2100, black_rating=1400, played_at=SEPTEMBER),
        Game(moves=("e4", "c5"), result=Result.DRAW, time_control=180, white="carol", black="alice",
             white_rating=1800, black_rating=1450, played_at=OCTOBER),
    ]
    with table_of(tmp_path, games) as table:
        yield table


def moves_from_start(table, **filters):
    return {m.move: m.outcomes.games for m in table.move_outcomes(START, MoveFilter(**filters))}


def test_no_filter_counts_everything(players):
    assert moves_from_start(players) == {"e4": 2, "d4": 1}


def test_player_filter_counts_their_turns_ignoring_case(players):
    assert moves_from_start(players, player="alice") == {"e4": 1}
    replies = players.move_outcomes(hash_after("e4"), MoveFilter(player="ALICE"))
    assert [(m.move, m.outcomes.games) for m in replies] == [("c5", 1)]


def test_player_and_color_filter(players):
    assert moves_from_start(players, player="bob", color="white") == {"d4": 1}
    assert moves_from_start(players, player="bob", color="black") == {}


def test_rating_filter_uses_the_player_to_move(players):
    assert moves_from_start(players, min_rating=1700) == {"d4": 1, "e4": 1}
    assert moves_from_start(players, max_rating=1600) == {"e4": 1}


def test_time_control_and_month_filters(players):
    assert moves_from_start(players, time_controls=[60]) == {"d4": 1}
    assert moves_from_start(players, months=["2026-10"]) == {"e4": 2}


def test_outcomes_are_counted_by_result(players):
    outcomes = players.position_outcomes(START)
    assert (outcomes.games, outcomes.white_wins, outcomes.black_wins, outcomes.draws) == (3, 1, 1, 1)
    assert outcomes.rate(Result.DRAW) == pytest.approx(1 / 3)


def test_moves_are_ordered_most_played_first(players):
    assert [m.move for m in players.move_outcomes(START)] == ["e4", "d4"]


def test_an_unknown_position_has_no_games(players):
    assert players.position_outcomes(12345).games == 0
    assert players.move_outcomes(12345) == []


def test_time_controls_are_listed(players):
    assert players.time_controls() == [60, 180]


def test_most_common_time_control(players):
    assert players.most_common_time_control() == 180


# ---------------------------------------------------------------- compaction

def parquet_files(root):
    return sorted(glob.glob(str(root / "**" / "*.parquet"), recursive=True))


def test_compact_merges_each_month_into_one_sorted_file(tmp_path):
    root = tmp_path / "moves"
    for _ in range(3):
        write_games(str(root), make_games(GAME_ROWS) + [Game(moves=("c4", "e5"), played_at=OCTOBER)], 20)
    write_games(str(root), [Game(moves=("g3",), played_at=SEPTEMBER)], 20)
    with MovesTable(str(root)) as table:
        before = (table.count_rows(), [(m.move, m.outcomes.games) for m in table.move_outcomes(START)])
    assert len(parquet_files(root)) == 7
    assert compact(str(root)) == 2  # October and unknown had several files; September had one
    files = parquet_files(root)
    assert len(files) == 3
    with MovesTable(str(root)) as table:
        assert (table.count_rows(), [(m.move, m.outcomes.games) for m in table.move_outcomes(START)]) == before
    for path in files:
        con = duckdb.connect()
        hashes = [row[0] for row in con.execute(f"SELECT position_hash FROM read_parquet('{path}')").fetchall()]
        columns = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}', hive_partitioning = false)").fetchall()]
        assert hashes == sorted(hashes)
        assert "month" not in columns  # it comes from the folder name
    assert not glob.glob(str(root / "**" / "*.tmp"), recursive=True)


def test_compacting_again_changes_nothing(tmp_path):
    root = tmp_path / "moves"
    write_games(str(root), make_games(GAME_ROWS), 20)
    write_games(str(root), make_games(GAME_ROWS), 20)
    compact(str(root))
    files = parquet_files(root)
    assert compact(str(root)) == 0
    assert parquet_files(root) == files


def test_latest_played_at(tmp_path):
    games = [Game(moves=("e4",), played_at=datetime(2026, 9, 1, 12, tzinfo=timezone.utc)),
             Game(moves=("d4",), played_at=datetime(2026, 9, 1, 23, 59, 59, tzinfo=timezone.utc)), Game(moves=("c4",))]
    with table_of(tmp_path, games) as table:
        assert table.latest_played_at() == datetime(2026, 9, 1, 23, 59, 59, tzinfo=timezone.utc)
