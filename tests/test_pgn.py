"""ingest.pgn: PGN header edge cases and tournament tagging."""
import pytest

from chessscout.domain.game import Game, Result
from chessscout.ingest.pgn import read_pgn, read_pgn_text, tournament_from_filename


def pgn(moves="1. e4 e5 2. Nf3", **headers) -> str:
    """Return one PGN game with the given headers (Event and Result get defaults)."""
    tags = {"Event": "Casual game", "Result": "1-0", **headers}
    tag_lines = "\n".join(f'[{key} "{value}"]' for key, value in tags.items() if value is not None)
    return f"{tag_lines}\n\n{moves} {tags.get('Result') or '*'}\n\n"


def single(text: str, **kwargs) -> Game:
    games = list(read_pgn_text(text, **kwargs))
    assert len(games) == 1
    return games[0]


# ---------------------------------------------------------------- basic parsing

def test_a_full_lichess_style_game_is_read_completely():
    game = single(pgn(WhiteElo="1500", BlackElo="1600", TimeControl="180+2", Termination="Normal",
                      Opening="Sicilian Defense", Event="Rated Blitz tournament https://lichess.org/tournament/45UeSiXu"))
    assert game == Game(moves=("e4", "e5", "Nf3"), result=Result.WHITE, time_control=180, increment=2,
                        white_rating=1500, black_rating=1600, opening="Sicilian Defense", termination="Normal",
                        tournament="45UeSiXu")


def test_no_text_gives_no_games():
    assert list(read_pgn_text("")) == []


def test_several_games_in_one_text():
    games = list(read_pgn_text(pgn("1. e4", Result="1-0") + pgn("1. d4", Result="0-1") + pgn("1. c4", Result="1/2-1/2")))
    assert [game.result for game in games] == [Result.WHITE, Result.BLACK, Result.DRAW]
    assert [game.moves[0] for game in games] == ["e4", "d4", "c4"]


def test_san_includes_captures_and_checkmate():
    game = single(pgn("1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7#"))
    assert game.moves == ("e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#")


def test_san_includes_castling():
    game = single(pgn("1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6", Result="*"))
    assert game.moves[6] == "O-O"


def test_san_is_normalised_by_the_board_not_copied_from_the_text():
    # The text claims a check that isn't one; the stored move is the board's SAN.
    game = single(pgn("1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6 5. Nxe5+ Nxe5", Result="*"))
    assert game.moves[8] == "Nxe5"


def test_game_with_no_moves_has_no_moves():
    assert single(pgn("", Result="*")).moves == ()


# ---------------------------------------------------------------- header edge cases

@pytest.mark.parametrize("value, time_control, increment", [
    ("180+0", 180, 0), ("300+17", 300, 17), ("600", 600, 0), ("60+1", 60, 1),
    ("-", None, None),  # unlimited / correspondence-style
    ("1/86400", None, None),  # daily correspondence
    ("", None, None), ("abc", None, None), ("N/A", None, None), ("60+abc", None, None),
])
def test_time_control_values(value, time_control, increment):
    game = single(pgn(TimeControl=value))
    assert (game.time_control, game.increment) == (time_control, increment)


def test_missing_time_control_header_is_unknown():
    game = single(pgn())
    assert game.time_control is None and game.increment is None


@pytest.mark.parametrize("result, expected", [
    ("1-0", Result.WHITE), ("0-1", Result.BLACK), ("1/2-1/2", Result.DRAW), ("*", None), ("garbage", None),
])
def test_result_values(result, expected):
    assert single(pgn(Result=result)).result == expected


def test_missing_result_header_counts_as_unfinished():
    assert single(pgn(Result=None)).result is None


def test_missing_optional_headers_are_none():
    game = single(pgn())
    assert game.white_rating is None
    assert game.black_rating is None
    assert game.opening is None
    assert game.termination is None


@pytest.mark.parametrize("value", ["?", "", "abc", "-1"])
def test_unusable_rating_is_none(value):
    assert single(pgn(WhiteElo=value)).white_rating is None


def test_missing_event_header_does_not_break_tagging():
    assert single(pgn(Event=None)).tournament is None


@pytest.mark.parametrize("variant", ["Chess960", "Crazyhouse", "King of the Hill", "chess960"])
def test_variant_games_are_skipped(variant):
    games = list(read_pgn_text(pgn("1. e4", Variant=variant) + pgn("1. d4")))
    assert [game.moves[0] for game in games] == ["d4"]


def test_explicit_standard_variant_is_kept():
    assert len(list(read_pgn_text(pgn(Variant="Standard")))) == 1


# ---------------------------------------------------------------- tournament tagging

def test_tournament_from_event_url():
    event = "Rated Bullet tournament https://lichess.org/tournament/tqzGNmOv"
    assert single(pgn(Event=event)).tournament == "tqzGNmOv"


def test_event_url_beats_the_default():
    event = "Rated Bullet tournament https://lichess.org/tournament/tqzGNmOv"
    assert single(pgn(Event=event), tournament="zzzzzzzz").tournament == "tqzGNmOv"


def test_default_tags_games_without_a_tournament_in_their_event():
    assert single(pgn(Event="Rated Blitz game"), tournament="45UeSiXu").tournament == "45UeSiXu"


@pytest.mark.parametrize("name, expected", [
    ("data/games/lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn", "45UeSiXu"),
    ("lichess_tournament_2025.03.26_G0j0ZKLB_2000-superblitz (1).pgn", "G0j0ZKLB"),
    ("lichess_tournament_45UeSiXu.pgn", "45UeSiXu"),
    ("C:\\games\\lichess_tournament_2025.03.24_aByKLmHE_daily-superblitz.pgn", "aByKLmHE"),
    ("my_games.pgn", None),
    ("lichess_db_standard_rated_2015-05.pgn", None),
    ("lichess_tournament_short.pgn", None),
])
def test_tournament_from_filename(name, expected):
    assert tournament_from_filename(name) == expected


# ---------------------------------------------------------------- reading files

def test_read_pgn_reads_several_files_and_tags_by_filename(tmp_path):
    first = tmp_path / "lichess_tournament_2025.03.25_45UeSiXu_daily-blitz.pgn"
    second = tmp_path / "lichess_tournament_2025.03.25_tqzGNmOv_daily-bullet.pgn"
    first.write_text(pgn("1. e4", TimeControl="180+0") + pgn("1. d4", TimeControl="180+0"), encoding="utf-8")
    second.write_text(pgn("1. c4", TimeControl="60+0"), encoding="utf-8")
    games = list(read_pgn([str(first), str(second)]))
    assert [game.tournament for game in games] == ["45UeSiXu", "45UeSiXu", "tqzGNmOv"]
    assert [game.time_control for game in games] == [180, 180, 60]


def test_read_pgn_handles_non_ascii_names(tmp_path):
    path = tmp_path / "games.pgn"
    path.write_text(pgn("1. e4", White="José Ñandú", Black="李"), encoding="utf-8")
    assert len(list(read_pgn([str(path)]))) == 1


def test_read_pgn_empty_file(tmp_path):
    path = tmp_path / "empty.pgn"
    path.write_text("", encoding="utf-8")
    assert list(read_pgn([str(path)])) == []


def test_read_pgn_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(read_pgn([str(tmp_path / "nope.pgn")]))


def test_read_pgn_no_files():
    assert list(read_pgn([])) == []


def test_read_pgn_produces_games_one_at_a_time(tmp_path):
    path = tmp_path / "games.pgn"
    path.write_text(pgn("1. e4") + pgn("1. d4"), encoding="utf-8")
    games = read_pgn([str(path)])
    assert next(games).moves == ("e4",)
    assert next(games).moves == ("d4",)


# ---------------------------------------------------------------- reading only the opening

def test_max_plies_keeps_only_the_first_moves():
    games = list(read_pgn_text(pgn("1. e4 e5 2. Nf3 Nc6 3. Bb5"), max_plies=3))
    assert games[0].moves == ("e4", "e5", "Nf3")


def test_max_plies_zero_keeps_no_moves_but_the_game():
    game = single(pgn("1. e4 e5"), max_plies=0)
    assert game.moves == () and game.result == Result.WHITE


def test_moves_after_max_plies_are_not_checked():
    # The illegal move is past the limit, so it doesn't matter.
    assert single(pgn("1. e4 e5 2. Ke5"), max_plies=2).moves == ("e4", "e5")


def test_reading_stops_at_an_illegal_move():
    assert single(pgn("1. e4 e5 2. Ke5 Nc6")).moves == ("e4", "e5")


def test_variations_and_comments_are_ignored():
    assert single(pgn("1. e4 { best by test } (1. d4 d5) 1... e5 2. Nf3")).moves == ("e4", "e5", "Nf3")


def test_games_from_a_set_up_position_are_skipped():
    text = pgn("1. e4", SetUp="1", FEN="4k3/8/8/8/8/8/4P3/4K3 w - - 0 1") + pgn("1. d4")
    assert [game.moves for game in read_pgn_text(text)] == [("d4",)]


def test_players_date_and_lichess_id_are_read():
    game = single(pgn(White="alice", Black="?", UTCDate="2026.10.01", UTCTime="13:45:00",
                      Site="https://lichess.org/AbCd1234"))
    assert (game.white, game.black, game.game_id) == ("alice", None, "AbCd1234")
    assert game.played_at is not None and game.played_at.isoformat() == "2026-10-01T13:45:00+00:00"


def test_titles_are_read():
    game = single(pgn(WhiteTitle="BOT", BlackTitle="GM"))
    assert (game.white_title, game.black_title) == ("BOT", "GM")
    assert single(pgn()).white_title is None


# ---------------------------------------------------------------- compressed files and splitting

def compress(path, text):
    import zstandard
    path.write_bytes(zstandard.ZstdCompressor().compress(text.encode("utf-8")))
    return str(path)


def test_read_pgn_reads_zstandard_files(tmp_path):
    path = compress(tmp_path / "games.pgn.zst", pgn("1. e4") + pgn("1. d4"))
    assert [game.moves for game in read_pgn([path])] == [("e4",), ("d4",)]


def test_a_truncated_compressed_file_raises_unless_allowed(tmp_path):
    from chessscout.domain.errors import GameSourceError
    from chessscout.ingest.pgn import TruncatedFileError
    games = "".join(pgn(f"1. {move}", Site=f"https://lichess.org/g{i:07d}")
                    for i, move in enumerate(["e4", "d4", "c4", "Nf3"] * 500))
    import zstandard
    compressor = zstandard.ZstdCompressor().compressobj()
    # Several blocks, as in a real dump: half the file then still holds whole blocks to decode.
    chunks = [games[i:i + 4000] for i in range(0, len(games), 4000)]
    full = b"".join(compressor.compress(chunk.encode()) + compressor.flush(zstandard.COMPRESSOBJ_FLUSH_BLOCK)
                    for chunk in chunks) + compressor.flush()
    (tmp_path / "full.pgn.zst").write_bytes(full)
    cut = tmp_path / "cut.pgn.zst"
    cut.write_bytes(full[:len(full) // 2])
    with pytest.raises(TruncatedFileError):
        list(read_pgn([str(cut)]))
    assert issubclass(TruncatedFileError, GameSourceError)
    assert 0 < len(list(read_pgn([str(cut)], allow_truncated=True))) < 2000
    assert len(list(read_pgn([str(tmp_path / "full.pgn.zst")]))) == 2000


def test_an_empty_compressed_file_counts_as_truncated(tmp_path):
    from chessscout.ingest.pgn import TruncatedFileError
    (tmp_path / "empty.pgn.zst").write_bytes(b"")
    with pytest.raises(TruncatedFileError):
        list(read_pgn([str(tmp_path / "empty.pgn.zst")]))


def test_split_pgn_keeps_whole_games_together(tmp_path):
    from chessscout.ingest.pgn import split_pgn, split_pgn_text
    text = "".join(pgn(f"1. {move}") for move in ("e4", "d4", "c4", "Nf3", "g3"))
    path = tmp_path / "games.pgn"
    path.write_text(text, encoding="utf-8")
    chunks = list(split_pgn(str(path), 2))
    assert [count for count, _ in chunks] == [2, 2, 1]
    assert "".join(chunk for _, chunk in chunks) == text
    assert [[g.moves[0] for g in read_pgn_text(chunk)] for _, chunk in chunks] == [["e4", "d4"], ["c4", "Nf3"], ["g3"]]
    assert list(split_pgn_text(text, 2)) == chunks


def test_a_file_of_several_compressed_frames_is_read_whole(tmp_path):
    import zstandard
    compressor = zstandard.ZstdCompressor()
    path = tmp_path / "frames.pgn.zst"
    path.write_bytes(compressor.compress(pgn("1. e4").encode()) + compressor.compress(pgn("1. d4").encode()))
    assert [game.moves for game in read_pgn([str(path)])] == [("e4",), ("d4",)]


def test_a_tournament_url_must_end_with_the_id():
    # Nine characters is no Lichess id: the first eight of them aren't taken for one.
    event = "Rated Bullet tournament https://lichess.org/tournament/tqzGNmOvX"
    assert single(pgn(Event=event)).tournament is None


def test_the_compressed_reader_hands_out_every_byte_in_order_whatever_the_read_size(tmp_path):
    from chessscout.ingest.pgn import _ZstdReader
    text = "".join(pgn(f"1. e4 e5 2. Nf3 {i}") for i in range(200)).encode("utf-8")
    path = compress(tmp_path / "games.pgn.zst", text.decode("utf-8"))
    for size in (1, 7, 4096, len(text) + 10):
        reader, got, buffer = _ZstdReader(open(path, "rb"), path, False), bytearray(), bytearray(size)
        while True:
            count = reader.readinto(buffer)
            if not count:
                break
            got += buffer[:count]
        reader.close()
        assert bytes(got) == text
