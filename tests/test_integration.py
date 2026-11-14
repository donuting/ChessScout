"""End-to-end: PGN text -> games -> moves table -> explorer -> scripted CLI session."""
import builtins

from chessscout.ingest.pgn import read_pgn_text
from chessscout.interfaces.cli.shell import Traverser
from chessscout.services.explorer import open_explorer
from chessscout.services.games import count_by_tournament, filter_games, store_games

GAMES = "".join(
    f'[Event "Rated Blitz tournament https://lichess.org/tournament/{tid}"]\n[TimeControl "{tc}+0"]\n'
    f'[Result "{result}"]\n\n{moves} {result}\n\n'
    for tid, tc, result, moves in [
        ("AAAAAAAA", 180, "1-0", "1. e4 e5 2. Nf3 Nc6"),
        ("AAAAAAAA", 180, "0-1", "1. e4 e5 2. Nf3 Nf6"),
        ("AAAAAAAA", 180, "1/2-1/2", "1. e4 c5"),
        ("BBBBBBBB", 60, "1-0", "1. d4 d5 2. c4"),
        ("BBBBBBBB", 60, "1-0", "1. e4 e5"),
    ])

ECO = {("e4",): "King's Pawn Game", ("e4", "e5"): "Open Game", ("d4",): "Queen's Pawn Game"}


def explorer_of(tmp_path, games, max_plies=5):
    folder = str(tmp_path / "moves")
    store_games(games, folder, max_plies)
    return open_explorer(folder, max_plies, ECO)


def test_scripted_session(monkeypatch, capsys, tmp_path):
    feed = iter(["ls desc", "cd e4", "ls", "cd e5/Nf3", "stats", "cd ../../..", "settc 60", "ls played",
                 "cd zzz", "timecontrols", "exit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(feed))
    with explorer_of(tmp_path, list(read_pgn_text(GAMES))) as explorer:
        Traverser(explorer, default_tc=180).interactive()
    out = capsys.readouterr().out
    assert "Open Game" in out
    assert "PLAYS: 2" in out  # /e4/e5/Nf3 at 180
    assert "Set global timecontrol to 60." in out
    assert "cd: Could not navigate path zzz" in out
    assert "Time controls available: 60 sec, 180 sec" in out


def test_tournament_tags_flow_through_to_filtering(tmp_path):
    games = list(read_pgn_text(GAMES))
    assert count_by_tournament(games) == {"AAAAAAAA": 3, "BBBBBBBB": 2}
    with explorer_of(tmp_path, filter_games(games, tournaments=["BBBBBBBB"])) as only_b:
        assert sorted(report.move for report in only_b.moves((), 60)) == ["d4", "e4"]
        assert only_b.position((), 180).outcomes.games == 0
        assert only_b.position((), 60).outcomes.games == 2


def test_the_explorer_is_driven_by_the_games_not_the_opening_book(tmp_path):
    with explorer_of(tmp_path, list(read_pgn_text(GAMES))) as explorer:
        assert explorer.position(("e4", "c5"), 180).name is None  # not a named opening, but it was played
        assert not explorer.can_play((), "c4")  # never played as a first move
