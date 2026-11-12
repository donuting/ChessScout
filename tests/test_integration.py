"""End-to-end: PGN text -> games -> games-driven graph -> scripted CLI session."""
import builtins

from chessscout.ingest.pgn import read_pgn_text
from chessscout.interfaces.cli.shell import Traverser
from chessscout.services.games import count_by_tournament, filter_games
from chessscout.services.graph_builder import build_graph
from tests.conftest import follow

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


def run_session(monkeypatch, capsys, commands, max_plies=5):
    games = list(read_pgn_text(GAMES))
    session = Traverser(build_graph(games, ECO, max_plies), default_tc=180)
    feed = iter(commands + ["exit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(feed))
    session.interactive()
    return capsys.readouterr().out


def test_scripted_session(monkeypatch, capsys):
    out = run_session(monkeypatch, capsys, [
        "ls desc",
        "cd e4",
        "ls",
        "cd e5/Nf3",
        "stats",
        "cd ../../..",
        "settc 60",
        "ls played",
        "cd zzz",
        "timecontrols",
    ])
    assert "Open Game" in out
    assert "PLAYS: 2" in out  # /e4/e5/Nf3 at 180
    assert "Set global timecontrol to 60." in out
    assert "cd: Could not navigate path zzz" in out
    assert "Time controls available: 60 sec, 180 sec" in out


def test_tournament_tags_flow_through_to_filtering():
    games = list(read_pgn_text(GAMES))
    assert count_by_tournament(games) == {"AAAAAAAA": 3, "BBBBBBBB": 2}
    only_b = build_graph(filter_games(games, tournaments=["BBBBBBBB"]), ECO)
    assert sorted(edge.san for edge in only_b.moves) == ["d4", "e4"]
    assert only_b.stats.get_plays(180) == 0
    assert only_b.stats.get_plays(60) == 2


def test_graph_is_driven_by_the_games_not_the_opening_book():
    root = build_graph(read_pgn_text(GAMES), ECO, max_plies=5)
    assert follow(root, "e4", "c5").name is None  # not a named opening, but it was played
    assert root.get_move("c4") is None  # never played as a first move
