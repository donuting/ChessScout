"""services.scouting: the scouting report, built with a stand-in predictor so PyTorch isn't needed."""
from datetime import datetime, timedelta, timezone
from typing import Optional

import chess
import pytest

from chessscout.domain.game import Game, Result
from chessscout.interfaces.cli.views import format_scouting_report
from chessscout.models.base import Prediction, Predictor, Situation, legal_moves
from chessscout.services.scouting import (LATER, OPENING, RANGE_GAMES, TIME_FORFEIT, Conversion, Performance,
                                          ReportSettings, build_report, evaluate_games,
                                          colour_of, expected_score, opening_positions, performance, win_chance)

START = datetime(2026, 10, 1, tzinfo=timezone.utc)


class Favourite(Predictor):
    """Gives the moves listed for a position (by its moves so far) the chances listed, and the rest nothing."""
    name = "favourite"

    def __init__(self, chances):
        self.chances = {}
        for line, listed in chances.items():
            board = chess.Board()
            for move in line:
                board.push_san(move)
            self.chances[board.fen()] = listed
        self.asked = []

    def predict(self, situation: Situation) -> Prediction:
        self.asked.append(situation)
        listed = self.chances.get(situation.board.fen(), {})
        return Prediction({m: listed.get(m, 0.0) for m in legal_moves(situation.board)}, True)


def known(p: Optional[Performance]) -> Performance:
    assert p is not None
    return p


def game(i, moves, white="Alice", black="bob", result: Optional[Result] = Result.WHITE, ratings=(1500, 1500)):
    return Game(moves=tuple(moves), white=white, black=black, result=result, white_rating=ratings[0],
                black_rating=ratings[1], played_at=START + timedelta(days=i), game_id=f"g{i:07d}")


def test_expected_score_is_the_elo_expectation():
    assert expected_score(1500, 1500) == 0.5
    assert expected_score(1700, 1500) + expected_score(1500, 1700) == pytest.approx(1.0)
    assert expected_score(1900, 1500) == pytest.approx(1 / (1 + 10 ** -1))


def test_performance_counts_points_for_the_right_colour():
    games = [game(0, ["e4"], result=Result.WHITE), game(1, ["e4"], result=Result.DRAW),
             game(2, ["e4"], result=Result.BLACK), game(3, ["e4"], result=None),
             Game(moves=("e4",), white="Alice", black="bob", result=Result.WHITE)]  # no ratings
    as_white = known(performance(games, chess.WHITE))
    as_black = known(performance(games, chess.BLACK))
    assert (as_white.games, as_white.score, as_white.expected) == (3, 0.5, 0.5)
    assert as_black.score == 0.5 and as_white.low is None  # too few games for a range
    assert performance([], chess.WHITE) is None


def test_performance_range_with_enough_games():
    # Against stronger opponents, a draw every game is better than expected, with no spread at all.
    draws = [game(i, ["e4"], result=Result.DRAW, ratings=(1300, 1500)) for i in range(RANGE_GAMES)]
    p = known(performance(draws, chess.WHITE))
    assert p.difference == pytest.approx(0.5 - expected_score(1300, 1500))
    assert p.low == pytest.approx(p.difference) and p.high == pytest.approx(p.difference)
    mixed = draws[:-1] + [game(99, ["e4"], result=Result.BLACK, ratings=(1300, 1500))]
    q = known(performance(mixed, chess.WHITE))
    assert q.low is not None and q.high is not None and q.low < q.difference < q.high


def test_colour_of_ignores_case():
    g = game(0, ["e4"])
    assert colour_of(g, "alice") == chess.WHITE and colour_of(g, "BOB") == chess.BLACK
    assert colour_of(g, "carol") is None


def test_the_tree_follows_her_likely_moves_and_the_replies_she_faced():
    games = ([game(i, ["e4", "e5", "Nf3"]) for i in range(5)] + [game(5 + i, ["e4", "c5", "Nf3"]) for i in range(3)]
             + [game(8, ["e4", "d5"])])
    chances = {(): {"e4": 0.7, "d4": 0.2, "c4": 0.04},  # c4 is below the 5% cut
               ("e4", "e5"): {"Nf3": 0.9}, ("e4", "c5"): {"Nf3": 0.6, "Nc3": 0.4}}
    report = build_report("alice", games, Favourite(chances), ReportSettings(min_games=3),
                          openings={("e4",): "King's Pawn", ("e4", "c5"): "Sicilian"})
    white = report.white
    assert (report.games, white.games, report.black.games) == (9, 9, 0)
    assert [(n.move, n.probability, n.games, n.by_player) for n in white.moves] == [("e4", 0.7, 9, True),
                                                                                     ("d4", 0.2, 0, True)]
    e4 = white.moves[0]
    assert e4.opening == "King's Pawn" and white.moves[1].children == ()
    # d5 was faced only once, under min_games, so it isn't followed.
    assert [(n.move, n.probability, n.games, n.by_player) for n in e4.children] == [
        ("e5", pytest.approx(5 / 9), 5, False), ("c5", pytest.approx(3 / 9), 3, False)]
    assert (e4.uci, e4.fen) == ("e2e4", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    e5, c5 = e4.children
    assert e5.opening == "King's Pawn" and c5.opening == "Sicilian"
    assert [(n.move, n.games) for n in c5.children] == [("Nf3", 3), ("Nc3", 0)]
    assert [n.move for n in e5.children] == ["Nf3"]


def test_the_tree_stops_at_max_plies_and_uses_her_latest_rating():
    games = [game(i, ["e4", "e5", "Nf3", "Nc6"], ratings=(1500 + i, 1500)) for i in range(4)]
    predictor = Favourite({(): {"e4": 1.0}, ("e4", "e5"): {"Nf3": 1.0}})
    report = build_report("alice", games, predictor, ReportSettings(max_plies=2))
    assert report.white.rating == 1503
    assert {s.context.rating for s in predictor.asked} == {1503}
    assert report.white.moves[0].children[0].children == ()


def test_she_is_scouted_as_black_too():
    games = [game(i, ["d4", "Nf6"], white="bob", black="ALICE", result=Result.BLACK) for i in range(4)]
    report = build_report("alice", games, Favourite({("d4",): {"Nf6": 0.8, "d5": 0.2}}), ReportSettings(min_games=3))
    black = report.black
    assert black.games == 4 and report.white.games == 0
    d4 = black.moves[0]
    assert (d4.move, d4.by_player, d4.probability) == ("d4", False, 1.0)
    assert [(n.move, n.by_player, n.games) for n in d4.children] == [("Nf6", True, 4), ("d5", True, 0)]
    assert known(black.performance).score == 1.0


def test_spots_are_the_clearly_bad_and_good_lines_without_overlaps():
    lost = [game(i, ["e4", "c5", "Nf3"], result=Result.BLACK) for i in range(12)]
    won = [game(20 + i, ["e4", "e5", "Nf3"], result=Result.WHITE) for i in range(12)]
    level = [game(40 + i, ["e4", "e6", "d4"], result=Result.WHITE if i % 2 else Result.BLACK) for i in range(12)]
    chances = {(): {"e4": 1.0}, ("e4", "c5"): {"Nf3": 1.0}, ("e4", "e5"): {"Nf3": 1.0}, ("e4", "e6"): {"d4": 1.0}}
    report = build_report("alice", lost + won + level, Favourite(chances), ReportSettings(spot_games=10))
    weak, strong = report.white.weak_spots, report.white.strong_spots
    # Losing every game in the Sicilian: 1... c5 and 2. Nf3 are both clear, but 2. Nf3 is inside 1... c5.
    assert [s.line for s in weak] == [("e4", "c5")]
    high = weak[0].performance.high
    assert weak[0].performance.games == 12 and high is not None and high < 0
    assert [s.line for s in strong] == [("e4", "e5")]


def test_a_player_with_no_games_gets_an_empty_report():
    report = build_report("alice", [], Favourite({}))
    assert report.games == 0 and report.white.moves == () and report.white.performance is None
    assert "alice as White: 0 games" in format_scouting_report(report)


def test_the_report_as_text():
    games = [game(i, ["e4", "c5", "Nf3"], result=Result.BLACK) for i in range(12)]
    chances = {(): {"e4": 0.9, "d4": 0.1}, ("e4", "c5"): {"Nf3": 1.0}}
    report = build_report("alice", games, Favourite(chances), openings={("e4", "c5"): "Sicilian Defense"})
    text = format_scouting_report(report)
    assert "Scouting report on alice: 12 games (every speed), moves predicted by favourite." in text
    assert "alice as White: 12 games, rating 1500" in text
    assert "Scored 0.0% against 50.0% expected from the ratings: -50 (-50 to -50) per 100 games" in text
    rows = [line for line in text.splitlines() if line.startswith(("1.", "  1...", "    2."))]
    assert rows[0].split()[:4] == ["1.", "e4", "90%", "12"]
    assert rows[1].split()[:4] == ["1...", "c5", "(100%)", "12"] and rows[1].endswith("Sicilian Defense")
    assert not rows[2].endswith("Sicilian Defense")  # the name shows only where it changes
    # Every line was lost alike, so the broadest, 1. e4, is the weak spot, and the lines inside it aren't listed.
    assert "Weak spots:\n  1. e4: 12 games, scored 0% against 50% expected, -50 (-50 to -50)\n\n" in text
    assert "Strong spots:\n  None clear." in text


def test_win_chance_is_even_at_zero_and_symmetric():
    assert win_chance(0) == 0.5
    assert win_chance(250) + win_chance(-250) == pytest.approx(1.0)
    assert win_chance(-100_000) < 0.001


def test_opening_positions_stop_at_the_end_of_the_opening_or_the_game():
    long = game(0, ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"])
    short = game(1, ["f3", "e5", "g4", "Qh4#"])
    broken = game(2, ["e4", "e4"])
    no_id = Game(moves=("e4",))
    boards = opening_positions([long, short, broken, no_id], plies=4)
    assert set(boards) == {"g0000000", "g0000001"}
    assert boards["g0000000"].fen().startswith("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2")
    assert boards["g0000001"].is_checkmate()


def test_positions_after_the_opening_tell_why_a_line_goes_wrong():
    # In the Sicilian she comes out of the opening worse; in the French she comes out level and still loses.
    sicilian = [game(i, ["e4", "c5", "Nf3"], result=Result.BLACK) for i in range(12)]
    french = [game(20 + i, ["e4", "e6", "d4"], result=Result.BLACK) for i in range(12)]
    won = [game(60 + i, ["e4", "e5", "Nf3"], result=Result.WHITE) for i in range(24)]  # so 1. e4 itself is level
    as_black = [game(40 + i, ["d4", "d5"], white="carol", black="alice", result=Result.BLACK) for i in range(3)]
    values = {str(g.game_id): 0.3 + 0.01 * (i % 3) for i, g in enumerate(sicilian)}
    values.update({str(g.game_id): 0.5 + 0.02 * (i % 2) for i, g in enumerate(french)})
    values.update({str(g.game_id): 0.25 for g in as_black})  # White's chance, so Black's is 0.75
    chances = {(): {"e4": 1.0}, ("e4", "c5"): {"Nf3": 1.0}, ("e4", "e6"): {"d4": 1.0}, ("e4", "e5"): {"Nf3": 1.0},
               ("d4",): {"d5": 1.0}}
    report = build_report("alice", sicilian + french + won + as_black, Favourite(chances),
                          ReportSettings(spot_games=10), values=values)
    white = report.white
    assert white.position is not None and white.position.games == 24  # the won games have no evaluations
    e5, c5, e6 = white.moves[0].children
    assert e5.position is None
    assert c5.position is not None and c5.position.value == pytest.approx(0.31)
    assert c5.position.high is not None and c5.position.high < 0.5
    assert {s.line: s.cause for s in white.weak_spots} == {("e4", "c5"): OPENING, ("e4", "e6"): LATER}
    black = report.black.position
    assert black is not None and black.value == pytest.approx(0.75) and black.low is None
    text = format_scouting_report(report)
    assert "AFTER OPENING" in text.splitlines()[next(i for i, line in enumerate(text.splitlines())
                                                    if line.startswith("MOVE"))]
    assert "Sicilian" not in text  # no names given
    assert "1. e4 c5: 12 games, scored 0% against 50% expected, -50 (-50 to -50); worse after the opening, -19 (" in text
    assert "1. e4 e6: 12 games, scored 0% against 50% expected, -50 (-50 to -50); level or better after the opening, +1 (" in text
    assert "so it goes later" in text


def test_without_evaluations_the_report_says_nothing_of_positions():
    games = [game(i, ["e4", "c5"], result=Result.BLACK) for i in range(12)]
    report = build_report("alice", games, Favourite({(): {"e4": 1.0}}))
    assert report.white.position is None and report.white.moves[0].position is None
    assert all(s.cause is None and s.position is None for s in report.white.weak_spots)
    assert "AFTER OPENING" not in format_scouting_report(report)


LONG = ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7"] + ["Re1", "Rg8", "Rf1", "Rh8"] * 13


def test_the_points_split_into_opening_middlegame_and_the_rest():
    # Level after the opening, winning after the middlegame, and she wins.
    won = [game(i, LONG, result=Result.WHITE) for i in range(10)]
    # Worse after the opening, still worse later, and she loses on time.
    lost = [Game(moves=tuple(LONG), white="alice", black="bob", result=Result.BLACK, game_id=f"t{i}",
                 white_rating=1500, black_rating=1500, termination=TIME_FORFEIT) for i in range(10)]
    opening = {**{str(g.game_id): 0.5 for g in won}, **{str(g.game_id): 0.3 for g in lost}}
    middlegame = {**{str(g.game_id): 0.8 for g in won}, **{str(g.game_id): 0.2 for g in lost}}
    report = build_report("alice", won + lost, Favourite({(): {"e4": 1.0}}), values=opening,
                          middlegame_values=middlegame)
    white = report.white
    ph = white.phases
    assert ph is not None and ph.games == 20
    # Won: 0, +0.3, +0.2. Lost: -0.2, -0.1, -0.2.
    assert ph.opening.value == pytest.approx(-0.1) and ph.middlegame.value == pytest.approx(0.1)
    assert ph.late.value == pytest.approx(0.0)
    assert ph.opening.value + ph.middlegame.value + ph.late.value == pytest.approx(0.5 - 0.5)
    assert white.conversion == Conversion(10, 1.0, 10, 0.0)
    assert (white.losses, white.time_losses, white.wins, white.time_wins) == (10, 10, 10, 0)
    middle = white.middlegame
    assert middle is not None and middle.value == pytest.approx(0.5)
    text = format_scouting_report(report)
    assert "Where the points went, from a level start, per 100 games: opening -10 (" in text
    assert "After move 30: winning in 10 games, scored 100%; losing in 10, scored 0%" in text
    assert "Lost 10 games, 10 on time (100%); won 10, none on time" in text


def test_games_over_before_the_middlegame_count_in_the_split_but_not_in_conversion():
    short = game(0, ["f3", "e5", "g4", "Qh4#"], result=Result.BLACK)
    report = build_report("alice", [short], Favourite({}), values={"g0000000": 0.0}, middlegame_values={"g0000000": 0.0})
    white = report.white
    assert white.phases is not None and white.phases.games == 1 and white.phases.opening.value == -0.5
    assert white.conversion is None


def test_evaluate_games_evaluates_both_positions(tmp_path):
    from tests.test_engine import FakeEngine
    capture = game(0, ["e4", "d5", "exd5", "Nf6"])
    values = evaluate_games([capture], "fake", plies=(3, 24), cache_dir=str(tmp_path),
                            open_engine=lambda path: FakeEngine())
    assert values[3]["g0000000"] == pytest.approx(win_chance(10)) and values[24]["g0000000"] == pytest.approx(win_chance(10))


def test_the_report_says_what_it_was_built_with():
    settings = ReportSettings(min_games=2, spot_games=4)
    report = build_report("alice", [game(0, ["e4"])], Favourite({}), settings)
    assert report.settings == settings and report.range_games == RANGE_GAMES


def test_positions_after_several_plies_follow_each_game_once():
    from chessscout.services.scouting import positions_after
    games = [game(0, ["e4", "e5", "Nf3"]), game(1, ["d4", "d5", "Kxd5"])]  # the second's third move is illegal
    found = positions_after(games, (2, 3))
    assert found[2] == opening_positions(games, 2) and set(found[2]) == {"g0000000", "g0000001"}
    assert set(found[3]) == {"g0000000"}
    assert found[3]["g0000000"].fen() == opening_positions(games, 3)["g0000000"].fen()
