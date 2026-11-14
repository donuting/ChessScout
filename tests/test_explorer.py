"""services.explorer: the questions any interface can ask, answered from the moves table."""
import pytest

from chessscout.services import explorer as explorer_module
from chessscout.services.explorer import (has_table, line_hash, open_explorer, opening_names,
                                          opening_names_by_hash)
from chessscout.storage.moves_table import write_games
from tests.conftest import CYCLE_ROWS, TRANSPOSITION_ROWS, make_games


def moves(reports) -> list[str]:
    return [report.move for report in reports]


def test_moves_are_listed_most_played_first(explorer):
    assert moves(explorer.moves((), 180)) == ["e4", "d4"]
    assert moves(explorer.moves(("e4",), 180)) == ["e5", "c5"]


def test_moves_sort_by_playrate_at_the_time_control(explorer):
    assert moves(explorer.moves((), 60, "desc")) == ["e4", "d4"]  # a tie at 60: kept in the usual order
    assert moves(explorer.moves((), 180, "asc")) == ["d4", "e4"]


def test_moves_played_keeps_moves_with_games_at_this_time_control(explorer):
    assert moves(explorer.moves(("e4",), 60, "played")) == ["e5"]
    assert moves(explorer.moves(("e4",), 180, "played")) == ["e5", "c5"]
    assert explorer.moves((), 300, "played") == []


def test_moves_with_no_games_at_the_time_control_are_still_listed(explorer):
    reports = explorer.moves(("e4",), 60)
    assert [(r.move, r.outcomes.games, r.playrate) for r in reports] == [("e5", 1, 1.0), ("c5", 0, 0.0)]


def test_moves_are_named_by_the_position_they_lead_to(explorer):
    assert [r.name for r in explorer.moves((), 180)] == ["King's Pawn Game", "Queen's Pawn Game"]


def test_position_report(explorer):
    report = explorer.position(("e4",), 180)
    assert (report.line, report.name, report.outcomes.games, report.incoming) == (("e4",), "King's Pawn Game", 4, 1)
    assert report.playrate == pytest.approx(4 / 6)
    assert explorer.position((), 180).playrate is None


def test_position_counts_every_move_order(transposed):
    report = transposed.position(("c4", "Nf6", "d4"), 180)
    assert (report.outcomes.games, report.incoming) == (3, 2)
    assert report.playrate == pytest.approx(1.0)  # all c4 Nf6 games went on with d4


def test_can_play_only_moves_that_were_played(explorer):
    assert explorer.can_play((), "e4")
    assert explorer.can_play(("e4", "e5"), "Nf3")
    assert not explorer.can_play((), "c4")
    assert not explorer.can_play(("e4", "e5", "Nf3"), "Nc6")


def test_max_plies_limits_what_can_be_played(explorer_for):
    shallow = explorer_for(max_plies=1)
    assert shallow.can_play((), "e4")
    assert not shallow.can_play(("e4",), "e5")
    assert shallow.position(("e4",), 180).outcomes.games == 4


def test_time_controls_leave_out_unknown_and_zero(explorer_for):
    explorer = explorer_for([(["e4"], 180, "white", "x"), (["e4"], None, "white", "x"), (["e4"], 0, "white", "x")])
    assert explorer.time_controls() == [180]


def test_most_common_time_control(explorer_for, explorer):
    assert explorer.most_common_time_control() == 180
    tie = explorer_for([(["e4"], 300, "white", "x"), (["e4"], 60, "white", "x")])
    assert tie.most_common_time_control() == 60


def test_tree_marks_positions_already_written(transposed):
    tree = transposed.tree(())
    d4_branch = tree.children[1]
    assert d4_branch.move == "d4"
    assert d4_branch.children[0].children[0].seen_above


def test_tree_finishes_on_a_cycle(explorer_for):
    explorer_for(CYCLE_ROWS, None, 20).tree(())  # must return


def test_an_opening_is_named_however_it_was_reached():
    names = opening_names_by_hash({("d4", "Nf6", "c4", "e6"): "Indian Game"})
    assert names[line_hash(("c4", "Nf6", "d4", "e6"))] == "Indian Game"


def test_opening_index_uses_the_shortest_line():
    names = opening_names_by_hash({("Nf3", "Nf6", "Ng1", "Ng8", "e4"): "long way round", ("e4",): "King's Pawn Game"})
    assert list(names.values()) == ["King's Pawn Game"]


def test_opening_index_skips_illegal_lines():
    assert opening_names_by_hash({("e4", "Ke5"): "nonsense"}) == {}


def test_opening_names_respects_the_limit():
    assert ("e4", "e5") in opening_names(2)
    assert all(len(sequence) <= 2 for sequence in opening_names(2))


def test_opening_names_reports_missing_files(monkeypatch):
    def missing(max_moves):
        raise FileNotFoundError("a.tsv")

    monkeypatch.setattr(explorer_module, "get_openings", missing)
    with pytest.raises(FileNotFoundError):
        opening_names(2)


def test_open_explorer_and_has_table(tmp_path):
    folder = str(tmp_path / "moves")
    assert not has_table(folder)
    write_games(folder, make_games(TRANSPOSITION_ROWS), 20)
    assert has_table(folder)
    with open_explorer(folder, 20) as explorer:
        assert moves(explorer.moves((), 180)) == ["c4", "d4"]


def test_an_empty_table_answers_without_errors(tmp_path):
    with open_explorer(str(tmp_path / "nothing"), 20) as explorer:
        assert explorer.moves((), 180) == []
        assert explorer.position((), 180).outcomes.games == 0
        assert explorer.time_controls() == []
        assert explorer.most_common_time_control() is None
