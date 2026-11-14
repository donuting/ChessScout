"""The view layer: pure functions from reports to text."""
import pytest

from chessscout.interfaces.cli.shell import COMMANDS
from chessscout.interfaces.cli.views import (HELP_ENTRIES, format_help, format_move_table, format_path, format_stats,
                                             format_timecontrols, format_tree, percentify)
from chessscout.services.explorer import PositionReport
from chessscout.storage.moves_table import Outcomes
from tests.conftest import CYCLE_ROWS


@pytest.mark.parametrize("value, expected", [(0.7321, "73.21%"), (0.0, "0.0%"), (1.0, "100.0%"), (0.25, "25.0%")])
def test_percentify(value, expected):
    assert percentify(value, 2) == expected


def test_percentify_rounds_to_requested_places():
    assert percentify(2 / 3, 1) == "66.7%"
    assert percentify(2 / 3, 2) == "66.67%"


def test_format_path():
    assert format_path([]) == "/"
    assert format_path(["e4", "e5"]) == "/e4/e5"


def cells(text: str, row: int) -> list[str]:
    return text.splitlines()[row].split()


def test_format_stats_for_a_named_opening(explorer):
    lines = format_stats(explorer.position(("e4",), 180), 180).splitlines()
    assert lines[0] == "King's Pawn Game"
    assert lines[1] == "Move sequence: ['e4']"
    assert lines[2] == "Chosen Timecontrol: 180"
    assert lines[3].split() == ["GAME", "RESULT", "PERCENT"]
    assert lines[4].split() == ["white", "25.0%"]
    assert lines[5].split() == ["black", "25.0%"]
    assert lines[6].split() == ["draw", "25.0%"]
    assert lines[7] == "PLAYS: 4"
    assert lines[8] == "Players played this 66.67% of the time after the previous move."


def test_format_stats_unnamed_position_says_not_an_opening(explorer):
    assert format_stats(explorer.position(("e4", "c5"), 180), 180).splitlines()[0] == "Not an opening"


def test_format_stats_root_has_no_previous_move_line(explorer):
    out = format_stats(explorer.position((), 180), 180)
    assert "PLAYS: 6" in out
    assert "previous move" not in out


def test_format_stats_with_no_games_for_the_time_control(explorer):
    out = format_stats(explorer.position((), 300), 300)
    assert out.splitlines()[-1] == "<NO DATA FOR TC 300 SECONDS>"
    assert "PERCENT" not in out


def test_format_stats_of_an_empty_position():
    report = PositionReport((), None, Outcomes(0, 0, 0, 0), None, 0)
    assert "<NO DATA FOR TC 180 SECONDS>" in format_stats(report, 180)


def test_format_stats_says_when_it_combines_move_orders(transposed):
    out = format_stats(transposed.position(("d4", "Nf6", "c4"), 180), 180)
    assert "Transposition: 2 different moves lead here" in out


def test_format_stats_says_nothing_about_transpositions_otherwise(explorer):
    assert "Transposition" not in format_stats(explorer.position(("e4",), 180), 180)


def test_format_move_table_rows(explorer):
    out = format_move_table(explorer.moves((), 180))
    assert cells(out, 0) == ["NEXT", "MOVE", "PLAYRATE", "WHITE", "WIN", "BLACK", "WIN", "DRAW", "NAME"]
    assert cells(out, 1)[:5] == ["e4", "66.67%", "25.0%", "25.0%", "25.0%"]
    assert cells(out, 1)[5:] == ["King's", "Pawn", "Game"]
    assert cells(out, 2)[:5] == ["d4", "16.67%", "100.0%", "0.0%", "0.0%"]


def test_format_move_table_reports_the_games_that_played_the_move(transposed):
    """A move's results are its own games', not those of every game reaching the next position."""
    rows = format_move_table(transposed.moves((), 180)).splitlines()
    by_move = {line.split()[0]: line.split() for line in rows[1:]}
    assert by_move["d4"][1:3] == ["33.33%", "100.0%"]
    assert by_move["c4"][1:3] == ["66.67%", "0.0%"]


def test_format_move_table_has_no_trailing_whitespace(explorer):
    assert all(line == line.rstrip() for line in format_move_table(explorer.moves((), 180)).splitlines())


def test_format_move_table_empty():
    assert format_move_table([]) == "There's no more moves to list..."


def test_format_move_table_marks_unnamed_moves(explorer):
    rows = format_move_table(explorer.moves(("e4",), 180)).splitlines()[1:]
    by_move = {row.split()[0]: row for row in rows}
    assert by_move["c5"].endswith("(None)")
    assert by_move["e5"].endswith("Open Game")


def test_format_tree_from_the_root(explorer):
    assert format_tree(explorer.tree(())).splitlines() == [
        "(Root)",
        "    ╚══ e4 | King's Pawn Game",
        "        ╚══ e5 | Open Game",
        "            ╚══ Nf3",
        "        ╚══ c5",
        "    ╚══ d4 | Queen's Pawn Game",
        "        ╚══ d5",
    ]


def test_format_tree_from_inside_starts_at_indent_zero(explorer):
    assert format_tree(explorer.tree(("e4",))).splitlines()[0] == "╚══ e4 | King's Pawn Game"


def test_format_tree_depth_limit_marks_cut_branches(explorer):
    assert format_tree(explorer.tree((), 1)).splitlines() == [
        "(Root)",
        "    ╚══ e4 | King's Pawn Game",
        "        ...",
        "    ╚══ d4 | Queen's Pawn Game",
        "        ...",
    ]


def test_format_tree_depth_zero_shows_only_the_node(explorer):
    assert format_tree(explorer.tree((), 0)).splitlines() == ["(Root)", "    ..."]


def test_format_tree_depth_limit_beyond_the_games_changes_nothing(explorer):
    assert format_tree(explorer.tree((), 50)) == format_tree(explorer.tree(()))


def test_format_tree_writes_a_transposed_position_once(transposed):
    # Most played first: c4 (2 games) before d4 (1 game).
    assert format_tree(transposed.tree(())).splitlines() == [
        "(Root)",
        "    ╚══ c4",
        "        ╚══ Nf6",
        "            ╚══ d4",
        "                ╚══ e6",
        "                    ╚══ Nc3",
        "                    ╚══ Nf3",
        "    ╚══ d4",
        "        ╚══ Nf6",
        "            ╚══ c4 (transposition, see above)",
    ]


def test_format_tree_finishes_on_a_cycle(explorer_for):
    assert "(transposition, see above)" in format_tree(explorer_for(CYCLE_ROWS, None, 20).tree(()))


def test_format_timecontrols():
    assert format_timecontrols([180, 60]) == "Time controls available: 60 sec, 180 sec"
    assert format_timecontrols([]) == "No time controls available."


def test_help_lists_every_command():
    """Guards against adding a command to the Traverser and forgetting to document it."""
    aliases_documented_inline = {"info", "quit"}  # mentioned as "(alias: ...)" on their main command
    documented = {usage.split()[0] for usage, _ in HELP_ENTRIES}
    assert set(COMMANDS) - aliases_documented_inline <= documented
    text = format_help()
    for alias in aliases_documented_inline:
        assert alias in text


def test_help_lines_share_one_description_column():
    lines = format_help().splitlines()[2:]
    assert len({line.index("- ") for line in lines}) == 1
