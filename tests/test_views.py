"""The view layer: pure functions from data to text."""
import pytest

from chessscout.interfaces.cli.shell import COMMANDS
from chessscout.interfaces.cli.views import (HELP_ENTRIES, format_help, format_move_table, format_path, format_stats,
                                             format_timecontrols, format_tree, percentify)
from chessscout.services.graph_builder import build_graph
from chessscout.services.position_graph import Position
from tests.conftest import CYCLE_ROWS, follow, make_games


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


def test_format_stats_for_a_named_opening(graph):
    edge = graph.get_move("e4")
    out = format_stats(edge.target, 180, [edge])
    lines = out.splitlines()
    assert lines[0] == "King's Pawn Game"
    assert lines[1] == "Move sequence: ['e4']"
    assert lines[2] == "Chosen Timecontrol: 180"
    assert lines[3].split() == ["GAME", "RESULT", "PERCENT"]
    assert lines[4].split() == ["white", "25.0%"]
    assert lines[5].split() == ["black", "25.0%"]
    assert lines[6].split() == ["draw", "25.0%"]
    assert lines[7] == "PLAYS: 4"
    assert lines[8] == "Players played this 66.67% of the time after the previous move."


def test_format_stats_unnamed_position_says_not_an_opening(graph):
    assert format_stats(follow(graph, "e4", "c5"), 180).splitlines()[0] == "Not an opening"


def test_format_stats_root_has_no_previous_move_line(graph):
    out = format_stats(graph, 180)
    assert "PLAYS: 6" in out
    assert "previous move" not in out


def test_format_stats_with_no_games_for_the_time_control(graph):
    out = format_stats(graph, 300)
    assert out.splitlines()[-1] == "<NO DATA FOR TC 300 SECONDS>"
    assert "PERCENT" not in out


def test_format_stats_of_an_empty_position():
    assert "<NO DATA FOR TC 180 SECONDS>" in format_stats(Position("start"), 180)


def test_format_stats_says_when_it_combines_move_orders(transposed):
    assert "Transposition: 2 different moves lead here" in format_stats(follow(transposed, "d4", "Nf6", "c4"), 180)


def test_format_stats_says_nothing_about_transpositions_otherwise(graph):
    assert "Transposition" not in format_stats(follow(graph, "e4"), 180)


def test_format_move_table_rows(graph):
    out = format_move_table(graph.moves, 180)
    assert cells(out, 0) == ["NEXT", "MOVE", "PLAYRATE", "WHITE", "WIN", "BLACK", "WIN", "DRAW", "NAME"]
    assert cells(out, 1)[:5] == ["e4", "66.67%", "25.0%", "25.0%", "25.0%"]
    assert cells(out, 1)[5:] == ["King's", "Pawn", "Game"]
    assert cells(out, 2)[:5] == ["d4", "16.67%", "100.0%", "0.0%", "0.0%"]


def test_format_move_table_reports_the_games_that_played_the_move(transposed):
    """A move's results are its own games', not those of every game reaching the next position."""
    # c4 reaches the merged position too, but only 1 of its 3 games went through d4's route.
    row = format_move_table(transposed.moves, 180).splitlines()
    by_move = {line.split()[0]: line.split() for line in row[1:]}
    assert by_move["d4"][1:3] == ["33.33%", "100.0%"]
    assert by_move["c4"][1:3] == ["66.67%", "0.0%"]


def test_format_move_table_has_no_trailing_whitespace(graph):
    assert all(line == line.rstrip() for line in format_move_table(graph.moves, 180).splitlines())


def test_format_move_table_empty():
    assert format_move_table([], 180) == "There's no more moves to list..."


def test_format_move_table_marks_unnamed_moves(graph):
    rows = format_move_table(follow(graph, "e4").moves, 180).splitlines()[1:]
    by_move = {row.split()[0]: row for row in rows}
    assert by_move["c5"].endswith("(None)")
    assert by_move["e5"].endswith("Open Game")


def test_format_tree_from_the_root(graph):
    assert format_tree(graph).splitlines() == [
        "(Root)",
        "    ╚══ e4 | King's Pawn Game",
        "        ╚══ e5 | Open Game",
        "            ╚══ Nf3",
        "        ╚══ c5",
        "    ╚══ d4 | Queen's Pawn Game",
        "        ╚══ d5",
    ]


def test_format_tree_from_inside_starts_at_indent_zero(graph):
    assert format_tree(follow(graph, "e4"), move="e4").splitlines()[0] == "╚══ e4 | King's Pawn Game"


def test_format_tree_depth_limit_marks_cut_branches(graph):
    assert format_tree(graph, 1).splitlines() == [
        "(Root)",
        "    ╚══ e4 | King's Pawn Game",
        "        ...",
        "    ╚══ d4 | Queen's Pawn Game",
        "        ...",
    ]


def test_format_tree_depth_zero_shows_only_the_node(graph):
    assert format_tree(graph, 0).splitlines() == ["(Root)", "    ..."]


def test_format_tree_depth_limit_beyond_the_graph_changes_nothing(graph):
    assert format_tree(graph, 50) == format_tree(graph)


def test_format_tree_writes_a_transposed_position_once(transposed):
    assert format_tree(transposed).splitlines() == [
        "(Root)",
        "    ╚══ d4",
        "        ╚══ Nf6",
        "            ╚══ c4",
        "                ╚══ e6",
        "                    ╚══ Nc3",
        "                    ╚══ Nf3",
        "    ╚══ c4",
        "        ╚══ Nf6",
        "            ╚══ d4 (transposition, see above)",
    ]


def test_format_tree_finishes_on_a_cycle():
    root = build_graph(make_games(CYCLE_ROWS), max_plies=20)
    assert "(transposition, see above)" in format_tree(root)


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
