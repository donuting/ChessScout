"""Traverser: apply_traverse edge cases, parse_command, and command handling."""
import builtins

import pytest

from chessscout.interfaces.cli.shell import (COMMANDS, Traverser, parse_command, parse_positive_int, validate_command)
from tests.conftest import make_games


def where(t: Traverser) -> str:
    return t._path_to_str()


# ---------------------------------------------------------------- parse_command / validate

@pytest.mark.parametrize("raw, expected", [
    ("cd e4/e5", ("cd", "e4/e5")),
    ("ls", ("ls", None)),
    ("apples 40", ("apples", "40")),
    ("", ("", None)),
    ("   ", ("", None)),
    ("  ls   desc  ", ("ls", "desc")),
    ("cd e4 e5", ("cd", "e4 e5")),  # only the first word is the command
    ("cd\te4", ("cd", "e4")),
])
def test_parse_command(raw, expected):
    assert parse_command(raw) == expected


@pytest.mark.parametrize("cmd", ["ls", "cd", "tree", "info", "settc", "help", "stats", "timecontrols", "exit", "quit"])
def test_validate_command_accepts_known(cmd):
    assert validate_command(cmd)


@pytest.mark.parametrize("cmd", ["", "LS", "find", "ls ", "rm"])
def test_validate_command_rejects_unknown(cmd):
    assert not validate_command(cmd)


def test_removed_find_command_stays_removed():
    assert "find" not in COMMANDS


@pytest.mark.parametrize("text, expected", [("180", 180), (" 60 ", 60), ("0", None), ("-5", None),
                                            ("abc", None), ("1.5", None), ("", None)])
def test_parse_positive_int(text, expected):
    assert parse_positive_int(text) == expected


# ---------------------------------------------------------------- apply_traverse

def test_cd_single_move(traverser):
    assert traverser.apply_traverse("e4")
    assert where(traverser) == "/e4"


def test_cd_chained_moves(traverser):
    traverser.apply_traverse("e4/e5/Nf3")
    assert where(traverser) == "/e4/e5/Nf3"


def test_cd_parent(traverser):
    traverser.apply_traverse("e4/e5")
    traverser.apply_traverse("..")
    assert where(traverser) == "/e4"


def test_cd_parent_chain(traverser):
    traverser.apply_traverse("e4/e5/Nf3")
    traverser.apply_traverse("../..")
    assert where(traverser) == "/e4"


def test_cd_parent_at_root_stays_put_without_error(traverser, capsys):
    assert traverser.apply_traverse("..")
    assert where(traverser) == "/"
    assert capsys.readouterr().out == ""


def test_cd_too_many_parents_stops_at_root(traverser):
    traverser.apply_traverse("e4")
    assert traverser.apply_traverse("../../..")
    assert where(traverser) == "/"


def test_cd_tilde_goes_home_from_anywhere(traverser):
    traverser.apply_traverse("e4/e5")
    traverser.apply_traverse("~")
    assert where(traverser) == "/"


def test_cd_tilde_in_the_middle_restarts_the_path(traverser):
    traverser.apply_traverse("e4")
    traverser.apply_traverse("e5/~/d4")
    assert where(traverser) == "/d4"


def test_cd_without_parameter_goes_home(traverser):
    traverser.apply_traverse("e4/e5")
    assert traverser.apply_traverse(None)
    assert where(traverser) == "/"


@pytest.mark.parametrize("param", ["", "   "])
def test_cd_blank_parameter_goes_home(traverser, param):
    traverser.apply_traverse("e4")
    assert traverser.apply_traverse(param)
    assert where(traverser) == "/"


def test_cd_handle_input_without_parameter_does_not_crash(traverser):
    traverser.apply_traverse("e4")
    traverser.handle_input("cd", None)  # used to raise AttributeError on None.split
    assert where(traverser) == "/"


def test_cd_absolute_path_starts_from_home(traverser):
    traverser.apply_traverse("d4")
    traverser.apply_traverse("/e4/e5")
    assert where(traverser) == "/e4/e5"


def test_cd_lone_slash_goes_home(traverser):
    traverser.apply_traverse("e4")
    assert traverser.apply_traverse("/")
    assert where(traverser) == "/"


@pytest.mark.parametrize("param", ["e4/", "e4//", "./e4", "e4/."])
def test_cd_ignores_empty_and_dot_parts(traverser, param):
    assert traverser.apply_traverse(param)
    assert where(traverser) == "/e4"


def test_cd_doubled_slash_between_moves(traverser):
    traverser.apply_traverse("e4//e5")
    assert where(traverser) == "/e4/e5"


def test_cd_parent_then_sibling(traverser):
    traverser.apply_traverse("e4/e5")
    traverser.apply_traverse("../c5")
    assert where(traverser) == "/e4/c5"


def test_cd_unknown_move_reports_and_stays(traverser, capsys):
    assert not traverser.apply_traverse("h4")
    assert where(traverser) == "/"
    assert "cd: Could not navigate path h4" in capsys.readouterr().out


def test_cd_partial_path_is_all_or_nothing(traverser, capsys):
    """Regression: a failed 'cd e4/zzz' used to leave the traverser stranded in /e4."""
    assert not traverser.apply_traverse("e4/zzz")
    assert where(traverser) == "/"
    assert "Could not navigate" in capsys.readouterr().out


def test_cd_failure_keeps_the_previous_position_not_home(traverser):
    traverser.apply_traverse("e4")
    traverser.apply_traverse("e5/zzz")
    assert where(traverser) == "/e4"


def test_cd_failure_after_parent_step_changes_nothing(traverser):
    traverser.apply_traverse("e4/e5")
    traverser.apply_traverse("../../zzz")
    assert where(traverser) == "/e4/e5"


def test_cd_is_case_sensitive(traverser):
    assert not traverser.apply_traverse("E4")


def test_cd_cannot_go_deeper_than_the_tree(traverser):
    traverser.apply_traverse("e4/e5/Nf3")
    assert not traverser.apply_traverse("Nc6")
    assert where(traverser) == "/e4/e5/Nf3"


# ---------------------------------------------------------------- ls

def test_ls_default_lists_all_next_moves(traverser, capsys):
    traverser.handle_input("ls")
    out = capsys.readouterr().out.splitlines()
    assert out[0].split()[:2] == ["NEXT", "MOVE"]
    assert [line.split()[0] for line in out[1:]] == ["e4", "d4"]  # order the games first reached them


def test_ls_desc_sorts_by_playrate(traverser, capsys):
    traverser.handle_input("ls", "desc")
    rows = capsys.readouterr().out.splitlines()[1:]
    assert [row.split()[0] for row in rows] == ["e4", "d4"]
    assert rows[0].split()[1] == "66.67%"


def test_ls_asc_sorts_by_playrate(traverser, capsys):
    traverser.handle_input("ls", "asc")
    rows = capsys.readouterr().out.splitlines()[1:]
    assert [row.split()[0] for row in rows] == ["d4", "e4"]


def test_ls_played_hides_moves_with_no_games_for_this_tc(traverser, capsys):
    traverser.apply_traverse("d4")
    traverser.handle_input("settc", "60")
    capsys.readouterr()
    traverser.apply_traverse("~")
    traverser.handle_input("ls", "played")
    rows = capsys.readouterr().out.splitlines()[1:]
    assert sorted(row.split()[0] for row in rows) == ["d4", "e4"]  # both were played at 60

    traverser.apply_traverse("e4")
    traverser.handle_input("ls", "played")  # under e4 at tc 60 only e5 was played
    rows = capsys.readouterr().out.splitlines()[1:]
    assert [row.split()[0] for row in rows] == ["e5"]


def test_ls_played_with_a_time_control_missing_from_the_data_does_not_raise(graph, capsys):
    """Regression: a time control with no games used to raise KeyError."""
    t = Traverser(graph, default_tc=300)
    t.handle_input("ls", "played")
    assert "There's no more moves to list" in capsys.readouterr().out


def test_ls_with_a_time_control_missing_from_the_data_shows_zero_rates(graph, capsys):
    t = Traverser(graph, default_tc=300)
    t.handle_input("ls")
    rows = capsys.readouterr().out.splitlines()[1:]
    assert all(row.split()[1] == "0.0%" for row in rows)


def test_ls_without_a_time_control_asks_for_one(graph, capsys):
    """Regression: with no time control set, 'ls played' used to raise KeyError(None)."""
    t = Traverser(graph)
    t.handle_input("ls", "played")
    assert "No time control is set" in capsys.readouterr().out


def test_ls_rejects_bad_parameter(traverser, capsys):
    traverser.handle_input("ls", "sideways")
    assert "ls: Expected no parameter or one of" in capsys.readouterr().out


def test_ls_on_a_leaf_says_there_are_no_moves(traverser, capsys):
    traverser.apply_traverse("e4/e5/Nf3")
    traverser.handle_input("ls")
    assert "no more moves" in capsys.readouterr().out


def test_ls_shows_opening_names_and_none_for_unnamed(traverser, capsys):
    traverser.apply_traverse("e4")
    traverser.handle_input("ls")
    out = capsys.readouterr().out
    assert "Open Game" in out
    assert "(None)" in out  # c5 has no documented name


# ---------------------------------------------------------------- stats / settc / timecontrols

def test_stats_uses_global_time_control(traverser, capsys):
    traverser.apply_traverse("e4")
    traverser.handle_input("stats")
    out = capsys.readouterr().out
    assert "Chosen Timecontrol: 180" in out
    assert "PLAYS: 4" in out


def test_info_is_an_alias_of_stats(traverser, capsys):
    traverser.handle_input("info")
    assert "Chosen Timecontrol: 180" in capsys.readouterr().out


def test_stats_parameter_overrides_global_time_control(traverser, capsys):
    traverser.apply_traverse("e4")
    traverser.handle_input("stats", "60")
    out = capsys.readouterr().out
    assert "Chosen Timecontrol: 60" in out
    assert "PLAYS: 1" in out


def test_stats_override_does_not_change_the_global_time_control(traverser, capsys):
    traverser.handle_input("stats", "60")
    traverser.handle_input("stats")
    assert "Chosen Timecontrol: 180" in capsys.readouterr().out.split("Chosen Timecontrol: 60")[1]


@pytest.mark.parametrize("param", ["abc", "0", "-5", "1.5"])
def test_stats_rejects_bad_time_control(traverser, capsys, param):
    traverser.handle_input("stats", param)
    assert "Expected positive int" in capsys.readouterr().out


def test_stats_without_any_time_control_says_so(graph, capsys):
    Traverser(graph).handle_input("stats")
    assert "No time control is set" in capsys.readouterr().out


def test_stats_for_a_time_control_with_no_games(traverser, capsys):
    traverser.handle_input("stats", "300")
    assert "<NO DATA FOR TC 300 SECONDS>" in capsys.readouterr().out


def test_settc_sets_the_global_time_control(traverser, capsys):
    traverser.handle_input("settc", "60")
    assert "Set global timecontrol to 60." in capsys.readouterr().out
    traverser.handle_input("stats")
    assert "Chosen Timecontrol: 60" in capsys.readouterr().out


def test_settc_works_when_none_was_set(graph, capsys):
    t = Traverser(graph)
    t.handle_input("settc", "180")
    t.handle_input("stats")
    assert "PLAYS: 6" in capsys.readouterr().out


@pytest.mark.parametrize("param", [None, "", "abc", "0", "-1"])
def test_settc_rejects_missing_or_bad_values(traverser, capsys, param):
    traverser.handle_input("settc", param)
    assert "settc: Expected positive int" in capsys.readouterr().out
    traverser.handle_input("stats")
    assert "Chosen Timecontrol: 180" in capsys.readouterr().out  # unchanged


def test_settc_warns_about_a_time_control_that_has_no_games(traverser, capsys):
    traverser.handle_input("settc", "999")
    out = capsys.readouterr().out
    assert "Set global timecontrol to 999." in out
    assert "no games with time control 999" in out


def test_timecontrols_come_from_the_data(traverser, capsys):
    traverser.handle_input("timecontrols")
    assert capsys.readouterr().out.strip() == "Time controls available: 60 sec, 180 sec"


def test_timecontrols_hide_the_unknown_marker(games, capsys):
    from chessscout.services.graph_builder import build_graph
    games = games + make_games([(["e4"], None, "white", "AAAAAAAA")])
    Traverser(build_graph(games)).handle_input("timecontrols")
    assert capsys.readouterr().out.strip() == "Time controls available: 60 sec, 180 sec"


# ---------------------------------------------------------------- tree / help

def test_tree_prints_from_the_current_node(traverser, capsys):
    traverser.apply_traverse("e4")
    traverser.handle_input("tree")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "╚══ e4 | King's Pawn Game"


def test_tree_depth_parameter(traverser, capsys):
    traverser.handle_input("tree", "1")
    out = capsys.readouterr().out
    assert "e4" in out and "e5" not in out and "..." in out


def test_tree_rejects_bad_depth(traverser, capsys):
    traverser.handle_input("tree", "deep")
    assert "tree: Expected positive int" in capsys.readouterr().out


def test_help_prints_the_menu(traverser, capsys):
    traverser.handle_input("help")
    assert "Commands:" in capsys.readouterr().out


# ---------------------------------------------------------------- interactive

def test_cd_back_returns_along_the_route_taken(transposed):
    t = Traverser(transposed, default_tc=180)
    t.apply_traverse("c4/Nf6/d4/e6")
    t.apply_traverse("..")
    assert where(t) == "/c4/Nf6/d4"  # not /d4/Nf6/c4, the other way into the same position
    t.apply_traverse("~")
    t.apply_traverse("d4/Nf6/c4/e6")
    t.apply_traverse("../..")
    assert where(t) == "/d4/Nf6"


def test_ls_and_stats_at_a_merged_position_show_all_move_orders(transposed, capsys):
    t = Traverser(transposed, default_tc=180)
    t.apply_traverse("d4/Nf6/c4/e6")
    t.handle_input("stats")
    assert "PLAYS: 3" in capsys.readouterr().out
    t.handle_input("ls", "desc")
    rows = capsys.readouterr().out.splitlines()[1:]
    assert [row.split()[:2] for row in rows] == [["Nc3", "66.67%"], ["Nf3", "33.33%"]]


def scripted_input(monkeypatch, lines):
    prompts = []
    feed = iter(lines)

    def fake_input(prompt=""):
        prompts.append(prompt)
        try:
            item = next(feed)
        except StopIteration:
            raise EOFError
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(builtins, "input", fake_input)
    return prompts


def test_interactive_runs_commands_until_exit(traverser, monkeypatch, capsys):
    prompts = scripted_input(monkeypatch, ["cd e4", "cd e5", "  ", "bogus", "stats", "exit", "help"])
    traverser.interactive()
    out = capsys.readouterr().out
    assert prompts == ["/: ", "/e4: ", "/e4/e5: ", "/e4/e5: ", "/e4/e5: ", "/e4/e5: "]
    assert "chessscout: command not found: bogus" in out
    assert "PLAYS: 2" in out
    assert "Commands:" not in out  # 'help' came after 'exit'


def test_interactive_quit_also_exits(traverser, monkeypatch):
    prompts = scripted_input(monkeypatch, ["quit", "ls"])
    traverser.interactive()
    assert len(prompts) == 1


def test_interactive_ends_on_end_of_input(traverser, monkeypatch):
    scripted_input(monkeypatch, [])
    traverser.interactive()  # must simply return


def test_interactive_ends_on_ctrl_c(traverser, monkeypatch):
    scripted_input(monkeypatch, [KeyboardInterrupt()])
    traverser.interactive()
