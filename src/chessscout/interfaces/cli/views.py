"""
The view layer: every piece of text the CLI shows is built here.

All functions are pure. They take data and return a string, and never print, so they can be
tested directly. The Traverser (the controller) decides what to show and prints the result.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

from chessscout.domain.game import Result
from chessscout.services.explorer import MoveReport, PositionReport, TreeNode
from chessscout.services.scouting import (LATER, MIDDLEGAME_PLIES, OPENING, ColourReport, Performance, PositionValue,
                                          ReportNode, ScoutingReport, Share, Spot)

# Column widths
PADDING_STATS = 12
PADDING_RATES = 12
PADDING_NEXT_MOVE = 12
PADDING_NAME = 50
PADDING_COMMAND = 25

UNNAMED = "(None)"
NOT_AN_OPENING = "Not an opening"
SEEN_ABOVE = " (transposition, see above)"

# (usage, description) for every command. Traverser.COMMANDS must be covered by this table;
# tests/test_views.py checks that the two do not drift apart.
HELP_ENTRIES: list[tuple[str, str]] = [
    ("ls [asc|desc|played]", "List common moves from the current position. Optional filters based on playrate."),
    ("cd (move)", "Move to the position after a specified move. Chain moves with '/', e.g. cd e4/e5"),
    ("cd ..", "Move back to the previous position"),
    ("cd ~", "Move back to the starting position"),
    ("stats [tc]", "Display winrate and playrate for this position (alias: info)"),
    ("help", "Display the help menu"),
    ("settc (tc)", "Set the global time control"),
    ("timecontrols", "Display the time controls available"),
    ("tree [depth]", "Display the moves from here, optionally limited to depth levels"),
    ("exit", "Leave the explorer (alias: quit)"),
]


def percentify(val: float, dp: int = 2) -> str:
    """
    Return the value as a string percentage, rounded to dp decimal points.

    >>> percentify(0.7321, 2)
    '73.21%'
    """
    return f"{round(val * 100, dp)}%"


def format_path(path: Sequence[str]) -> str:
    """
    Return the moves as a filesystem-style path, as shown in the prompt.

    >>> format_path([])
    '/'
    >>> format_path(['e4', 'e5'])
    '/e4/e5'
    """
    return "/" + "/".join(path)


def format_stats(report: PositionReport, tc: int) -> str:
    """Return the statistics of a position for the given time control, as a printable block."""
    outcomes = report.outcomes
    lines = [
        report.name if report.name else NOT_AN_OPENING,
        f"Move sequence: {list(report.line)}",
        f"Chosen Timecontrol: {tc}",
    ]
    if outcomes.games == 0:
        lines.append(f"<NO DATA FOR TC {tc} SECONDS>")
        return "\n".join(lines)

    lines.append(f"{'GAME RESULT':>{PADDING_STATS}}{'PERCENT':>{PADDING_STATS}}")
    for result in Result:
        percent = percentify(outcomes.rate(result), 2)
        lines.append(f"{result.value:>{PADDING_STATS}}{percent:>{PADDING_STATS}}")

    lines.append(f"PLAYS: {outcomes.games}")
    if report.playrate is not None:  # the starting position has no previous move to compare against
        lines.append(f"Players played this {percentify(report.playrate, 2)} "
                     f"of the time after the previous move.")
    if report.incoming > 1:
        lines.append(f"Transposition: {report.incoming} different moves lead here, "
                     f"and these numbers combine them.")
    return "\n".join(lines)


def format_move_table(moves: Sequence[MoveReport]) -> str:
    """Return a table with one row of statistics per move."""
    if not moves:
        return "There's no more moves to list..."

    lines = [f"{'NEXT MOVE':<{PADDING_NEXT_MOVE}}"
             f"{'PLAYRATE':<{PADDING_RATES}}"
             f"{'WHITE WIN':<{PADDING_RATES}}"
             f"{'BLACK WIN':<{PADDING_RATES}}"
             f"{'DRAW':<{PADDING_RATES}}"
             f"{'NAME':<{PADDING_NAME}}".rstrip()]
    for report in moves:
        outcomes = report.outcomes
        row = (f"{report.move:<{PADDING_NEXT_MOVE}}"
               f"{percentify(report.playrate, 2):<{PADDING_RATES}}"
               f"{percentify(outcomes.rate(Result.WHITE), 2):<{PADDING_RATES}}"
               f"{percentify(outcomes.rate(Result.BLACK), 2):<{PADDING_RATES}}"
               f"{percentify(outcomes.rate(Result.DRAW), 2):<{PADDING_RATES}}"
               f"{report.name if report.name else UNNAMED:<{PADDING_NAME}}")
        lines.append(row.rstrip())
    return "\n".join(lines)


def format_tree(node: TreeNode) -> str:
    """
    Return the tree as an indented outline (its top position first, labelled with the move that
    reached it, if any). Branches cut off by a depth limit are marked with "...", and positions
    whose moves were already written out higher up are marked as transpositions.
    """
    lines: list[str] = []
    _tree_lines(node, 0, lines)
    return "\n".join(lines)


def _tree_lines(node: TreeNode, depth: int, lines: list[str]) -> None:
    """Append the lines for node and what follows it; depth is its indentation level."""
    if node.move is None:
        lines.append('(Root)')  # the starting position is not a move, so it is not drawn like one
    else:
        line = '    ' * depth + '╚══ ' + node.move
        if node.name:
            line += ' | ' + node.name
        lines.append(line + (SEEN_ABOVE if node.seen_above else ''))
    if node.cut:
        lines.append('    ' * (depth + 1) + '...')
    for child in node.children:
        _tree_lines(child, depth + 1, lines)


def format_help() -> str:
    """Return the help menu."""
    lines = ["Note: tc means time control (game duration in seconds). [] is optional parameter. () is required.",
             "Commands:"]
    for usage, description in HELP_ENTRIES:
        lines.append(f"  {usage:<{PADDING_COMMAND}}- {description}")
    return "\n".join(lines)


def format_timecontrols(time_controls: Iterable[int]) -> str:
    """
    Return the list of available time controls.

    >>> format_timecontrols([60, 180])
    'Time controls available: 60 sec, 180 sec'
    >>> format_timecontrols([])
    'No time controls available.'
    """
    available = sorted(time_controls)
    if not available:
        return "No time controls available."
    return "Time controls available: " + ", ".join(f"{tc} sec" for tc in available)


def format_scores_table(title: str, rows: Mapping[str, Mapping[str, float]]) -> str:
    """
    Return a table of predictors' scores: rows maps each predictor to its pooled scores (as
    services.evaluation_report.summary gives them).
    """
    width = max([len(name) for name in rows] + [len("PREDICTOR")]) + 2
    lines = [title, f"{'PREDICTOR':<{width}}{'TOP-1':>8}{'TOP-3':>8}{'LOG LOSS':>10}{'HAD DATA':>10}"]
    for name, s in rows.items():
        lines.append(f"{name:<{width}}{s['top1']:>8.1%}{s['top3']:>8.1%}{s['log_loss']:>10.2f}{s['known']:>10.0%}")
    return "\n".join(lines)


def format_curve_table(title: str, rows: Sequence[tuple[str, int, Mapping[str, float], Mapping[str, float]]]) -> str:
    """
    Return one predictor's scores at each history size: rows hold the size, how many players had
    fewer games than it, the pooled scores, and top-1 by stage of the opening.

    >>> print(format_curve_table("history", [("10", 0, {"top1": 0.5, "top3": 0.7, "log_loss": 1.234, "known": 0.4},
    ...                                       {"moves 1-5": 0.6})]))
    history
    GAMES  FEWER   TOP-1   TOP-3  LOG LOSS  HAD DATA  TOP-1 MOVES 1-5
    10         0   50.0%   70.0%     1.234       40%            60.0%
    """
    stages = list(dict.fromkeys(stage for *_, by_stage in rows for stage in by_stage))
    header = f"{'GAMES':<7}{'FEWER':>5}{'TOP-1':>8}{'TOP-3':>8}{'LOG LOSS':>10}{'HAD DATA':>10}"
    header += "".join(f"{'TOP-1 ' + stage.upper():>17}" for stage in stages)
    lines = [title, header]
    for size, fewer, s, by_stage in rows:
        line = f"{size:<7}{fewer:>5}{s['top1']:>8.1%}{s['top3']:>8.1%}{s['log_loss']:>10.3f}{s['known']:>10.0%}"
        line += "".join(f"{by_stage[stage]:>17.1%}" if stage in by_stage else f"{'':>17}" for stage in stages)
        lines.append(line)
    return "\n".join(lines)


def format_calibration_table(title: str, rows: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> str:
    """
    Return each predictor's calibration error, for its first choice and for every move: rows maps
    each predictor to its calibration (as services.evaluation_report.summary gives it).

    >>> print(format_calibration_table("Calibration", {"network": {"first_choice": {"error": 0.012},
    ...                                                            "every_move": {"error": 0.0034}}}))
    Calibration
    PREDICTOR   FIRST CHOICE  EVERY MOVE
    network            1.20%       0.34%
    """
    width = max([len(name) for name in rows] + [len("PREDICTOR")]) + 2
    lines = [title, f"{'PREDICTOR':<{width}}{'FIRST CHOICE':>13}{'EVERY MOVE':>12}"]
    for name, views in rows.items():
        first, every = (float(views[view]["error"]) for view in ("first_choice", "every_move"))
        lines.append(f"{name:<{width}}{first:>13.2%}{every:>12.2%}")
    return "\n".join(lines)


def format_move(move: str, ply: int) -> str:
    """
    >>> format_move("e4", 0), format_move("c5", 1)
    ('1. e4', '1... c5')
    """
    return f"{ply // 2 + 1}{'.' if ply % 2 == 0 else '...'} {move}"


def format_line(moves: Sequence[str]) -> str:
    """
    >>> format_line(["e4", "c5", "Nf3"])
    '1. e4 c5 2. Nf3'
    """
    return " ".join(f"{i // 2 + 1}. {move}" if i % 2 == 0 else move for i, move in enumerate(moves))


def format_performance(p: Optional[Performance]) -> str:
    """
    The player's score against the ratings' prediction, in points per 100 games, with its 95%
    range. Blank with too few games for a range, as the difference alone would mostly be luck.

    >>> format_performance(Performance(20, 0.4, 0.55, -0.15, -0.3, -0.004))
    '-15 (-30 to 0)'
    >>> format_performance(Performance(3, 1.0, 0.5, 0.5, None, None))
    ''
    """
    if p is None or p.low is None or p.high is None:
        return ""
    return _with_range(p.difference, p.low, p.high)


def _points(value: float) -> str:
    rounded = round(value * 100)  # an int, so -0.4 shows as 0, not -0
    return f"{rounded:+d}" if rounded else "0"


def _with_range(value: float, low: Optional[float], high: Optional[float], level: float = 0.0) -> str:
    """
    Return value against level in points per 100 games, with its 95% range if there is one.

    >>> _with_range(0.6, 0.55, 0.65, level=0.5), _with_range(0.2, None, None)
    ('+10 (+5 to +15)', '+20')
    """
    shown = _points(value - level)
    if low is None or high is None:
        return shown
    return f"{shown} ({_points(low - level)} to {_points(high - level)})"


def format_position(p: Optional[PositionValue]) -> str:
    """
    How good the player's position was after the opening, against a level one, in points per
    100 games, with its 95% range. Blank with too few games for a range.

    >>> format_position(PositionValue(20, 0.42, 0.35, 0.49))
    '-8 (-15 to -1)'
    >>> format_position(PositionValue(3, 0.9, None, None))
    ''
    """
    if p is None or p.low is None or p.high is None:
        return ""
    return _with_range(p.value, p.low, p.high, level=0.5)


def format_cause(spot: Spot, weak: bool) -> str:
    """
    Why a spot happens, in words, from the position after the opening.

    >>> spot = Spot(("e4",), None, Performance(20, 0.4, 0.55, -0.15, -0.3, -0.01), PositionValue(20, 0.42, 0.35, 0.49), "opening")
    >>> format_cause(spot, weak=True)
    'worse after the opening, -8 (-15 to -1)'
    """
    position = format_position(spot.position)
    middlegame = format_position(spot.middlegame)
    by_then = f", and {middlegame} after move {MIDDLEGAME_PLIES // 2}" if middlegame else ""
    if spot.cause == OPENING:
        return f"{'worse' if weak else 'better'} after the opening, {position}{by_then}"
    if spot.cause == LATER:
        return (f"{'level or better' if weak else 'level or worse'} after the opening, {position}{by_then}, "
                "so it goes later")
    return f"unclear: after the opening, {position}{by_then}" if position else ""


def format_share(share: Share) -> str:
    """
    An amount per game in points per 100 games, with its 95% range if there is one.

    >>> format_share(Share(0.071, 0.05, 0.09)), format_share(Share(-0.2, None, None))
    ('+7 (+5 to +9)', '-20')
    """
    return _with_range(share.value, share.low, share.high)


def format_time_results(report: ColourReport) -> str:
    """
    >>> print(format_time_results(ColourReport("white", 10, None, None, (), (), (), losses=4, time_losses=1, wins=5, time_wins=2)))
    Lost 4 games, 1 on time (25%); won 5, 2 on time (40%)
    """
    def part(count: int, on_time: int) -> str:
        return f"{on_time} on time ({on_time / count:.0%})" if on_time else "none on time"

    return (f"Lost {report.losses} games, {part(report.losses, report.time_losses)}; "
            f"won {report.wins}, {part(report.wins, report.time_wins)}")


def format_spot(spot: Spot, weak: bool = True) -> str:
    """
    >>> print(format_spot(Spot(("e4", "c5"), "Sicilian Defense", Performance(20, 0.4, 0.55, -0.15, -0.3, -0.01))))
    1. e4 c5 (Sicilian Defense): 20 games, scored 40% against 55% expected, -15 (-30 to -1)
    """
    p = spot.performance
    name = f" ({spot.opening})" if spot.opening else ""
    why = format_cause(spot, weak)
    return (f"{format_line(spot.line)}{name}: {p.games} games, scored {p.score:.0%} against {p.expected:.0%} expected, "
            f"{format_performance(p)}" + (f"; {why}" if why else ""))


def format_colour_report(report: ColourReport, username: str) -> str:
    """Return one colour's part of a scouting report: the summary, the tree of moves, and the spots."""
    lines = [f"{username} as {report.colour.capitalize()}: {report.games} games"
             + (f", rating {report.rating}" if report.rating is not None else "")]
    if report.performance is not None:
        p = report.performance
        against = format_performance(p)
        lines.append(f"Scored {p.score:.1%} against {p.expected:.1%} expected from the ratings"
                     + (f": {against} per 100 games" if against else ""))
    position = format_position(report.position)
    if position:
        lines.append(f"Position after the opening, against a level one: {position} per 100 games")
    middle = MIDDLEGAME_PLIES // 2
    if report.phases is not None:
        ph = report.phases
        lines.append(f"Where the points went, from a level start, per 100 games: opening {format_share(ph.opening)}, "
                     f"middlegame to move {middle} {format_share(ph.middlegame)}, after move {middle} "
                     f"{format_share(ph.late)} ({ph.games} games)")
    if report.conversion is not None:
        c = report.conversion
        parts = []
        if c.winning_score is not None:
            parts.append(f"winning in {c.winning} games, scored {c.winning_score:.0%}")
        if c.losing_score is not None:
            parts.append(f"losing in {c.losing}, scored {c.losing_score:.0%}")
        lines.append(f"After move {middle}: " + "; ".join(parts))
    if report.losses or report.wins:
        lines.append(format_time_results(report))
    if not report.moves:
        return "\n".join(lines)

    def rows(nodes: Sequence[ReportNode], opening: Optional[str]) -> list[tuple[str, ReportNode, str]]:
        found = []
        for node in nodes:
            # The opening's name only where it changes, so a long line isn't the same name repeated.
            named = node.opening if node.opening != opening else ""
            found.append(("  " * node.ply + format_move(node.move, node.ply), node, named or ""))
            found += rows(node.children, node.opening)
        return found

    table = rows(report.moves, None)
    width = max(len(label) for label, _, _ in table) + 2
    evaluated = report.position is not None
    after = f"{'AFTER OPENING':<17}" if evaluated else ""
    lines += ["", f"{'MOVE':<{width}}{'CHANCE':>7}{'GAMES':>7}  {'VS EXPECTED':<17}{after}OPENING"]
    for label, node, named in table:
        chance = f"{node.probability:.0%}" if node.by_player else f"({node.probability:.0%})"
        position = f"{format_position(node.position):<17}" if evaluated else ""
        lines.append(f"{label:<{width}}{chance:>7}{node.games:>7}  {format_performance(node.performance):<17}"
                     f"{position}{named}".rstrip())
    for title, spots, weak in (("Weak spots", report.weak_spots, True), ("Strong spots", report.strong_spots, False)):
        lines += ["", f"{title}:"]
        lines += [f"  {format_spot(spot, weak)}" for spot in spots] or ["  None clear."]
    return "\n".join(lines)


def format_scouting_report(report: ScoutingReport) -> str:
    """Return a scouting report as text."""
    speeds = report.speeds or "every speed"
    lines = [f"Scouting report on {report.username}: {report.games} games ({speeds}), "
             f"moves predicted by {report.predictor}.",
             "CHANCE is how likely they are to play a move; in brackets, how often their opponents played it.",
             "VS EXPECTED is their score against what the ratings predicted, in points per 100 games, "
             f"with a 95% range; blank with under {report.range_games} games."]
    if report.engine and report.opening_plies:
        lines.append(f"AFTER OPENING is how good their position was after move {report.opening_plies // 2}, "
                     f"against a level one, in points per 100 games, by {report.engine}.")
        lines.append("Winning or losing after the middlegame means about 3 pawns up or down.")
    for colour in (report.white, report.black):
        lines += ["", format_colour_report(colour, report.username)]
    return "\n".join(lines)


def format_interval(label: str, value: float, low: float, high: float, percent: bool) -> str:
    """
    Return a difference with its 95% range.

    >>> format_interval("top-1", 0.153, 0.12, 0.18, True)
    'top-1: +15.3 points (95% range +12.0 to +18.0)'
    >>> format_interval("log loss", -0.48, -0.55, -0.41, False)
    'log loss: -0.48 (95% range -0.55 to -0.41)'
    """
    if percent:
        return f"{label}: {value * 100:+.1f} points (95% range {low * 100:+.1f} to {high * 100:+.1f})"
    return f"{label}: {value:+.2f} (95% range {low:+.2f} to {high:+.2f})"
