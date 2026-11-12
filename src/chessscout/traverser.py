"""
Traverser is the class that takes in a position graph and allows for user interaction.

Commands emulate navigation of a filesystem using the terminal; directories are positions.
The Traverser is the controller: it parses commands, works out what to show, and prints it.
All text is produced by views.py.
"""
from typing import Optional

from chessscout.position_graph import MoveEdge, Position
from chessscout.views import (format_help, format_move_table, format_path, format_stats,
                              format_timecontrols, format_tree)

EXIT_COMMANDS = ('exit', 'quit')
COMMANDS = ['ls', 'cd', 'tree', 'info', 'settc', 'help', 'stats', 'timecontrols', *EXIT_COMMANDS]
LS_PARAMETERS = ('asc', 'desc', 'played')


class Traverser:
    """
    A class that binds with a position graph to allow for user traversal and displaying stats.

    Different timecontrols can be selected when displaying stats.
    """
    # Private Instance Attributes:
    # - _home: The "home directory". That is, the starting position
    # - _route: The moves taken from _home to the current position. A position can be reached
    #   in several ways, so this is what tells 'cd ..' which way we came.
    # - _timecontrol: The current global timecontrol, or None if none has been set yet.
    #   Every command that needs one resolves it to a plain int first (see _resolve_tc), so
    #   nothing below that point has to deal with None.
    _home: Position
    _route: list[MoveEdge]
    _timecontrol: Optional[int]

    def __init__(self, home: Position, default_tc: Optional[int] = None) -> None:
        """
        Create and bind a Traverser's home to the given position.

        Sets the default time control to the given one, if provided. Otherwise, have no timecontrol
        set.
        """
        self._home = home
        self._route = []
        self._timecontrol = default_tc

    @property
    def _current(self) -> Position:
        """Return the position the traverser is currently in."""
        return self._route[-1].target if self._route else self._home

    def interactive(self) -> None:
        """
        Start the interactivitiy of the Traverser, allowing for user input to navigate through the
        binded graph. Ends on 'exit'/'quit', end of input, or Ctrl-C.
        """
        while True:
            try:
                raw_user_input = input(f"{self._path_to_str()}: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            base, parameter = parse_command(raw_user_input)
            if not base:  # blank line
                continue
            if base in EXIT_COMMANDS:
                break
            if validate_command(base):
                self.handle_input(base, parameter)
            else:
                print(f"chessscout: command not found: {base}")

    def handle_input(self, command: str, param: Optional[str] = None) -> None:
        """
        Attempts to handle the command and parameter.
        """
        if command == 'ls':
            if param and param not in LS_PARAMETERS:  # If the parameter was invalid
                print(f"ls: Expected no parameter or one of {list(LS_PARAMETERS)}, got {param}")
                return
            self.ls(param)
        elif command in {'info', 'stats'}:
            tc = self._resolve_tc(command, param)
            if tc is not None:
                self.output_stats(tc)
        elif command == 'help':
            self.output_help()
        elif command == 'tree':
            self._handle_tree(param)
        elif command == 'settc':
            self._handle_settc(param)
        elif command == 'cd':
            self.apply_traverse(param)
        elif command == 'timecontrols':
            self.timecontrols()

    def _handle_tree(self, param: Optional[str]) -> None:
        """Handle 'tree [depth]'."""
        if not param:
            self.output_tree()
            return
        depth = parse_positive_int(param)
        if depth is None:
            print(f"tree: Expected positive int or no parameter, got {param}")
            return
        self.output_tree(depth)

    def _handle_settc(self, param: Optional[str]) -> None:
        """Handle 'settc (tc)'."""
        tc = parse_positive_int(param) if param else None
        if tc is None:
            print(f"settc: Expected positive int, got {param}")
            return
        self._timecontrol = tc
        print(f"Set global timecontrol to {tc}.")
        if tc not in self._home.stats.time_controls:
            print(f"Warning: no games with time control {tc} in this dataset (see 'timecontrols').")

    def _resolve_tc(self, command: str, param: Optional[str] = None) -> Optional[int]:
        """
        Return the time control that command should use: the one given in param if there is
        one, otherwise the global one.

        If there is no usable time control (param is not a positive int, or param is missing
        and no global time control is set), print why and return None.
        """
        if param:
            tc = parse_positive_int(param)
            if tc is None:
                print(f"{command}: Expected positive int or no parameter, got {param}")
            return tc
        if self._timecontrol is None:
            print(f"{command}: No time control is set. Use 'settc (tc)' first (see 'timecontrols').")
        return self._timecontrol

    def output_help(self) -> None:
        """
        Print out help information.
        """
        print(format_help())

    def timecontrols(self) -> None:
        """
        Print the time controls that appear in the loaded games. (-1 marks games with an
        unknown time control; it is not one you can choose.)
        """
        print(format_timecontrols(tc for tc in self._home.stats.time_controls if tc > 0))

    def output_tree(self, max_depth: Optional[int] = None) -> None:
        """
        Output the moves RELATIVE to the current position, optionally only max_depth levels deep.
        """
        move = self._route[-1].san if self._route else None
        print(format_tree(self._current, max_depth, move))

    def output_stats(self, tc: int) -> None:
        """
        Print out the statistics for the current position, for the given time control.
        """
        print(format_stats(self._current, tc, self._route))

    def ls(self, param: Optional[str] = None) -> None:
        """
        List-moves that are one level deeper than current, using global timecontrol

        Given the param, output in a specific way. If no param given, just output without any
        changes

        Preconditions:
         - param is None or param in {'asc', 'desc', 'played'}
        """
        tc = self._resolve_tc('ls')
        if tc is None:
            return

        next_moves = self._current.moves
        if param == "asc":
            next_moves = sorted(next_moves, key=lambda edge: edge.get_playrate(tc))
        elif param == "desc":
            next_moves = sorted(next_moves, key=lambda edge: edge.get_playrate(tc), reverse=True)
        elif param == "played":
            next_moves = [edge for edge in next_moves if edge.stats.get_plays(tc) > 0]

        print(format_move_table(next_moves, tc))

    def apply_traverse(self, param: Optional[str]) -> bool:
        """
        Attempt to traverse through the given path, just like how a cd in the terminal would.
        Return whether the traverser moved.

        - No parameter goes home, like a bare cd.
        - '/' separates moves. '~' is home, '..' is the previous position (staying put at the
          top), '.' and empty parts (a trailing or doubled '/') do nothing.
        - A path starting with '/' is absolute (from home), so a path copied from the prompt works.
        - The move is all-or-nothing: if any part of the path is invalid, say so and stay where
          you are.
        """
        route = self._resolve_path(param)
        if route is None:
            print(f"cd: Could not navigate path {param}")
            return False
        self._route = route
        return True

    def _resolve_path(self, param: Optional[str]) -> Optional[list[MoveEdge]]:
        """Return the route that the path param leads to, or None if it doesn't exist. Moves nothing."""
        if param is None or not param.strip():
            return []
        route = [] if param.startswith('/') else list(self._route)
        for part in param.split('/'):
            part = part.strip()
            if part in ('', '.'):
                continue
            if part == '~':
                route = []
            elif part == '..':
                route = route[:-1]
            else:
                edge = (route[-1].target if route else self._home).get_move(part)
                if edge is None:
                    return None
                route.append(edge)
        return route

    def _path_to_str(self) -> str:
        """Return the current route as a path, e.g. '/e4/e5'."""
        return format_path([edge.san for edge in self._route])


def parse_command(command: str) -> tuple[str, Optional[str]]:
    """
    Parse command into the actual command and param as a tuple (choice, param).

    If no param is given, the param is None.
    If given empty string, choice is "", param is None.

    >>> parse_command("cd e4/e5")
    ('cd', 'e4/e5')
    >>> parse_command("ls")
    ('ls', None)
    >>> parse_command("apples 40")
    ('apples', '40')
    >>> parse_command("  ls   desc  ")
    ('ls', 'desc')
    """
    split = command.split(maxsplit=1)
    choice, param = "", None
    # The split can have 0, 1, or 2 elements.
    # 0 element case (empty input) handled by default choice initialization.
    if len(split) == 1:
        choice = split[0]
    elif len(split) == 2:  # len(split) == 2 as max due to maxsplit=1
        choice, param = split[0], split[1].strip()
    return choice, param


def validate_command(cmd: str) -> bool:
    """
    Return whether the command (the base command, without parameters) is a valid command.
    >>> validate_command('apples')
    False
    >>> validate_command('ls')
    True
    """
    return cmd in COMMANDS


def parse_positive_int(text: str) -> Optional[int]:
    """
    Return text as a positive int, or None if it isn't one.

    >>> parse_positive_int('180')
    180
    >>> parse_positive_int('-5') is None
    True
    >>> parse_positive_int('abc') is None
    True
    """
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value > 0 else None
