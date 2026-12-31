"""services.games: loading and choosing among games."""
import pytest

from chessscout.services.games import load_pgn_files


def test_load_pgn_files_raises_straight_away_for_a_missing_file(tmp_path):
    """The command handles this error, so it must not wait until the games are first used."""
    with pytest.raises(FileNotFoundError):
        load_pgn_files([str(tmp_path / "nope.pgn")])
