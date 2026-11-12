"""Shared configuration stays sensible."""
from chessscout import display_config


def test_padding_constants_are_positive_ints():
    paddings = [value for name, value in vars(display_config).items() if name.startswith("PADDING_")]
    assert paddings
    assert all(isinstance(value, int) and value > 0 for value in paddings)
