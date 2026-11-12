"""Errors that interfaces need to handle without knowing which source raised them."""


class GameSourceError(Exception):
    """Raised with a readable message when games can't be fetched from a source."""
