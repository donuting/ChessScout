"""A simple on-disk cache for downloaded text."""
import os
from typing import Callable, Optional


def read_through(path: Optional[str], download: Callable[[], str], refresh: bool = False) -> str:
    """
    Return the text saved at path, if there is any. Otherwise call download and save its result.

    A path of None turns caching off. refresh downloads again even if the text is saved. If
    download raises, nothing is saved.
    """
    if path is None:
        return download()
    if not refresh:
        saved = read_text(path)
        if saved is not None:
            return saved
    text = download()
    write_text(path, text)
    return text


def read_text(path: str) -> Optional[str]:
    """Return the text saved at path, or None if there is none."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read()


def write_text(path: str, text: str) -> None:
    """
    Save text at path, creating its folder if needed. The text is written to a temporary file
    first, so an interrupted write leaves the old text in place.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(temporary, path)
