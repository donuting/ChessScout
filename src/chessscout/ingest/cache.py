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
    if not refresh and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    text = download()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text
