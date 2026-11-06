"""ingest.cache: saving downloads, and when they are reused."""
import pytest

from chessscout.ingest.cache import read_through


def counting_download(text="downloaded"):
    calls = []

    def download():
        calls.append(1)
        return text

    return download, calls


def test_no_path_means_no_caching():
    download, calls = counting_download()
    assert read_through(None, download) == "downloaded"
    assert read_through(None, download) == "downloaded"
    assert len(calls) == 2


def test_first_read_downloads_and_saves(tmp_path):
    path = tmp_path / "saved.pgn"
    download, calls = counting_download()
    assert read_through(str(path), download) == "downloaded"
    assert path.read_text(encoding="utf-8") == "downloaded"
    assert len(calls) == 1


def test_second_read_comes_from_disk(tmp_path):
    path = str(tmp_path / "saved.pgn")
    download, calls = counting_download()
    read_through(path, download)
    assert read_through(path, download) == "downloaded"
    assert len(calls) == 1


def test_refresh_downloads_again(tmp_path):
    path = str(tmp_path / "saved.pgn")
    read_through(path, counting_download("old")[0])
    assert read_through(path, counting_download("new")[0], refresh=True) == "new"
    assert read_through(path, counting_download("unused")[0]) == "new"


def test_missing_folders_are_created(tmp_path):
    path = tmp_path / "a" / "b" / "saved.pgn"
    read_through(str(path), counting_download()[0])
    assert path.exists()


def test_non_ascii_text_survives(tmp_path):
    path = str(tmp_path / "saved.pgn")
    read_through(path, counting_download("Grünfeld")[0])
    assert read_through(path, counting_download("unused")[0]) == "Grünfeld"


def test_failed_download_saves_nothing(tmp_path):
    def failing():
        raise RuntimeError("no network")

    with pytest.raises(RuntimeError):
        read_through(str(tmp_path / "saved.pgn"), failing)
    assert list(tmp_path.iterdir()) == []
