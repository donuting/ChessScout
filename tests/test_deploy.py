"""deploy/huggingface_space.py: staging the files a Hugging Face Space needs (nothing is uploaded)."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "deploy" / "huggingface_space.py"
spec = importlib.util.spec_from_file_location("huggingface_space", SCRIPT)
assert spec is not None and spec.loader is not None
space = importlib.util.module_from_spec(spec)
spec.loader.exec_module(space)


def test_staging_gives_the_space_its_readme_and_keeps_the_package_buildable(tmp_path):
    files = space.stage(tmp_path, "someone/ChessScout")
    assert {"Dockerfile", "README.md", "PROJECT.md", "pyproject.toml"} <= set(files)
    assert "src/chessscout/resources/nets/net_32x4_full.pt" in files
    assert "src/chessscout/interfaces/web/static/app.js" in files
    assert not any("__pycache__" in name for name in files)
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\n") and "sdk: docker\n" in readme and "app_port: 7860\n" in readme
    assert "https://github.com/someone/ChessScout" in readme
    assert (tmp_path / "PROJECT.md").read_text(encoding="utf-8").startswith("# ChessScout")
    assert 'readme = "PROJECT.md"' in (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert "COPY pyproject.toml PROJECT.md ./" in (tmp_path / "Dockerfile").read_text(encoding="utf-8")


def test_the_dry_run_uploads_nothing(capsys):
    assert space.main(["someone/chessscout", "--dry-run"]) == 0
    assert "Staged" in capsys.readouterr().out


@pytest.mark.parametrize("argv, message", [(["chessscout"], "<user>/<name>"),
                                           (["someone/chessscout"], "Set HF_TOKEN")])
def test_it_says_what_is_missing(monkeypatch, capsys, argv, message):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert space.main(argv) == 1
    assert message in capsys.readouterr().err
