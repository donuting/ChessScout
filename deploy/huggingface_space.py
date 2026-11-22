"""
Upload ChessScout to a Hugging Face Space, as a Docker Space.

A Space is its own repository: it needs a README with a settings header (the "front matter"),
and it stores binary files such as the network with Xet rather than plain git. So this script
copies only what the image needs (Dockerfile, pyproject.toml, README.md, src/) into a staging
folder, writes the Space's README there, and uploads the folder with huggingface_hub, which
handles the binary files. The project's own README stays as it is.

    pip install huggingface_hub
    python deploy/huggingface_space.py <user>/<space> --dry-run    # stage only, and list the files
    python deploy/huggingface_space.py <user>/<space> --dry-run --keep staged   # ... and keep them
    HF_TOKEN=... python deploy/huggingface_space.py <user>/<space>  # upload

The token needs write access to the Space. It's read from HF_TOKEN, never from the command line.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["Dockerfile", "pyproject.toml", "README.md"]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")

SPACE_README = """---
title: ChessScout
emoji: ♟️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Scout a Lichess player's openings
---

# ChessScout

Enter a Lichess username to see what that player is likely to play in the opening, and where
they do badly. It downloads their last 500 games, fine-tunes a small neural network on their
moves, and builds a tree of their likely moves with their score in each line against what the
ratings predicted. A report takes about a minute.

Source, method and measured results: https://github.com/{repository}
"""


def stage(folder: Path, repository: str) -> list[str]:
    """Copy what the Space needs into folder, and return the files staged, relative to it."""
    for name in FILES:
        shutil.copy2(ROOT / name, folder / name)
    shutil.copytree(ROOT / "src", folder / "src", ignore=IGNORE)
    # The Space's README is the one Hugging Face shows; the project's goes in as PROJECT.md so
    # pyproject.toml, which names README.md, still finds a README to build the package with.
    shutil.move(folder / "README.md", folder / "PROJECT.md")
    (folder / "README.md").write_text(SPACE_README.format(repository=repository), encoding="utf-8")
    pyproject = folder / "pyproject.toml"
    pyproject.write_text(pyproject.read_text(encoding="utf-8").replace('readme = "README.md"', 'readme = "PROJECT.md"'),
                         encoding="utf-8")
    dockerfile = folder / "Dockerfile"
    dockerfile.write_text(dockerfile.read_text(encoding="utf-8").replace("COPY pyproject.toml README.md ./",
                                                                         "COPY pyproject.toml PROJECT.md ./"),
                          encoding="utf-8")
    return sorted(str(path.relative_to(folder)).replace(os.sep, "/") for path in folder.rglob("*") if path.is_file())


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Upload ChessScout to a Hugging Face Docker Space.")
    parser.add_argument("space", help="The Space, as <user>/<name>")
    parser.add_argument("--repository", default="donuting/ChessScout",
                        help="The GitHub repository the Space links to (default: %(default)s)")
    parser.add_argument("--dry-run", action="store_true", help="Stage the files and list them, without uploading")
    parser.add_argument("--keep", help="Also copy the staged files to this folder, e.g. to docker build them")
    args = parser.parse_args(argv)
    if args.space.count("/") != 1:
        print("The Space must be given as <user>/<name>.", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        files = stage(folder, args.repository)
        print(f"Staged {len(files)} files:")
        for name in files:
            print(f"  {name}")
        if args.keep:
            shutil.copytree(folder, args.keep, dirs_exist_ok=True)
            print(f"Copied them to {args.keep}.")
        if args.dry_run:
            return 0
        token = os.environ.get("HF_TOKEN")
        if not token:
            print("Set HF_TOKEN to a Hugging Face token with write access to the Space.", file=sys.stderr)
            return 1
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.upload_folder(repo_id=args.space, repo_type="space", folder_path=str(folder),
                          commit_message="Deploy ChessScout", delete_patterns="*")
        print(f"Uploaded. The Space rebuilds itself: https://huggingface.co/spaces/{args.space}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
