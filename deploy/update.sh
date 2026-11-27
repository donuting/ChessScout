#!/usr/bin/env bash
# Bring the server up to date with GitHub and restart the demo on the new code.
# Run on the server, from anywhere: ~/chessscout/deploy/update.sh
# The "Deploy" workflow in GitHub Actions runs this over SSH.
set -euo pipefail

cd "$(dirname "$0")/.."
branch="${1:-main}"

git fetch --quiet origin "$branch"
# The server never edits the code, so it simply takes what GitHub has.
git checkout --quiet --force -B "$branch" "origin/$branch"
echo "Now on $(git log -1 --format='%h %s')"

docker compose -f deploy/compose.yaml up -d --build --remove-orphans
# Old images are 2 GB each; keep only the one in use.
docker image prune -f >/dev/null
docker compose -f deploy/compose.yaml ps
