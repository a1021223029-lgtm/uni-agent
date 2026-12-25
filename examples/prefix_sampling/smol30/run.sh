#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/config.sh"
case "${1:-}" in
    pilot|baseline|prefix) ;;
    *) echo 'Usage: bash run.sh pilot|baseline|prefix' >&2; exit 2 ;;
esac
if [[ ! -s "$HOME/.ray/auth_token" ]]; then
    echo "Missing Ray token in ~/.ray/auth_token" >&2
    exit 1
fi
mkdir -p "$B"
cd "$B"
exec 8>"$B/prepare.lock"
flock -n 8 || { echo 'Another run owns this directory' >&2; exit 1; }
if [[ ! -s "$D/staged" ]]; then
    uv run --no-project --python 3.12 --with pyarrow python "$here30/prep.py"
    bash "$here30/stage.sh"
fi
exec bash "$here30/start.sh" "$1"
