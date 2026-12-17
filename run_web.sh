#!/usr/bin/env bash
# Start the Mood2Music local web app and open it in the browser.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

if [ ! -x "$HERE/.venv/bin/python" ]; then
  echo "Mood2Music venv missing. Run:" >&2
  echo "  uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt" >&2
  exit 1
fi

exec "$HERE/.venv/bin/python" -m m2m.web "$@"
