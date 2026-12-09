#!/usr/bin/env bash
# Build the editor (first run only) and start Brick Agents at http://127.0.0.1:8020
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d frontend/dist ]; then
  echo "Building the editor…"
  (cd frontend && npm install --silent && npm run build)
fi
cd backend
exec uv run brickagents "$@"
