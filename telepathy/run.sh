#!/bin/bash
# Run from anywhere; runs/ sits at the repo root.
set -e
cd "$(dirname "$0")/.."

PY=${TELEPATHY_PYTHON:-python3}
if [ -z "${TELEPATHY_PYTHON:-}" ] && [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
fi
exec "$PY" -m telepathy "$@"
