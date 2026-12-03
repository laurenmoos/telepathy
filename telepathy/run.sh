#!/bin/bash
# Run from anywhere; runs/ sits at the repo root.
set -e
cd "$(dirname "$0")/.."

PY=${TELEPATHY_PYTHON:-python3}
if [ -z "${TELEPATHY_PYTHON:-}" ] && [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
fi
export HF_HUB_OFFLINE=1

case "${1:-}" in
  attempt) shift; exec "$PY" -m telepathy.tasks.attempt "$@" ;;
  lean-data) shift; exec "$PY" -m telepathy.finetune.lean_data "$@" ;;
  finetune) shift; exec "$PY" -m telepathy.finetune.train "$@" ;;
  steering) shift; exec "$PY" -m telepathy.finetune.evolution "$@" ;;
  ""|-h|--help)
    printf '%s\n' 'Usage: telepathy/run.sh COMMAND [options]' \
      'Commands: attempt, lean-data, finetune, steering'
    ;;
  *) printf 'Unknown command: %s\n' "$1" >&2; exit 2 ;;
esac
