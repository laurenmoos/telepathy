#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."

data_pid=${1:-}
stage() {
  printf '\n[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*"
  bash telepathy/run.sh "$@"
}

if [ -n "$data_pid" ]; then
  case "$data_pid" in
    *[!0-9]*) printf '%s\n' 'Expected a Lean data-preparation PID' >&2; exit 2 ;;
  esac
  printf 'Waiting for Lean data preparation (PID %s)\n' "$data_pid"
  while kill -0 "$data_pid" 2>/dev/null; do sleep 15; done
else
  stage lean-data
fi
test -s runs/ft_lean/data/train.jsonl && test -s runs/ft_lean/data/valid.jsonl || {
  printf '%s\n' 'Lean data preparation did not produce both training and validation records' >&2
  exit 1
}

stage finetune telepathy/finetune/lora_lean.yaml
stage steering --stage prover
stage steering --stage warmup
stage finetune telepathy/finetune/lora_writer.yaml
stage steering --stage train
stage steering --stage test
