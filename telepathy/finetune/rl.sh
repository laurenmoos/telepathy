#!/bin/zsh
# The offline training job (finetune/rl.py): keeps the Mac awake on power, and restarts after a crash
# (it continues from the last saved update). Extra arguments go to rl.py.
#   nohup telepathy/finetune/rl.sh > runs/rl.log 2>&1 &
cd "$(dirname "$0")/../.."
finished() { .venv/bin/python -c "import json,yaml,sys; s=json.load(open('runs/rl/state.json')); c=yaml.safe_load(open('telepathy/finetune/rl.yaml')); sys.exit(0 if s['step']>=c['steps'] else 1)" 2>/dev/null }
for try in 1 2 3 4 5 6; do
  echo "== start $try at $(date)"
  caffeinate -i -s env PYTHONPATH=. .venv/bin/python -u -m telepathy.finetune.rl "$@" 2>&1 | grep --line-buffered -v Warning
  finished && break
  sleep 30
done
echo "== stopped at $(date)"
