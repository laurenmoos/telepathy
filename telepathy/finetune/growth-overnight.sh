#!/usr/bin/env bash
# Run from the repository root with the usual Lean environment active.
set -eu -o pipefail

python_bin=${TELEPATHY_PYTHON:-python}
root=runs/steering-growth
eval_dir=${TELEPATHY_GROWTH_EVAL_DIR:-$root/eval-v2}
start=runs/steering-compositions/checkpoints/10/adapters
status=$root/overnight-status.txt
mkdir -p "$eval_dir"

phase() {
    local title=$1
    shift
    printf '%s %s started\n' "$(date '+%F %T')" "$title" | tee -a "$status"
    if "$@"; then
        printf '%s %s complete\n' "$(date '+%F %T')" "$title" | tee -a "$status"
        return 0
    fi
    printf '%s %s failed\n' "$(date '+%F %T')" "$title" | tee -a "$status"
    return 1
}

evaluate() {
    "$python_bin" -u -m telepathy.eval.growth --out "$eval_dir" --batch 4 "$@" ||
        "$python_bin" -u -m telepathy.eval.growth --out "$eval_dir" --batch 2 "$@"
}

checkpoint_writer() {
    printf 'checkpoint-%s=%s/checkpoints/%s/adapters' "$1" "$root" "$1"
}

train() {
    local batch=$1 end=$2
    "$python_bin" -u -m telepathy.finetune.rl --stage train \
        --set prover=runs/ft_lean/step-250 --set "out=$root" --set "start=$start" \
        --set table_source=runs/steering --set baseline_source=runs/steering-compositions \
        --set unsolved_only=true --set compose=true --set grow=true --set "steps=$end" \
        --set problems=1 --set group=3 --set "rollout_batch=$batch" --set growth_rounds=4 --set min_writes=3 \
        --set growth_seed_problem=lean_workbook_9826 --set 'growth_seed_writes=[simp@12, rw@24]' \
        --set growth_replay_problem=lean_workbook_plus_5612 --set growth_replay_every=8 \
        --set train_proof_tokens=128 --set defer_eval=true --set 'stage_schedule=[explore]'
}

train_with_retry() {
    train 4 "$1" || train 2 "$1"
}

phase gates evaluate --gate-case "$root/0006-lean_workbook_plus_5612.json" || true
phase first-comparison evaluate --cases 4 --controls --writer "starting=$start" \
    --writer "$(checkpoint_writer 6)" --writer "$(checkpoint_writer 10)" || true
phase training-to-20 train_with_retry 20
phase checkpoint-20-comparison evaluate --cases 4 --writer "$(checkpoint_writer 20)" || true
phase training-to-40 train_with_retry 40
phase held-out-comparison evaluate --cases 20 --controls --writer "starting=$start" \
    --writer "$(checkpoint_writer 6)" --writer "$(checkpoint_writer 10)" --writer "$(checkpoint_writer 40)"
