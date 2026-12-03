# FunSearch with feedback

Continue from the cloud program-diff run. Qwen writes a SEARCH/REPLACE diff
against an existing Python steering program. The trainer applies and compiles
the diff, runs the resulting program during a frozen Qwen prover's forward
passes, and checks the proof with Lean. RL updates the edit writer. To keep the
next comparison interpretable, use the same frozen prover and reward.

## Baseline run

The baseline is `runs/steering-program-diff-cloud`, produced at commit
`01d7d4669c6abb7a89e9e80860a6ad92870dc0f7`. It used two Qwen3-8B 4-bit adapters,
384 proof tokens, temperature 0.55, and up to six scored edits or 18 proposals
per theorem. It completed eight episodes in epoch 1 and four in epoch 2.
Checkpoint 12 is the last saved update. Episode 13 was interrupted.

Across the completed episodes, 58 of 160 proposals were scored. There were
99 duplicates and three invalid diffs. Two scored edits passed Lean, both
yielding `norm_cast` on the same theorem in different epochs. Peak active GPU
memory was 11.36 GiB on an RTX 4090. The pod was terminated.

The search tracked duplicate programs but left that information out of the
writer's prompt. On one theorem the writer kept switching the same weight
between 1.0 and 2.0. Replaying the prompt at 0.55 produced the same edit five
times in eight batched samples and seven times in eight serial samples. At 1.15,
the same edit still appeared four times in eight samples.

## Next experiment

Start both conditions from checkpoint 12 and use the saved theorem panel and
unsteered attempts. The control uses the existing prompt. In the feedback
condition, give the writer the selected parent and a compact history of programs
or diffs already tried, with the Lean outcome or relevant diagnostic. Include
other tried branches so the writer can avoid revisiting an existing program.
Keep each action a diff and let Qwen choose the edit.

First replay the duplicate-heavy episodes at matched proposal budgets and
temperature. Count unique compilable programs per proposal, with separate counts
for duplicates and invalid diffs. Then measure distinct Lean-verified proofs,
theorems solved, and verification cost. Mean reward includes credit for changing
an output even when Lean rejects it, so report it alongside verified proof counts.

Use separate output directories for control and feedback. The first comparison
starts with the prompt change alone. Later experiments can evaluate transfer to
held-out theorems and whether training the prover on saved verified proofs
improves its unsteered solve rate.

## Files and launch

Run from the main checkout. Keep these artifacts outside Git.

| Artifact | Local path |
| --- | --- |
| Cloud traces, manifest, baselines, and instruction tables | `runs/steering-program-diff-cloud/` |
| Latest writer adapter | `runs/steering-program-diff-cloud/checkpoints/12/adapters/` |
| Historical starting writer | `runs/steering-program-diff-cloud/start/adapters/` |
| Frozen Lean prover | `runs/ft_lean/step-250/` |
| Original Lean training and validation split | `runs/ft_lean/data/` |
| Lean Workbook | `data/lean_workbook/lean_workbook.json` |

The historical run used the Hugging Face model revision
`545dc4251c05440727734bcd94334791f6ab0192`. Use Lean 4.24.0 and Mathlib v4.24.0.

```sh
telepathy/run.sh steering \
  --set out=runs/steering-funsearch-control \
  --set baseline_source=runs/steering-program-diff-cloud \
  --set 'archive_panel=[lean_workbook_49349, lean_workbook_plus_28319, lean_workbook_plus_196, lean_workbook_plus_49959, lean_workbook_47510, lean_workbook_plus_1832, lean_workbook_plus_65589, lean_workbook_plus_50660]'

python3 -m telepathy.eval.run_dashboard runs/steering-funsearch-control --port 8765
```

For a future Linux GPU run, the cloud job used `mlx[cuda]==0.32.5` and
`mlx-lm==0.32.2`. On the Runpod CUDA 12.8 image, unsetting
`LD_LIBRARY_PATH` let MLX load the CUDA libraries installed with its wheel.
Build Mathlib's cache on pod-local disk and write traces and checkpoints to
persistent storage. Before scaling up, check one real Qwen backpropagation step
and confirm that Lean accepts a valid proof and rejects an invalid one.
