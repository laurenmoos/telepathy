# Telepathy

Telepathy evolves programs that steer a frozen Qwen model on ARC-AGI puzzles.
A second frozen Qwen role proposes, mutates, and merges steering programs.
The search ranks candidates on task feedback and retains the strongest programs.

## Run locally

Set `TELEPATHY_PYTHON` to your Python environment if needed. The default model
is the cached Qwen3-8B 4-bit model.

```sh
telepathy/run.sh steering --print-config
telepathy/run.sh steering --arc-scope puzzle --problem-file puzzle.json
python3 -m telepathy.eval.evolution_dashboard runs/evolution-arc/evolution.json
```

The [shared search defaults](telepathy/config.yaml) and the selected
task's defaults are merged before applying `--config` and CLI overrides.
Bundled steering prompt templates are in [prompts.yaml](telepathy/prompts.yaml).
The `runtime` block at the bottom of the config holds shared execution settings
and per-task resource budgets.
Custom YAML can put task overrides under `tasks.arc` or `tasks.lean`. Paths
are relative to the repository root when launching with `telepathy/run.sh`.
The trace records the effective pipeline and input identities. Use a fresh
output directory when changing prompts or scoring settings.

## Task adapters

The shared steering runner handles model calls, candidate selection, cache
records, and traces. Each package under `telepathy/tasks/` owns its inputs,
prompts, feature extraction, and scoring. The registry loads the selected
adapter's defaults. ARC runs a per-puzzle curriculum.
Lean supplies its theorem verifier, data preparation, and LoRA training.
`python -m telepathy` and `telepathy/run.sh` use the same command entry point.

The shared program cache reuses activation directions, unsteered baselines,
and evaluated steering programs across runs with matching problem inputs and
evaluator settings. Imported programs can seed generation zero. Per-puzzle
ARC uses `runs/arc-cache` by default, and Lean uses `runs/theorem-cache`.
Use `--cache-dir` to set the location.

## ARC

Run the per-puzzle curriculum with `python -m telepathy arc --problem-file puzzle.json`.
ARC's task adapter in `telepathy/tasks/arc/adapter.py` loads puzzle inputs and
starts the curriculum after the shared CLI resolves the config.
The ARC stage loop lives in `telepathy/tasks/arc/curriculum.py` and calls
the shared evolution engine to advance one generation at a time.
The curriculum learns a steering program for each visible demo, tests how well those programs
migrate to other visible demos, and seeds a fresh search on a held-out demo with
the best migrants. It freezes the top-ranked program in the held-out cache before
running the original ARC test. The original test outputs are used only for scoring.

For ARC, list labeled puzzle JSONs in `tasks.arc.problem_selection.files`
or pass `--problem-file` once per puzzle. ARC extracts directions only from
visible demonstrations. During each stage, it compares steered predictions
against an unsteered baseline. Final success requires an exact match on every
test grid.

The `tasks.arc.fitness_scoring` settings count exploration breeding rounds after
the initial population. Exploration keeps one program per predicted grid and
prefers unseen grids. Exploitation starts from the best programs anywhere in
that island's archive and ranks by exact grid equality first. Genotype logging
counts distinct programs and write-target sets without affecting selection.

```sh
telepathy/run.sh arc --print-config
telepathy/run.sh arc --problem-file puzzle.json
```

## Lean

Set `TELEPATHY_LEAN_ROOT` to a Lean checkout with Mathlib. A statement file
contains one theorem ending in `:= by`. Pass `--statement-file` once per
theorem.

```sh
telepathy/run.sh steering --task lean --statement-file examples/steering/workbook_49349.lean
```

With several theorem files, one GPU worker batches model calls while Lean
checks completed batches on CPU workers. Use `--verify-workers 0` for serial
checking. `--record-tokens` records token IDs for comparing the two schedules.
For the original unquantized Qwen3-8B weights, pass `--model Qwen/Qwen3-8B`
and `--require-bf16`.
The CUDA deployment used `mlx[cuda12]==0.32.5` and `mlx-lm==0.32.2` with
NumPy and PyYAML.

The dashboard shows aggregate fitness by generation across the theorem panel.
The trace records individual proposals and Lean feedback. View a saved trace with
`python3 -m telepathy.eval.evolution_dashboard runs/evolution-lean/evolution.json`.

## Steering programs

`read(name)` returns standardized activation values for the current tokens.
`write(name, amount)` adds a scalar or per-token value along that direction at
its layer. By default, Lean identifies goal, binder, and subexpression spans.
The extractor selects up to `max_spans` per theorem and uses that same set at
every configured layer. One frozen Qwen prompt pass captures their activations,
and the extractor contrasts each span with the rest of the statement. The saved labels describe
those source spans. Runs with matching theorem, prover and extraction settings
share the resulting feature table even if their proof token budgets differ.
`instruction_extraction.implementation: theorem_pca` selects the historical
extractor for older run configurations.
