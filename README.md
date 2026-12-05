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

The [shared search defaults](telepathy/finetune/evolution.yaml) and the selected
task's defaults are merged before applying `--config` and CLI overrides.
Custom YAML can put task overrides under `tasks.arc` or `tasks.lean`. Paths
are relative to the repository root when launching with `telepathy/run.sh`.
The trace records the effective pipeline and input identities. Use a fresh
output directory when changing prompts or scoring settings.

## Task adapters

The shared steering runner handles model calls, candidate selection, cache
records, and traces. Each package under `telepathy/tasks/` owns its inputs,
prompts, feature extraction, and scoring. The registry loads the selected
adapter's defaults. ARC supplies its grid-program and staged search modes.
Lean supplies its theorem verifier, data preparation, and LoRA training.
`python -m telepathy` and `telepathy/run.sh` use the same command entry point.

## ARC

See [one steering program per ARC task](telepathy/tasks/arc/README.md) for a
worked example of the grids Qwen sees on each pass.

For ARC, list labeled puzzle JSONs under `tasks.arc.problem_selection.files`
or pass `--problem-file` once per puzzle. Both modes require an exact match
for every test grid. ARC-AGI extracts features by contrasting mean
activations of visible grid roles. The activation pass contains only the
retained demonstration pairs.
The writer uses those labeled instructions to construct programs in generation
0, using the normal mutation-plus-crossover proposal budget. Once programs
survive, the writer can mutate them and the GA can recombine them.

ARC activation steering defaults to panel scope. It pools the grid-role
contrasts across the configured search puzzles once and saves one instruction
bank. For each puzzle used for fitness, the last demonstration output is excluded
from those instructions and the solver prompt. The GA ranks programs by the
mean per-token log probability of that answer, relative to unsteered Qwen.
List separate test puzzles in
`tasks.arc.problem_selection.evaluation_files` to run
the frozen winner and an unsteered baseline after the search. Test outputs
may be omitted from those evaluation files.
ARC reserves `tasks.arc.solver_generation.tokens_per_test_grid` output
tokens for each expected test grid, with `tokens` as the minimum per reply.
The budget uses the number of test inputs and works with unlabeled puzzles.

Use `--arc-scope puzzle` to evolve a program per task with the last
demonstration held out. Feature extraction sees only the retained
demonstrations. The search prompt adds the held-out input and includes
dimensions for visible grids. Fitness is the gain over unsteered Qwen in
mean log probability per token of the correct held-out grid. After search,
the runner saves predictions from the selected program and from unsteered
Qwen before scoring the original test outputs by exact match.

```sh
telepathy/run.sh steering --task arc --print-config
telepathy/run.sh steering --task arc --baseline-only --problem-file puzzle.json
telepathy/run.sh steering --task arc --arc-scope puzzle --problem-file puzzle.json
```

Set `tasks.arc.problem_selection.mode: grid_programs` to search for a grid
transformation. Base Qwen proposes sequences of grid operations. The runner
executes each candidate on every demonstration and ranks it by mean cell
accuracy, with zero credit for a shape mismatch and a preference for shorter
programs on ties. It applies the selected program to the test inputs after
search. The runner saves those grids and a direct Qwen prediction before
checking exact matches on labeled tests. Test entries may omit `output` for
inference on unlabeled puzzles.

```sh
telepathy/run.sh steering --task arc --arc-mode grid_programs --problem-file puzzle.json --out runs/arc-grid
```

Replay the saved program on the test inputs with the CPU runner. The result
lists the operations, the output grid for each test input, and any execution
error in test-input order.

```sh
python -m telepathy.tasks.arc.grid_search puzzle.json --artifact runs/arc-grid/predictions-generation-6.json
```

Curiosity uses `state_novelty_weight` while a problem is unsolved and
`reasoning_diversity_weight` after it has a passing result. For ARC the
state is the predicted grids, and the reasoning route is the solver's
short transformation rule. Only exact grid matches can earn a reasoning
bonus. The rule is normalized and deduplicated as text. The evaluator
checks the grids; it does not execute the rule.

## Lean

Set `TELEPATHY_LEAN_ROOT` to a Lean checkout with Mathlib. A statement file
contains one theorem ending in `:= by`. Pass `--statement-file` once per
theorem.

```sh
telepathy/run.sh steering --task lean --statement-file examples/steering/workbook_49349.lean
```

Separate Lean output directories share `runs/theorem-cache` by default. A matching
theorem and evaluator reuse the exact feature table, unsteered proof, and
evaluated programs. Generation zero then shows the imported population, and
later generations continue from it. Point multiple launches at the same
`--cache-dir` to keep using the shared cache. Reopening a completed run with
its original settings also imports its feature table and programs.

With several theorem files, one GPU worker batches model calls while Lean
checks completed batches on CPU workers. Use `--verify-workers 0` for serial
checking. `--record-tokens` records token IDs for comparing the two schedules.
For the original unquantized Qwen3-8B weights, pass `--model Qwen/Qwen3-8B`
and `--require-bf16`.
The CUDA deployment used `mlx[cuda12]==0.32.5` and `mlx-lm==0.32.2` with
NumPy and PyYAML.

The dashboard shows aggregate fitness by generation across the theorem panel.
The trace records individual proposals and Lean feedback. Use
`python3 -m telepathy.eval.evolution_dashboard --demo --port 0` for an
illustrative trace. For details, see the [search and trace guide](docs/funsearch-handoff.md).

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
