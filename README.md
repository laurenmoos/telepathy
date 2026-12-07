# Telepathy

![Telepathy](banner.webp)

Telepathy evolves programs that steer a frozen Qwen model on ARC-AGI puzzles.
A second frozen Qwen role proposes, mutates, and merges steering programs.
The search ranks candidates on task feedback and retains the strongest programs.

## Install

The model runs on MLX. On a Mac, MLX uses the Apple GPU. On Linux, the `cuda`
extra installs the NVIDIA build of MLX.

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'          # Mac
.venv/bin/pip install -e '.[cuda,dev]'     # Linux with an NVIDIA GPU
.venv/bin/python -c "import mlx.core as mx; print(mx.default_device())"   # expect Device(gpu, 0)
```

## Run locally

`telepathy/run.sh` uses `.venv/bin/python` when it exists. Set `TELEPATHY_PYTHON`
to use another Python. The default model is the cached Qwen3-8B 4-bit model.

```sh
telepathy/run.sh arc --print-config
telepathy/run.sh arc --problem-file puzzle.json --profile
python3 -m telepathy.eval.evolution_dashboard runs/evolution-arc/evolution.json
.venv/bin/pytest                            # the Lean tests skip without lake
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

ARC fitness is a minimum description length score. It is the gain in target
log probability over the whole grid, in nats, minus a cost for each `read`,
`write`, or function call in the program. Each costs ln of the bank size, the
nats needed to name one instruction. A function body pays for its reads and
writes once, divided by 1 plus the number of other demos the function helps.
An instruction that raises the target by less than its cost lowers the score.
Selection still ranks exact grids and cell accuracy first. `tasks.arc.parsimony`
sets the measure (`instructions` or `none`) and turns the reuse discount on or
off. Later we may try other size measures, such as cyclomatic complexity or an
estimate of Kolmogorov complexity.

`tasks.arc.annotation` names instructions and functions by what they were seen to
do, with no extra model calls. An effect is one output cell: row, column, input
color, and the color written. Least general generalization (anti-unification)
merges effects into the most general claims that no observed cell contradicts,
such as "(row *, col *, input 3) → 4".

`tasks.arc.regret` is the backward pass. After each breeding round, the best
program's wrong cells become needs, generalized the same way against the target.
Regret proposes the best program plus an instruction or function whose named
effect matches a need. If nothing matches, `derive: fit` fits a direction for the
need under up to 16 programs from the stage's population, each running in the same
pass (`telepathy/instructions/fit.py`). Gradient steps turn the direction so that,
added only at the need's own cells, it raises the needed output there and holds
that output's chance on the other cells. The child writes it with one cell-bound
write per needed cell, so it depends on no input-color rule. Each need is fitted once per stage, and
the result is saved beside the direction table. `derive: write_color` uses a seeded
"write c" direction: the mean state just before the model writes c in the visible
demos, minus the mean before other digits, read from the seeding passes
(`instruction_extraction.write_directions`). `derive: target_color` instead averages
the extraction contrasts of demo cells with the needed output color. Neither makes
a model call.
Regret's proposals replace mutations, so a round makes the same number of
evaluations. Code for both is in `telepathy/tasks/arc/regret.py`.

`tasks.arc.introspection.writer` lists the views the writer model sees for each
shortlisted program. Code computes every view, and the prompt shows what each one
means. Remove a view to test whether it helps. `introspection.trace` lists extra
fields to record per program, such as `activation_coverage`.

```sh
telepathy/run.sh arc --print-config
telepathy/run.sh arc --problem-file puzzle.json
```

## Composing functions

A steering program is built from functions. A function holds several writes and takes
parameters. A parameter can be of any type. The four types are a condition (True or False for
every token), a number, per-token amounts, and a flag. The type is read from what a call
passes, so a function does not declare it.

A function made from a learned program starts with two parameters. `where` is a condition:
the function's writes land only where it is True. `strength` is a number that scales every
write. The program that calls the function chooses both.

### Addresses are written once

An address is a layer plus a token. During an ARC reply, the token before each output cell is
the address for that cell. With `tasks.arc.fitness_scoring.write_once: true` (the default), a
program may make at most one active write to an address. A write is active where its amount
is not zero.

These two writes collide, because both are active at every output cell at layer 12:

```python
write('demo_1_color_3_to_4@12', 1.0)
write('demo_2_color_8_to_9@12', 1.0)
```

These two do not, because no cell has input color 3 and input color 8 at once:

```python
write('demo_1_color_3_to_4@12', [1.0 if color == 3 else 0 for color in input_color])
write('demo_2_color_8_to_9@12', [1.0 if color == 8 else 0 for color in input_color])
```

When every condition in a program is built from `input_color` and constants, the collision is
found before any forward pass (`overlapping_writes` in
[vector.py](telepathy/programs/vector.py)), and the child is dropped without running Qwen. A
condition built from `read(...)` is only known during the pass, so the runtime check covers it.

### What to write and where to write it

The instruction bank holds two kinds of directions.

- A cell direction such as `demo_1_cell_1_2@12` is bound to one output cell. It can only be
  written at that cell.
- A color direction such as `demo_1_color_3_to_4@12` is the mean over every cell of demo 1
  where input color 3 became output color 4. It is not bound to a cell. The program says where
  it goes with a condition. Set `tasks.arc.instruction_extraction.color_directions: false` to
  leave these out.

### A function with several writes

Isolated learning on demo 1 of puzzle `0d3d703e` (3 becomes 4, 1 becomes 5, 2 becomes 6) starts
from this seed. Each write has its own address, because each is active on a different input
color:

```python
write('demo_1_color_3_to_4@12', [1.0 if color == 3 else 0 for color in input_color])
write('demo_1_color_1_to_5@12', [1.0 if color == 1 else 0 for color in input_color])
write('demo_1_color_2_to_6@12', [1.0 if color == 2 else 0 for color in input_color])
```

Before migration, each learned program becomes a function. The writes are kept. Every one is
limited by the same `where` condition and scaled by the same `strength`. The first call uses
`everywhere`, which is True at every token, and a strength of 1.0, so the function behaves
exactly like the program it came from:

```python
def fn_7f50481aeba3(where, strength):
    write('demo_1_color_3_to_4@12', [strength * (1.0 if color == 3 else 0) if here else 0 for color, here in zip(input_color, where)])
    write('demo_1_color_1_to_5@12', [strength * (1.0 if color == 1 else 0) if here else 0 for color, here in zip(input_color, where)])
    write('demo_1_color_2_to_6@12', [strength * (1.0 if color == 2 else 0) if here else 0 for color, here in zip(input_color, where)])
fn_7f50481aeba3(everywhere, 1.0)
```

Demo 2 (2 becomes 6, 3 becomes 4, 8 becomes 9) gives a second function:

```python
def fn_b6d69f4dd59b(where, strength):
    write('demo_2_color_2_to_6@12', [strength * (1.0 if color == 2 else 0) if here else 0 for color, here in zip(input_color, where)])
    write('demo_2_color_3_to_4@12', [strength * (1.0 if color == 3 else 0) if here else 0 for color, here in zip(input_color, where)])
    write('demo_2_color_8_to_9@12', [strength * (1.0 if color == 8 else 0) if here else 0 for color, here in zip(input_color, where)])
fn_b6d69f4dd59b(everywhere, 1.0)
```

### Recombining two functions

Calling both functions with `everywhere` collides: both write the cells with input color 2 and
the cells with input color 3. Crossover gives the two calls conditions that cannot both hold.
Here demo 2's function owns the cells with input color 8 and demo 1's function owns the rest:

```python
fn_7f50481aeba3([color != 8 for color in input_color], 1.0)
fn_b6d69f4dd59b([color == 8 for color in input_color], 1.0)
```

The function bodies and names are unchanged, so the cached functions and their notes still
apply. A later crossover adds to a call's condition. The call above, limited again to cells
that do not have input color 2, becomes:

```python
fn_7f50481aeba3([color != 8 and color != 2 for color in input_color], 1.0)
```

Mutation changes one thing: one argument of one call, or one write inside one function.
Moving demo 2's function from `everywhere` to the color-8 cells is one mutation:

```python
fn_b6d69f4dd59b([color == 8 for color in input_color], 1.0)
```

Halving its strength is another. Changing an argument leaves the function itself alone, so
its name, its cache entry and its notes carry over:

```python
fn_b6d69f4dd59b([color == 8 for color in input_color], 0.5)
```

A condition can also come from the model's activations. The two calls below split the tokens
by the sign of one read, so they cannot collide whatever the read turns out to be:

```python
fn_7f50481aeba3([value > 0 for value in read('demo_1_cell_1_1@6')], 1.0)
fn_b6d69f4dd59b([value <= 0 for value in read('demo_1_cell_1_1@6')], 1.0)
```

### Parameters of any type

The operators find a parameter by the type of what the call passes for it. The name and the
position do not matter. This function was written with a number first, per-token amounts
second and a condition last:

```python
def fn_1495877e8496(gain, signal, cells):
    write('demo_1_color_3_to_4@12', [gain * amount if here else 0 for amount, here in zip(signal, cells)])
fn_1495877e8496(2.0, read('demo_1_cell_1_1@6'), everywhere)
```

`mutate_conditions` changes `cells`, `mutate_numbers` scales `gain`, and a crossover puts its
condition on `cells`. A function with no condition parameter can still be stacked with
others. It is left out of the condition operators.

What a parameter is for is recorded as a note. Any mutation or crossover reply from Qwen may
carry one, naming the function and optionally one parameter. The prompt asks for a note only
when the results make Qwen confident about what the function or parameter does. Notes are
kept with the function in the cache, up to four per function, and shown to Qwen the next time
that function is on the shortlist:

```json
{"parent": "p2", "index": 1, "replacement": "fn_b6d69f4dd59b([color == 8 for color in input_color], 0.5)",
 "note": {"function": "fn_b6d69f4dd59b", "parameter": "strength", "text": "Half strength was enough on demo 3"}}
```

### What Qwen is asked

Each held-out round builds a numbered list of conditions from the input colors in the puzzle,
plus two read conditions from the earliest layer:

```text
0: the input cell has color 1  [color == 1 for color in input_color]
1: the input cell does not have color 1  [color != 1 for color in input_color]
...
6: the input cell has color 8  [color == 8 for color in input_color]
7: the input cell does not have color 8  [color != 8 for color in input_color]
```

Qwen sees each parent's numbered calls, the type each call passes for each parameter, its
results on the visible demos, and this list. It replies with numbers. For a crossover it names two parents and gives each call a condition:

```json
{"parents": ["p1", "p2"], "calls": [["p1", 0, 7], ["p2", 0, 6]]}
```

For a mutation it names one parent, the statement number of a call, and the new condition:

```json
{"parent": "p2", "index": 1, "condition": 6}
```

The runner turns those numbers into the calls shown above, so the syntax always compiles. A
reply whose calls would collide is recorded as an invalid proposal. Qwen may still replace one
statement directly with `"replacement"`: a call with different arguments, or a function body.
The deterministic operators in [function_search.py](telepathy/tasks/arc/function_search.py)
draw from the same list. `mutate_conditions` moves one call to another condition,
`mutate_numbers` scales one number argument, and `cross_conditions` pairs a call from each
parent with a condition and its opposite.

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
its layer. `everywhere` is True at every token and `in_reply` is True on reply
tokens. On ARC, `input_color` is the input color at the output cell about to be
written. By default, Lean identifies goal, binder, and subexpression spans.
The extractor selects up to `max_spans` per theorem and uses that same set at
every configured layer. One frozen Qwen prompt pass captures their activations,
and the extractor contrasts each span with the rest of the statement. The saved labels describe
those source spans. Runs with matching theorem, prover and extraction settings
share the resulting feature table even if their proof token budgets differ.
`instruction_extraction.implementation: theorem_pca` selects the historical
extractor for older run configurations.
