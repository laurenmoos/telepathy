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
adapter's defaults. ARC runs one search per demo, then an eval stage.
Lean supplies its theorem verifier, data preparation, and LoRA training.
`python -m telepathy` and `telepathy/run.sh` use the same command entry point.

Lean's program cache reuses activation directions, unsteered baselines,
and evaluated steering programs across runs with matching problem inputs and
evaluator settings. Imported programs can seed Lean's generation zero.
Lean uses `runs/theorem-cache` by default. Use `--cache-dir` to set the location.

ARC has no shared cache. It ignores `--cache-dir`.
ARC writes everything to its output directory, which `--out` sets.
The trace is `evolution.json` in that directory.
`staged_arc` in the trace holds each puzzle's state.
The state holds the unsteered baselines, the fit outcomes, each run's stop reason and each run's library.
Each run's record, with its programs and generations, is in the trace's `problems` list.
The instruction bank read from the visible demos is `<puzzle>-visible-directions.npz`, beside the trace.
The directions fitted in one run are in `<puzzle>-fitted-run-<run>.npz`, also beside the trace.
`<run>` is the run key, such as `1-2`.

## ARC

Run the ARC search with `python -m telepathy arc --problem-file puzzle.json`.
The task adapter in `telepathy/tasks/arc/adapter.py` loads the puzzle and starts the curriculum.
`telepathy/tasks/arc/curriculum.py` holds the sequence.
`telepathy/search/loop.py` holds the generation loop, and `telepathy/search/fitness.py` holds the fitness.
Neither of those two files knows about ARC.

List labeled puzzle JSONs in `tasks.arc.problem_selection.files`, or pass `--problem-file` once per puzzle.
ARC extracts directions only from the visible demos.
The search sees the held-out output only when the eval stage scores the finalists.
It sees the real test output only for the final score.
The config, this README, the adapter docstring and the
[design note](docs/superpowers/specs/2026-12-06-generic-evolution-loop-design.md) use the same outline.
The outline is init, run, across runs, and eval stage.
A run breeds with probe, regret, mutation and crossover.
Then it evaluates, scores, keeps survivors, and stops.

### Init

`tasks.arc.init` sets the first step. One unsteered pass over the folded demos extracts directions at `layers`.
Each direction is one instruction. A cell direction binds to one output cell.
A color direction binds to one color change, and it is on when `color_directions` is true.
A "write c" direction writes color c, and it is on when `write_directions` is true.
`max_cells_per_demo` limits the cell directions.
Init saves the directions as the instruction bank.
Init also runs the unsteered model once on each demo. Those answers are the baselines.

### Run

A run is one search on one demo. The run sees that demo's input grid and output grid.
Its prompt holds the one input grid alone.
A run starts with the instruction bank and a library of functions.
The library of the first run in a fold is empty.
The code is in `telepathy/search/loop.py` and `telepathy/tasks/arc/curriculum.py`.

Generation 0 is probe alone, with no budget limit.
It tries each instruction of the run's own demo at each strength in `tasks.arc.run.breed.probe.strengths`.
It tries all instructions of one layer together.
It calls each library function once.
Each try gives the instruction or function a label.

Every later generation breeds, evaluates, scores and keeps survivors.
Each operator has its own budget.
The operators run in this order, and `check_breed` in the adapter enforces the order.

**Breed: probe.** The config key is `tasks.arc.run.breed.probe` (budget 2).
Probe is unsupervised and ignores the target.
It picks the instructions and functions that are least known.
Those are never tried, tried at one strength only, or labeled in ways that disagree.
It adds one of them to the best program and runs it.
It labels the instruction by the cells that changed from the parent's grid.
The label records the parent as its context.
The code is `telepathy/tasks/arc/probe.py`.

With `tasks.arc.annotation`, a label names an instruction or function by what it did, and it makes no model call.
An effect is one output cell: row, column, input color, and the color written.
Least general generalization (anti-unification) merges effects into the most general claims
that no observed cell contradicts, such as "(row *, col *, input 3) → 4".

**Breed: regret.** The config key is `tasks.arc.run.breed.regret` (budget 2).
Regret looks at the target of the run's own demo.
The best program's wrong cells become needs, generalized the same way against the target.
Regret adds to the best program an instruction or function whose label matches a need.
`search` names where it looks: `instructions`, `functions`, or both.
Regret makes no child when the best program is already exact.

If nothing matches, `derive` decides what happens.
With `derive: fit`, regret fits a direction for the need.
The fit runs under up to `fit.programs` programs from the run, all in the same pass.
Gradient steps turn the direction so that it raises the needed output at the need's own cells.
The same steps hold the chance of the output at the other cells.
The child writes the direction with one cell-bound write per needed cell.
So the child depends on no input-color rule.
The code is `telepathy/instructions/fit.py`.
Each run fits each need once, and the result is saved beside the direction table.
Probe labels the new direction in a later generation.
With `derive: write_color`, regret uses a seeded "write c" direction (it needs `init.write_directions`).
With `derive: target_color`, regret averages the extraction contrasts of the demo cells with the needed color.
With `derive: none`, regret fits nothing.
Neither `write_color` nor `target_color` makes a model call.
The code is `telepathy/tasks/arc/regret.py`.

Fitted directions stay inside the run that fits them.
Their names carry the run key, so two runs never give one name to two vectors.
A later run gets a fitted direction only through a library function that carries it.

**Breed: mutation.** The config key is `tasks.arc.run.breed.mutation` (budget 3).
Mutation changes one thing in the best program: one instruction, one argument of one call, or one write inside one function.

**Breed: crossover.** The config key is `tasks.arc.run.breed.crossover` (budget 5).
Crossover joins the best program with a second parent.
When both parents call functions, it gives the calls conditions that cannot both hold.
At most `conditional` children add such conditions.
Every `writer_interval` generations, one crossover child comes from the writer model.
That happens only when the run has a library, and the child uses one of the five slots.
The code for mutation and crossover is `telepathy/tasks/arc/operators.py` and `telepathy/tasks/arc/function_search.py`.

The writer model never sees a function body.
For each library function it sees the name, the parameters and their kinds, the labels, and the gain on each demo.
A function called outside the library shows as `name(param: kind) · not in library`.
The compiler replaces each name with its body and checks the whole program.
`tasks.arc.introspection.writer` lists the other views the writer sees for each shortlisted program.
Code computes every view, and the prompt shows what each one means.
Remove a view to test whether it helps.
`introspection.trace` lists extra fields to record per program, such as `activation_coverage`.

**Evaluate.** The run scores every new child on its own demo, with the isolated prompt.
A child that gains on its own demo is also scored on each other folded demo.
That score is one forward pass with the remaining folded demos as context.
The code is `ArcRunner.evaluate_own` in `telepathy/tasks/arc/curriculum_utils.py`.

**Score.** `tasks.arc.run.score` sets one fitness, in nats.
The code is `telepathy/search/fitness.py`.

```
fitness = gain on own demo
          + gain on each other folded demo
          − ln(bank size) × instructions
          − ln(programs in this run that predicted the same grid)
```

A gain is the rise in target log probability over the unsteered model.
`transfer` and `transfer_needs_own_gain` turn the second term on and gate it.
`parsimony` sets the size term.
With `measure: instructions`, each `read`, `write` and function call costs ln of the bank size.
That cost is the nats needed to name one instruction.
A function body pays for its reads and writes once.
The cost is divided by 1 plus the number of other folded demos the function helps.
`reuse_discount` turns that division on or off.
An instruction that raises the target by less than its cost lowers the score.
With `measure: none`, the size term is zero.
Later we may try other size measures, such as cyclomatic complexity or an estimate of Kolmogorov complexity.
The crowding cost is the last term of the fitness.
It charges a program for each program in the run that predicted the same grid.
`crowding: same_grid` counts the current survivors, the new children and the unsteered grid.

**Keep survivors.** `tasks.arc.run.survivors.population` is 10.
The 10 programs with the highest fitness survive.
A program that is exact on its own demo always survives.

**Stopping.** `tasks.arc.run.stop` sets three rules.
A run stops after `generations` generations that follow generation 0.
The default is 10.
It stops after `patience` generations in a row where the best fitness rises by less than `min_gain` nats.
The best fitness leaves out the crowding term.
It stops at once when one survivor is exact on its own demo and on every other folded demo.
The `--generations` option overrides `run.stop.generations`.

`tasks.arc.run.write_once` bans two active writes to one address, as the next section describes.

When a run ends, each survivor becomes a function with `where` and `strength` parameters.
The run tests each function once in full on the other folded demos.
Those grids give the function its gain on each demo and its labels.
A function carries every fitted direction it reads or writes.
A survivor that calls library functions keeps those calls, so a function can call functions.
A survivor that fails to promote is skipped, and the run reports it.
The code is `telepathy/tasks/arc/library.py` and `promote_survivors` in `telepathy/tasks/arc/curriculum.py`.

### Across runs

`tasks.arc.across_runs` sets `held_out: last` and `folds: leave_one_out`.
The last demo is the held-out demo. The other demos are folded.
Each fold leaves one folded demo without a run.
The runs of a fold go in demo order, and each run starts with the library that the earlier runs of the fold kept.
A run with the same demo and the same library in two folds is done once.
With four demos, there are five distinct runs: on 1; on 2; 1 then 2; 1 then 3; and 2 then 3.
With three demos, two are folded and each fold is one run.
With two demos, there is one run on demo 1 and no fold.
The code is `telepathy/tasks/arc/folds.py`.

### Eval stage

`tasks.arc.eval.finalists` is 10.
The eval stage never searches and never computes fitness.
All functions from all runs go into one pool.
The finalists are the 10 functions with the highest mean gain on the folded demos other than the one they came from.
A function with no such gain ranks last.
Each finalist runs once on the held-out input, with the folded demos as context.
The held-out output then scores the finalists: exact grid first, then cell accuracy, then that mean gain.
The best finalist is the winner. Nothing from the held-out demo goes back into a run.
The winner then runs once, unchanged, on the real test input with all demos as context.
The real test output is used only for the final score.
Final success requires an exact match on every test grid.
The code is `telepathy/tasks/arc/eval_stage.py`.

The run manifest has `curriculum_version` 9.
So the program refuses older run directories.
Use a fresh output directory.

```sh
telepathy/run.sh arc --print-config
telepathy/run.sh arc --problem-file puzzle.json
```

## Composing functions

A steering program is built from functions. A function holds several writes and takes
parameters. A parameter can be of any type. The four types are a condition (True or False for
every token), a number, per-token amounts, and a flag. The type is read from what a call
passes, so a function does not declare it.

A function made from a survivor starts with two parameters. `where` is a condition:
the function's writes land only where it is True. `strength` is a number that scales every
write. The program that calls the function chooses both.

### Addresses are written once

An address is a layer plus a token. During an ARC reply, the token before each output cell is
the address for that cell. With `tasks.arc.run.write_once: true` (the default), a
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
  it goes with a condition. Set `tasks.arc.init.color_directions: false` to
  leave these out.

### A function with several writes

A run on demo 1 of puzzle `0d3d703e` (3 becomes 4, 1 becomes 5, 2 becomes 6) starts
from this seed. Each write has its own address, because each is active on a different input
color:

```python
write('demo_1_color_3_to_4@12', [1.0 if color == 3 else 0 for color in input_color])
write('demo_1_color_1_to_5@12', [1.0 if color == 1 else 0 for color in input_color])
write('demo_1_color_2_to_6@12', [1.0 if color == 2 else 0 for color in input_color])
```

When a run ends, each survivor becomes a function. The writes are kept. Every one is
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

Each writer proposal builds a numbered list of conditions from the input colors in the puzzle,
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
