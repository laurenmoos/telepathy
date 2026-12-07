# Generic evolution loop

Status: built.

The search looks for a steering program: a short list of `write(...)` lines and function
calls that add directions to the frozen Qwen's internal state while it writes an output grid.

## Init

One unsteered pass over the folded demos extracts directions at the configured layers. Each
direction is one instruction. Some are bound to one output cell. Some are bound to one color
change. Some mean "write color c". Init saves them as the instruction bank. Init also runs
the unsteered model once on each demo. Those answers are the baselines.

## Run

A run is one search on one demo. The run sees the demo's input grid and its output grid. The
prompt holds that one input grid alone. A run starts with the instruction bank and a library
of functions. The library is empty for the first run of a fold.

Generation 0 is probe alone, with no budget limit. It tries every instruction of the run's
own demo at each starting strength, and all instructions of one layer together. It also
calls each library function once. This gives every instruction and function a label. A
generation after 0 starts only when no stop rule has fired.

Every later generation does four things.

1. **Breed.** Each operator has its own budget per generation.
   - **Probe** (unsupervised, 2 children). It picks the instructions and functions that are
     least known: never tried, tried at one strength only, or with labels that disagree. It
     adds one to the best program and runs it. It labels the instruction by the cells that
     changed from the parent's grid. It ignores the target. The label records the parent as
     its context. Probe labels stay in the run's record.
   - **Regret** (supervised, 2 children). It finds the best program's wrong cells. It adds
     an instruction or function whose label fixes those cells. If nothing matches, it fits a
     new direction by gradient steps. Probe labels the new direction in a later generation.
     Regret makes no child when the best program is already exact. A fitted direction stays
     inside the run that fits it. Its name carries the run key.
   - **Mutation** (3 children). It changes one thing: one instruction, one argument of one
     call, or one write inside one function.
   - **Crossover** (5 children). It joins two parents. When both parents call functions, it
     gives the calls conditions that cannot both hold. Every fourth generation, one of the
     five children comes from the writer model. It takes one of the five slots, even when its
     reply is invalid.
2. **Evaluate** every new child on the run's own demo.
3. **Score** every child with one fitness function, in nats:

   ```
   fitness = gain on own demo
             + gain on each other folded demo
             − ln(bank size) × instructions
             − ln(programs in this run that predicted the same grid)
   ```

   A gain is the rise in target log probability over the unsteered model. A child is scored
   on the other folded demos only if it gains on its own demo. Scoring on another demo uses
   the puzzle prompt, with the remaining folded demos as context. Fitness is the whole rank.
   The crowding term counts the survivors, the new children, and the unsteered grid.
4. **Keep survivors.** The 10 programs with the highest fitness survive. A program that is
   exact on its own demo always survives.

**Stopping.** A run stops after 10 generations that follow generation 0. It stops after 3
generations in a row where the best fitness rises by less than 0.5 nats. The best fitness
leaves out the crowding term. It stops at once when one survivor is exact on its own demo and
on every other folded demo. The count of flat generations starts after generation 0. The
`--generations` option overrides `run.stop.generations`.

When a run ends, its survivors become functions with `where` and `strength` parameters. They
join the library with their labels and their gain on each demo. A function carries every
fitted direction it reads or writes. A later run gets a fitted direction only through the
function that carries it. A survivor that fails to promote is skipped, and the run reports
it. A survivor that calls library functions keeps those calls, so a function can call
functions. The library records which functions each one is built from.

The writer model never sees a function body. For each library function it sees the name, the
parameters and their types, the labels, and the gain on each demo. A called function outside
the library shows as `name(param: kind) · not in library`. It refers to a function by name
only. The compiler resolves each name to its body, expands nested calls, and checks the
whole expanded program: write-once, footprints, and the instruction count.

## Across runs

The last demo is held out from everything below. The other demos are folded. Each fold
leaves one folded demo without a run. The runs of a fold go in demo order, and each run
starts with the library that the earlier runs of the fold kept. With four demos:

| Fold | Runs on | Demo with no run | Held out |
|---|---|---|---|
| A | 1, then 2 | 3 | 4 |
| B | 1, then 3 | 2 | 4 |
| C | 2, then 3 | 1 | 4 |

A run that has the same demo and the same library in two folds is done once. The table
above has five distinct runs.

With three demos, two are folded, and each fold is one run. With two demos, there is one
run on demo 1 and no fold.

## Eval stage

The eval stage runs on an input whose output grid it never sees. It has no target. It
cannot compute fitness, and it cannot run regret or probe. It reuses what the runs left
behind.

1. **Practice on the held-out demo.** All functions from all folds go into one pool. The 10
   with the highest mean gain on folded demos other than their own are the finalists. A
   function with no such gain ranks last. Ties go by name. Each
   finalist runs once on the held-out input, with the folded demos as context. Then the
   held-out output scores them: exact grid first, then cell accuracy, then that mean gain. The best finalist is the winner. Nothing from the held-out demo goes back
   into a run.
2. **Real test.** The winner runs once, unchanged, on the real test input, with all demos as
   context. The real test output is used only for the final score.

The run manifest has `curriculum_version` 9, so the program refuses older run directories.

---

# For the builder

This half records the design as written before the build. "Today" here means the code before the build.

## Why

Today the ARC search has special stages and special rounds. Generation 0 seeds. Rounds 1–2
explore and later rounds exploit. Regret takes slots from mutation. A held-out stage has its
own breeding code and sees the held-out output in every generation. We want one loop with
named operators, a fitness that rewards transfer between demos, and a held-out demo that the
search does not fit.

## Goals

- One generation loop that every run uses. ARC supplies the problem, the operators, and the
  scoring.
- Probe, regret, mutation and crossover are separate operators with separate budgets.
- Fitness is one number and is the whole rank.
- The held-out demo's output reaches the search in one place only: scoring the finalists.
- `telepathy/config.yaml`, `README.md`, `telepathy/tasks/arc/adapter.py` and this note
  describe the same parts in the same order with the same names: init, run (breed,
  evaluate, score, keep survivors, stop), across runs, eval stage.

## Non-goals

- No change to what the Lean task does. Shared code may move, but Lean results stay the same.
- No second pass over the folds.
- No search at eval time.

## Anti-goals

- The held-out output or the real test output reaches fitness, regret, probe labels, or the
  choice of finalists.
- An old trace or cache is reused under the new measure. The curriculum version in
  `run_manifest` and the cache scope must change, so old run directories are refused.

## Approaches

1. **Same outline, today's code.** Rename and regroup only. Rejected: the four files would
   describe a design the code does not run.
2. **Rotate every demo as the hidden demo.** Rejected: no demo stays out of the search, so
   there is no honest practice round.
3. **One held-out demo, the others folded, transfer inside fitness.** Chosen. The folded
   demos give the pressure toward general patterns. The held-out demo stays clean.

## Decided in discussion

- The names: init, run, probe, across runs, eval stage.
- Generation 0 is an operator like regret, but unsupervised.
- Regret has its own budget.
- Diversity is part of fitness, by fitness sharing on the predicted grid
  (Goldberg and Richardson, 1987).
- Fitness rewards gain on other demos, with each other demo weighted like the own demo.
- One demo is held out. The other demos are folded.
- Stopping: patience 3, minimum gain 0.5 nats, limit 10 generations.
- Functions can call functions. The writer model sees a short description of each function,
  not its body, so its context stays small. The compiler resolves names and expands calls.

## Calls I made (not discussed)

- Budgets: probe 2, regret 2, mutation 3, crossover 5. That is 12 children per generation.
  Today it is 8.
- Generation 0 keeps today's seed set (`initial_cell_programs`) and adds one call per library
  function.
- A child gets a transfer score only if it gains on its own demo.
- A program that is exact on its own demo always survives.
- The run prompt is one input grid alone. Transfer scoring and the eval stage use the puzzle
  prompt with the other demos as context. This is what today's learn and migrate steps do.
- The eval stage takes 10 finalists.
- The crowding term counts the current survivors plus the new children, and it is computed
  again each generation. The unsteered grid counts as one program. A child that fails to
  write a grid pays no crowding cost; it already ranks low. The stop rule reads best fitness
  without the crowding term, so the watched number cannot fall by itself.
- Lean stays on today's `generation_work`. The new loop is written for ARC, with its
  operators passed in. Lean can move to it later as separate work.
- Directions fitted by regret stay inside the run that fits them, and their names carry the
  run key. They travel only through the library: a library function carries every fitted
  direction it reads or writes. Probe labels stay in the run's record. A function's labels
  come from its full pass on the other folded demos when its run ends. A run with an empty
  library sees only the init bank. So a run depends only on its demo and its library, and that
  pair is the run's cache key. (changed in build)
- Per generation, transfer scoring uses the target log probability only: one forward pass per
  other demo. "Exact on another demo" is read from the same pass: every target token is the
  most likely token. Full generations on the other demos happen once, when a run ends, for its
  survivors. Those grids give the library its per-demo results, the function labels, and the
  writer model's view.
- The writer model keeps today's rate: one proposal every fourth generation, only in a run
  that has a library. The proposal takes one crossover slot. (changed in build)
- The writer sees no function body at all. A called function outside the library shows as
  `name(param: kind) · not in library`. (changed in build)
- A survivor that fails to promote is skipped and reported. (changed in build)
- A finalist ranks by its mean gain on the folded demos other than its own. (changed in build)
- `--generations` overrides `run.stop.generations`. (changed in build)
- Config shape, under `tasks.arc`:

  ```yaml
  init:        {layers, max_cells_per_demo, color_directions, write_directions}
  run:
    breed:
      probe:     {budget: 2, strengths: [0.5, 1.0, 2.0, -1.0]}
      regret:    {budget: 2, search: [instructions, functions], derive: fit, fit: {...}}
      mutation:  {budget: 3}
      crossover: {budget: 5, conditional: 3, writer_interval: 4}
    score:       {transfer: true, transfer_needs_own_gain: true, parsimony: {...}, crowding: same_grid}
    survivors:   {population: 10}
    stop:        {generations: 10, patience: 3, min_gain: 0.5}
  across_runs:   {held_out: last, folds: leave_one_out}
  eval:          {finalists: 10}
  ```

## Where today's code is

- Stage order: `telepathy/tasks/arc/curriculum.py`.
- Per-generation step, stages, migration, winner choice:
  `telepathy/tasks/arc/curriculum_utils.py` (`PuzzleStages.advance`, `learn_patterns`,
  `migrate_patterns`, `evolve_held_out`, `choose_across_demos`).
- Shared generation code, fitness and rank: `telepathy/finetune/evolution.py`
  (`generation_work`, `individual`, `rank`, `survivors`).
- Regret and labels: `telepathy/tasks/arc/regret.py`.
- Function breeding: `telepathy/tasks/arc/function_search.py`.
- Config loading: `telepathy/finetune/evolution_config.py`.

## Left to the builder

- How the generic loop takes its operators, and where the shared code lives.
- How probe measures "least known".
- How the instruction count charges a nested call. The intent: a call costs one instruction
  at the call site, and a body is paid once, with today's reuse discount.
- How the compiler reports a cycle or a missing name. Either one makes the child invalid.
- The cache key for a run, so equal runs in two folds are done once.
- The order of the work. The four-file alignment comes last, after the code runs.
