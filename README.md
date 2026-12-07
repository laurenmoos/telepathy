# Telepathy

![Telepathy](banner.webp)

Telepathy solves ARC-AGI puzzles with small programs that steer a frozen Qwen3-8B.
It never trains the model. A program adds directions to the model's residual stream
while the model writes the output grid. An evolutionary search finds the programs.
A second role of the same frozen model helps write them.

## The ideas

**Steering is an instruction set.** A program reads and writes named directions.
`read(name)` returns how strongly a direction is present at each token.
`write(name, amount)` adds a direction at its layer. Each direction is one
instruction in a fixed bank, extracted from contrasts in the demos: one output cell,
one color change such as "3 became 4", or "write color c". So a program is code
you can read, diff, and run again.

```python
write('demo_1_color_3_to_4@12', [1.0 if color == 3 else 0 for color in input_color])
write('demo_1_color_1_to_5@12', [1.0 if color == 1 else 0 for color in input_color])
```

**An instruction is known by what it does.** Nothing asks the model what a direction
means. Probe adds an instruction to a program and records which cells changed.
Regret finds the cells that are still wrong and adds an instruction whose record
says it fixes them. When no instruction matches, regret fits a new direction by
gradient steps, at the needed cells only. Least general generalization merges cell
effects into rules such as "(row *, col *, input 3) → 4".

**One fitness, in nats.**

```
fitness = gain on own demo
          + gain on each other folded demo
          − ln(bank size) × instructions
          − ln(programs in this run that predicted the same grid)
```

A gain is the rise in the log probability of the right grid over the unsteered model.
An instruction costs the nats it takes to name it from the bank. So it must raise the
right answer by more than it costs. A program also earns its gain on demos it was not
built on. The last term is fitness sharing: programs that predict the same grid split
the credit. There are no explore and exploit phases. Diversity is part of the score.

**Operators, not stages.** Every generation does the same four steps: breed,
evaluate, score, keep survivors. Each operator has its own budget: probe 2, regret 2,
mutation 3, crossover 5. The best 10 survive. A run stops after 10 generations, after
3 generations that gain less than 0.5 nats, or when one program is exact on every demo
it can see. The loop in `telepathy/search/` knows nothing about ARC.

**Functions call functions, and the writer sees only signatures.** When a run ends,
each survivor becomes a function with `where` and `strength` parameters. Later runs
call it. Crossover gives two calls conditions that cannot both hold:

```python
fn_7f50481aeba3([color != 8 for color in input_color], 1.0)
fn_b6d69f4dd59b([color == 8 for color in input_color], 1.0)
```

The writer model never sees a function body. It sees the name, the parameters, the
labels, and the gain on each demo, so a small model keeps a small context. The
compiler resolves each name, expands nested calls, and checks the whole program.

**An address is written once.** An address is one layer at one token. A program makes
at most one active write to an address. When the conditions come from input colors,
the check runs before the model does.

**The held-out demo is for practice, not for search.** The last demo is held out. The
search runs on the other demos in leave-one-out folds, and each fold passes its
library forward. The eval stage then takes the 10 functions that did best on demos
they were not built on. It runs each once on the held-out demo and keeps the best.
That winner runs once on the real test. The eval stage never searches, so it can only
reuse what the runs learned.

The [design note](docs/superpowers/specs/2026-12-06-generic-evolution-loop-design.md)
has the full design, and [config.yaml](telepathy/config.yaml) has every setting in
the same order: init, run, across runs, eval stage.

## Install

The model runs on MLX. On a Mac, MLX uses the Apple GPU. On Linux, the `cuda`
extra installs the NVIDIA build of MLX.

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'          # Mac
.venv/bin/pip install -e '.[cuda,dev]'     # Linux with an NVIDIA GPU
.venv/bin/python -c "import mlx.core as mx; print(mx.default_device())"   # expect Device(gpu, 0)
```

## Run

```sh
telepathy/run.sh arc --print-config
telepathy/run.sh arc --problem-file puzzle.json
python3 -m telepathy.eval.evolution_dashboard runs/evolution-arc/evolution.json
.venv/bin/python -m pytest                  # the Lean tests skip without lake
```

`--config` takes a YAML file with overrides under `tasks.arc` or `tasks.lean`.
ARC writes its trace and directions to the `--out` directory. Use a fresh output
directory when you change prompts or scoring settings.

## Lean

The same search also steers Lean proofs. Set `TELEPATHY_LEAN_ROOT` to a Lean
checkout with Mathlib, and pass `--statement-file` once per theorem.

```sh
telepathy/run.sh steering --task lean --statement-file examples/steering/workbook_49349.lean
```
