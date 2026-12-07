# Telepathy

![Telepathy](banner.webp)

Telepathy solves ARC-AGI puzzles with small programs that steer a frozen Qwen3-8B.
It never trains the model. A program adds directions to the model's residual stream
while the model writes the output grid. A genetic loop finds the programs.

## Why

A small model often knows enough to solve a puzzle and still takes the wrong route.
Fine-tuning changes the model for every puzzle at once and leaves nothing to inspect.
A steering program changes one forward pass, and it stays behind as code that you can
read, edit, and try on another puzzle. ARC (Chollet, 2019) suits this well: each puzzle
gives a few demos, a grid is either exact or not, and the test grid is hidden.

Each part of the design comes from an established method.

- **Activation steering.** Adding a direction to the residual stream changes what
  the model writes (Turner et al., 2023, "Activation Addition"; Zou et al., 2023,
  "Representation Engineering"). Telepathy makes those directions the instructions of
  a small language, so a program can combine them with conditions and reads.
- **Language models inside evolutionary search.** A model proposes programs, and
  code checks and scores them (Romera-Paredes et al., 2024, FunSearch). Here the
  model that proposes is the same frozen model that is steered.
- **Minimum description length.** The best explanation is the one that costs the
  fewest bits to state (Rissanen, 1978). Each instruction costs the nats it takes to
  name it, so it has to pay for itself in likelihood.
- **Fitness sharing.** Programs that land on the same answer split their credit, so
  the population keeps several answers alive (Goldberg and Richardson, 1987). This
  replaces separate explore and exploit phases.
- **Anti-unification.** The least general generalization of two examples keeps
  what they share and frees the rest (Plotkin, 1970). It turns cell-level effects
  into rules such as "(row *, col *, input 3) → 4".
- **Compositional steering.** Steering vectors do not always add up: two directions
  that each work alone can break each other when both are active (van der Weij et al.,
  2024, "Extending Activation Steering to Broad Skills and Multiple Behaviours").
  Regret makes composition explicit. It always adds to the best program instead of
  replacing it. When it fits a new direction, the fit runs with the existing programs
  active in the same forward pass. The fit raises the needed output at the wrong cells
  and holds every other cell where each program alone put it. So a new direction is
  fit to compose with the programs it joins.
- **Library learning.** Programs that work become functions that later searches can
  call (Ellis et al., 2021, DreamCoder).
- **Cross-validation.** The search runs in leave-one-out folds over the visible demos,
  and one demo stays held out for practice before the real test.

## Steering programs

A program reads and writes named directions. `read(name)` returns how strongly a
direction is present at each token. `write(name, amount)` adds a direction at its
layer. The amount is a number or one value per token, so ordinary Python decides
where a write lands.

```python
signal = read('demo_1_cell_1_1@6')
write('demo_1_cell_1_2@12', [1.5 if value > 0 else 0 for value in signal])
```

Each direction is one instruction in a fixed bank. Init extracts the bank from
contrasts in the visible demos. A direction stands for one output cell or for one
change that the demos show. An address is one layer at one token,
and a program makes at most one active write to an address.

## The genetic loop

**Init.** One unsteered pass over the visible demos extracts the instruction bank.
The unsteered model also answers each demo once. Those answers are the baselines.

**A run** is one search on one demo. It starts with the bank and a library of
functions from earlier runs. The first generation tries each instruction
at each starting strength and calls each library function once, so each one gets a
label. A label says what the
instruction did, not what the model thinks it means.

**Each later generation** breeds, evaluates, scores, and keeps survivors. Four
operators breed children, and each has its own budget.

| Operator | Children | What it does |
|---|---|---|
| Probe | 2 | Adds the least-known instruction to the best program and labels it by the cells that changed. It ignores the target. |
| Regret | 2 | Finds the cells the best program gets wrong and adds an instruction whose label fixes them. If none does, it fits a new direction by gradient steps at those cells. |
| Mutation | 3 | Changes one thing: one instruction, one argument of one call, or one write inside one function. |
| Crossover | 5 | Joins the best program with a second parent. Every fourth generation, the writer model proposes one of the five. |

Every child runs on the run's own demo. A child that gains there also runs on the
other visible demos. Then one fitness, in nats, scores it:

```
fitness = gain on own demo
          + gain on each other folded demo
          − ln(bank size) × instructions
          − ln(programs in this run that predicted the same grid)
```

A gain is the rise in the log probability of the right grid over the unsteered model.
The third term is the description length. The fourth is fitness sharing. The 10
programs with the highest fitness survive.

**A run stops** after 10 generations, after 3 generations that gain less than
0.5 nats, or when one program is exact on every demo it can see. Its survivors then
become library functions with `where` and `strength` parameters.

**Across runs.** The last visible demo is held out. The search runs on the others in
leave-one-out folds, and each run passes its library to the next run in its fold.
With four demos, that gives five distinct runs.

**Eval stage.** The eval stage never searches. It takes the 10 functions that did
best on demos they were not built on. It runs each once on the held-out demo and keeps
the best. That winner runs once on the real test.

## Functions

Functions call functions. Crossover gives two calls conditions that cannot both hold,
so their writes never meet:

```python
fn_7f50481aeba3([value > 0 for value in read('demo_1_cell_1_1@6')], 1.0)
fn_b6d69f4dd59b([value <= 0 for value in read('demo_1_cell_1_1@6')], 1.0)
```

The writer model never sees a function body. It sees the name, the parameters, the
labels, and the gain on each demo, so a small model keeps a small context. The
compiler resolves each name, expands nested calls, and checks the whole program.


