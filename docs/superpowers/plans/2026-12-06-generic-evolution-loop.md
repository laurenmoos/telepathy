# Generic Evolution Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the ARC curriculum's special stages and rounds with one generation loop (probe, regret, mutation, crossover; one fitness; survivors; stop), run over folded demos with one held-out demo, and an eval stage that never sees an output before it scores.

**Architecture:** A task-agnostic loop in `telepathy/search/` takes a list of operators with budgets, an evaluate function, and a score function. ARC supplies the operators, the evaluation on the model, the library of functions, the fold layout, and the eval stage in `telepathy/tasks/arc/`. Programs are stored linked (every function they call is defined in their own source), so the compiler, the vector batch, and the caches keep working on one self-contained string. The writer model sees one-line descriptions of library functions, never bodies; the library links names to bodies.

**Tech Stack:** Python 3, MLX, NumPy, PyYAML, pytest. Run tests with `.venv/bin/python -m pytest` (plain `.venv/bin/pytest` cannot import `telepathy`).

**Spec:** `docs/superpowers/specs/2026-12-06-generic-evolution-loop-design.md`

## Global Constraints

- Lean keeps today's `generation_work` and must give the same results. Do not change Lean code paths.
- The last demo is held out. Its output is read only when the eval stage scores finalists.
- The real test output is read only for the final score.
- Budgets per generation: probe 2, regret 2, mutation 3, crossover 5. Generation 0 is probe alone, with no limit.
- Survivors: 10, by fitness. A program exact on its own demo always survives.
- Stop: generation 10 is the last; patience 3 generations; minimum gain 0.5 nats on best fitness without the crowding term; stop at once on a full solve.
- Fitness in nats: own gain + gain on each other folded demo − ln(bank size) × instructions − ln(programs in the counted set with the same grid).
- The eval stage takes 10 finalists.
- Writer model: one crossover child from it every fourth generation, only when the run has a library.
- `run_manifest` `curriculum_version` becomes 9, and the held-out cache scope `functions_version` becomes 4, so old run directories are refused.
- Names used everywhere (code, config, README, note): init, run, probe, regret, mutation, crossover, across runs, eval stage, library, fold, held-out demo.

## Review Focus

1. **A leak of the held-out output.** A reasonable person expects no run, transfer score, label, or finalist choice to depend on the held-out demo's output. Test in Task 8: `test_held_out_output_is_read_only_by_practice`.
2. **Puzzles with two or three demos.** Two demos give one run and no transfer; three demos give one-run folds. Both must finish. Test in Task 8: `test_two_and_three_demo_puzzles_finish`.
3. **Resume after a crash in the middle of a fold.** A rerun skips finished runs, continues the open run from its last saved generation, and repeats no run. Test in Task 8: `test_resume_skips_finished_runs_and_continues_the_open_one`.
4. **The writer names a function that is not in the library.** The child is an invalid proposal, not a crash. Test in Task 6: `test_writer_reply_with_unknown_function_is_invalid`.
5. **A generation where every child is invalid or writes no grid.** The generation is recorded, the flat count rises, and the run still stops. Test in Task 4: `test_generation_with_no_valid_child_still_counts_toward_stopping`.

---

### Task 1: Functions can call functions

**Files:**
- Modify: `telepathy/programs/vector.py` (`compile_program`, the `compile_statements` call branch)
- Modify: `telepathy/finetune/evolution.py` (`instruction_count`)
- Test: `tests/test_vector.py`, `tests/test_evolution.py`

**Interfaces:**
- Produces: `compile_program(code, table, calls=None)` accepts a call to a function defined in the same source from inside another function body. A call cycle raises `ValueError("steering functions cannot call themselves")`. Nesting deeper than 4 raises `ValueError("steering functions nest too deeply")`. `calls`, when given, collects top-level calls only, as today.
- Produces: `instruction_count(source, reuse=None)`: a call inside a body counts 1, inside that body's cost, so it is divided by the reuse discount like the body's reads and writes.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_vector.py
BANK = {"a@0": (0,), "b@0": (0,)}

def test_a_function_can_call_another_function():
    code = ("def fn_inner(where, strength):\n    write('a@0', [strength if here else 0 for here in where])\n"
            "def fn_outer(where, strength):\n    fn_inner(where, strength)\n    write('b@0', strength)\n"
            "fn_outer(everywhere, 1.0)")
    assert [op.name for op in compile_program(code, BANK)] == ["a@0", "b@0"]

def test_a_call_cycle_is_rejected():
    code = ("def fn_one(x):\n    fn_two(x)\n    write('a@0', x)\n"
            "def fn_two(x):\n    fn_one(x)\nfn_one(1.0)")
    with pytest.raises(ValueError, match="cannot call themselves"):
        compile_program(code, BANK)

# tests/test_evolution.py
def test_a_nested_call_costs_one_inside_the_body():
    from telepathy.finetune.evolution import instruction_count
    nested = ("def fn_inner(x):\n    write('a@6', x)\n"
              "def fn_outer(x):\n    fn_inner(x)\n    write('b@6', x)\nfn_outer(1.0)")
    assert instruction_count(nested) == 4          # inner body 1 + outer body 2 + top call 1
    assert instruction_count(nested, {"fn_outer": 1}) == 3
```

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/python -m pytest tests/test_vector.py tests/test_evolution.py -k "another_function or cycle or nested_call" -v`
Expected: FAIL. The first fails with "only feature assignments, write calls, and top-level steering function calls are supported".

- [ ] **Step 3: Allow nested calls in `compile_statements`; count body calls in `instruction_count`**

Drop the `top_level` condition on the call branch. Track a stack of active function names to find cycles and depth. A function called only by another function counts as used.

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass (110 before this task, plus 3 new).

- [ ] **Step 5: Commit**

```bash
git add telepathy/programs/vector.py telepathy/finetune/evolution.py tests/test_vector.py tests/test_evolution.py
git commit -m "Let steering functions call other functions"
```

---

### Task 2: The library

**Files:**
- Create: `telepathy/tasks/arc/library.py`
- Modify: `telepathy/tasks/arc/functions.py` (`promote_function` also gates top-level calls)
- Test: `tests/test_arc_library.py`

**Interfaces:**
- Consumes: Task 1 nested calls.
- Produces:

```python
@dataclass
class Function:
    name: str                     # fn_<12 hex>, from functions.version
    definition: str               # this function's own `def`, calls by name only
    parameters: list[tuple[str, str]]   # (name, kind) with kind from vector.kind
    calls: list[str]              # library functions this one calls
    learned_on: int               # 1-based demo
    labels: list[str]             # regret.describe(claim) strings, at most 4
    gains: dict[int, float]       # demo -> target log probability gain, nats
    exact: list[int]              # demos where the full grid was exact
    directions: dict              # fitted bank entries this function's writes need
    direction_labels: dict

class Library:
    functions: dict[str, Function]
    def add(self, function: Function) -> None
    def link(self, source: str) -> str
    def describe(self, name: str) -> str
    def bank(self, base: dict) -> dict
    def merged(self, other: "Library") -> "Library"
    def to_json(self) -> dict
    @classmethod
    def from_json(cls, data: dict) -> "Library"

def promote(source: str, library: Library, bank: dict, *, learned_on: int) -> Function
```

`link` removes any `def` already in `source`, then prepends every function that `source` calls, directly or through other functions, in dependency order. An unknown name raises `ValueError("unknown function fn_x")`. `promote` turns a linked survivor into a `Function`: it calls `promote_function`, strips the bodies of library functions back out, and records `calls`. `describe` gives one line with no body, as in the test.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_arc_library.py
from telepathy.programs.vector import compile_program
from telepathy.tasks.arc.library import Function, Library, promote

BANK = {"a@0": (0,), "b@0": (0,)}

def library_with_one():
    lib = Library({})
    fn = promote("write('a@0', 1.0)", lib, BANK, learned_on=1)
    fn.labels, fn.gains = ["(row *, col *, input 3) → 4 · 6 cells"], {1: 12.0, 2: 3.5}
    lib.add(fn)
    return lib, fn

def test_link_defines_every_called_function_once_and_compiles():
    lib, fn = library_with_one()
    outer = promote(f"{fn.name}(everywhere, 1.0)\nwrite('b@0', 1.0)", lib, BANK, learned_on=2)
    lib.add(outer)
    assert outer.calls == [fn.name]
    linked = lib.link(f"{outer.name}(everywhere, 0.5)")
    assert linked.count(f"def {fn.name}") == 1 and linked.index(f"def {fn.name}") < linked.index(f"def {outer.name}")
    assert [op.name for op in compile_program(linked, BANK)] == ["a@0", "b@0"]

def test_unknown_name_is_an_error():
    with pytest.raises(ValueError, match="unknown function fn_000000000000"):
        Library({}).link("fn_000000000000(everywhere, 1.0)")

def test_describe_shows_no_body():
    lib, fn = library_with_one()
    line = lib.describe(fn.name)
    assert line.startswith(f"{fn.name}(where: condition, strength: number)")
    assert "(row *, col *, input 3) → 4" in line and "demo 2 +3.5" in line
    assert "write(" not in line and "def " not in line

def test_library_round_trips_through_json():
    lib, _ = library_with_one()
    assert Library.from_json(lib.to_json()).to_json() == lib.to_json()
```

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/python -m pytest tests/test_arc_library.py -v`
Expected: FAIL with `ModuleNotFoundError: telepathy.tasks.arc.library`.

- [ ] **Step 3: Implement `library.py`, and gate top-level calls in `promote_function`**

A top-level call in the promoted program gets the new `where` conjoined into its condition argument (`functions.conjoin`, position from `functions.call_kinds` and `condition_position`) and its number argument multiplied by `strength`. A call with no condition parameter is wrapped only by strength.

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add telepathy/tasks/arc/library.py telepathy/tasks/arc/functions.py tests/test_arc_library.py
git commit -m "Add a library that links functions by name and describes them without bodies"
```

---

### Task 3: Fitness, survivors, and stopping

**Files:**
- Create: `telepathy/search/__init__.py`, `telepathy/search/fitness.py`
- Test: `tests/test_search_fitness.py`

**Interfaces:**
- Produces, all in `telepathy/search/fitness.py`. An entry is a dict with `source`, `error`, `result` (with `state` and `passed`), `own` (`{"gain": float, "exact": bool, "cells": float}`), `transfer` (`{demo: {"gain": float, "exact": bool}}`, or `None` when not scored), and `instructions` (float).

```python
def fitness_parts(entry: dict, *, crowd: int, bank_size: int) -> dict[str, float]
    # keys: own, transfer, size, crowding. An entry with an error gets {"error": -1e9}.
def watched(entry: dict) -> float          # fitness without the crowding part
def score_generation(entries: dict, keys: list, bank_size: int) -> None
    # counts grids over `keys`, writes entry["components"] and entry["fitness"] for each key
def keep(entries: dict, keys: list, population: int) -> list
def stop_reason(record: dict, *, generations: int, patience: int, min_gain: float) -> str | None
    # "solved" | "limit" | "flat" | None
```

`keys` passed to `score_generation` is the counted set: last generation's survivors plus this generation's children. A child with no grid (`result.state` empty) gets `crowd = 1`. `keep` puts every own-exact entry first, then the rest by fitness, and cuts at `population`, but never drops an own-exact entry. `stop_reason` reads `record["generations"][i]["best_watched"]`. "solved" means one survivor is own-exact and exact on every demo in its `transfer`, and `transfer` is not `None`. The flat count starts after generation 0.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_search_fitness.py
import math
from telepathy.search.fitness import fitness_parts, keep, score_generation, stop_reason, watched

def entry(state, gain, *, exact=False, transfer=None, instructions=1.0):
    return dict(source=state + str(gain), error=None, result={"state": state, "passed": exact},
                own={"gain": gain, "exact": exact, "cells": 1.0 if exact else 0.5},
                transfer=transfer, instructions=instructions)

def test_fitness_adds_transfer_and_charges_size_and_crowding():
    e = entry("g", 10.0, transfer={2: {"gain": 4.0, "exact": False}, 3: {"gain": -1.0, "exact": False}}, instructions=2)
    parts = fitness_parts(e, crowd=5, bank_size=100)
    assert parts == {"own": 10.0, "transfer": 3.0, "size": -2 * math.log(100), "crowding": -math.log(5)}

def test_crowding_counts_only_the_given_keys_and_watched_ignores_it():
    entries = {k: entry("same", 5.0) for k in ("a", "b", "c")} | {"d": entry("new", 5.0)}
    score_generation(entries, ["a", "b", "d"], bank_size=2)
    assert entries["a"]["components"]["crowding"] == -math.log(2)
    assert entries["d"]["components"]["crowding"] == 0.0
    assert watched(entries["a"]) == watched(entries["d"])

def test_an_own_exact_program_always_survives():
    entries = {"best": entry("x", 50.0), "exact": entry("y", -5.0, exact=True)}
    score_generation(entries, list(entries), bank_size=2)
    assert keep(entries, list(entries), 1) == ["exact"]

def test_stop_rules():
    def record(values):
        return {"generations": [{"best_watched": v, "survivors": []} for v in values]}
    assert stop_reason(record([0, 1.0, 1.2, 1.4, 1.6]), generations=10, patience=3, min_gain=0.5) == "flat"
    assert stop_reason(record([0, 1.0, 1.2, 1.4, 2.0]), generations=10, patience=3, min_gain=0.5) is None
    assert stop_reason(record(range(11)), generations=10, patience=3, min_gain=0.5) == "limit"
```

Add one test for "solved": a record whose last survivor entry is own-exact with `transfer={2: {"exact": True}, 3: {"exact": True}}` gives "solved". `stop_reason` gets entries through `record["individuals"]`.

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/python -m pytest tests/test_search_fitness.py -v`
Expected: FAIL with `ModuleNotFoundError: telepathy.search`.

- [ ] **Step 3: Implement `telepathy/search/fitness.py`**

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_search_fitness.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add telepathy/search tests/test_search_fitness.py
git commit -m "Add one fitness with transfer and crowding, survivors, and stop rules"
```

---

### Task 4: The generic loop

**Files:**
- Create: `telepathy/search/loop.py`
- Test: `tests/test_search_loop.py`

**Interfaces:**
- Consumes: Task 3.
- Produces:

```python
@dataclass
class Child:
    source: str | None            # None means an invalid proposal
    operator: str
    parents: list[str]
    details: dict = field(default_factory=dict)

Operator = Callable[[dict, int | None, random.Random], list[Child]]   # (record, budget, rng)

def generation(record: dict, operators: list[tuple[str, Operator, int | None]],
               evaluate: Callable[[list[str]], list[dict]], *, bank_size: int, population: int,
               rng: random.Random) -> dict

def run(record: dict, operators_for: Callable[[int], list[tuple[str, Operator, int | None]]],
        evaluate: Callable[[list[str]], list[dict]], *, bank_size: Callable[[], int], population: int,
        stop: dict, seed: str, save: Callable[[], None], after: Callable[[dict, dict], None] = lambda r, g: None) -> str
```

`record` keeps today's layout so the dashboard still reads it: `id`, `baseline`, `individuals` (key `p00001`…), `generations`. Each generation dict has `number`, `proposals` (each with `operator`, `parents`, `status` in `evaluated | cached | invalid | error`, `child`), `survivors`, `best_watched`. `evaluate` returns one entry per source, in order, in the Task 3 entry shape. `run` takes the rng for generation `n` as `random.Random(f"{seed}:{record['id']}:{n}")`, calls `after(record, generation)` (for regret labels), then `save()`, and repeats until `stop_reason` returns a reason. It returns the reason and resumes from `len(record["generations"])`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_search_loop.py
from telepathy.search.loop import Child, generation, run

def fake_evaluate(sources):
    return [dict(source=s, error=None, result={"state": s, "passed": False},
                 own={"gain": float(len(s)), "exact": False, "cells": 0.0}, transfer=None, instructions=1.0)
            for s in sources]

def test_each_operator_gets_its_own_budget_and_duplicates_are_cached():
    record = dict(id="r", baseline={}, individuals={}, generations=[])
    seen = []
    def op(name, n):
        def make(rec, budget, rng):
            seen.append((name, budget))
            return [Child(f"{name}{i}", name, []) for i in range(n)] + [Child("dup", name, [])]
        return make
    g = generation(record, [("probe", op("p", 2), 2), ("regret", op("r", 2), 2)], fake_evaluate,
                   bank_size=2, population=10, rng=Random(0))
    assert seen == [("probe", 2), ("regret", 2)]
    assert [p["status"] for p in g["proposals"]].count("cached") == 1
    assert len(record["individuals"]) == 5

def test_generation_with_no_valid_child_still_counts_toward_stopping():
    record = dict(id="r", baseline={}, individuals={}, generations=[])
    def nothing(rec, budget, rng):
        return [Child(None, "mutation", [], {"error": "overlap"})]
    reason = run(record, lambda n: [("mutation", nothing, 3)], fake_evaluate, bank_size=lambda: 2,
                 population=10, stop=dict(generations=10, patience=3, min_gain=0.5), seed="0", save=lambda: None)
    assert reason == "flat" and len(record["generations"]) == 4
```

Add a resume test: run with a `save` that raises after generation 2; run again on the same record; assert generation numbers are `0..n` with no repeats.

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/python -m pytest tests/test_search_loop.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `telepathy/search/loop.py`**

An operator's list is cut at its budget, after duplicates and invalid children are recorded. Invalid and cached children do not use budget. `best_watched` is the highest `watched` among survivors, or the previous value when there are none. With no previous value, it is `-inf`.

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_search_loop.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add telepathy/search/loop.py tests/test_search_loop.py
git commit -m "Add the generic generation loop with per-operator budgets"
```

---

### Task 5: Probe and labels

**Files:**
- Create: `telepathy/tasks/arc/probe.py`
- Test: `tests/test_arc_probe.py`

**Interfaces:**
- Consumes: `Child`, `Operator` (Task 4); `Library` (Task 2); `bound_instructions.initial_cell_programs`; `regret.changed`, `regret.generalize`, `regret.claim_json`.
- Produces:

```python
def seed_children(bank: dict, demo: int, strengths: list[float], library: Library) -> list[Child]
    # today's initial_cell_programs, then one linked f"{name}(everywhere, 1.0)" per library function
def label(input_grid, child_grid, parent_grid, *, generalizing: bool) -> list[dict]
    # claims (claim_json) for the cells that changed from parent to child
def least_known(record: dict, bank: dict, library: Library, demo: int) -> list[tuple[str, float]]
    # (instruction name or function name, strength), least known first
def make_probe(bank: dict, library: Library, demo: int, strengths: list[float], input_grid) -> Operator
def record_labels(record: dict, generation: dict, input_grid, *, generalizing: bool) -> None
```

Labels live in `record["labels"]`: a dict from `"{name}@{strength}"` to a list of `{"claims": [...], "context": parent_key_or_None}`. Generation 0's labels compare to the baseline grid. Later labels compare to the parent's grid. `least_known` orders by: never tried first, then fewest strengths tried, then labels that disagree (two contexts with different claims). The probe operator adds the least-known item to the best survivor. With write-once on, it skips an addition that overlaps (`vector.overlapping_writes`) and tries the next one.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_arc_probe.py
def test_least_known_puts_untried_before_tried():
    bank = {"demo_1_cell_1_1@6": (6, None, 0, 1, (0, 0)), "demo_1_cell_1_2@6": (6, None, 0, 1, (0, 1))}
    record = {"labels": {"demo_1_cell_1_1@6@1.0": [{"claims": [], "context": None}]}}
    order = least_known(record, bank, Library({}), demo=1)
    assert order[0][0] == "demo_1_cell_1_2@6"

def test_seed_children_add_one_call_per_library_function():
    ...  # library with one function; assert the last child's source compiles and calls it with (everywhere, 1.0)

def test_label_names_what_changed_from_the_parent():
    claims = label([[3, 1]], [[4, 1]], [[3, 1]], generalizing=True)
    assert [regret.describe(regret.claim_from_json(c)) for c in claims] == ["(row *, col *, input 3) → 4 · 1 cell"]
```

Write `test_seed_children_add_one_call_per_library_function` in full. It checks that the last child's source contains `fn_` and `(everywhere, 1.0)`, and that `compile_program(child.source, bank)` succeeds.

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/python -m pytest tests/test_arc_probe.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `probe.py`**

Check the exact string `label` returns against `regret.describe`, and fix the expected string in the test only if `describe` words a one-cell claim differently.

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_arc_probe.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add telepathy/tasks/arc/probe.py tests/test_arc_probe.py
git commit -m "Add probe: label instructions and functions by what they change"
```

---

### Task 6: Regret, mutation, and crossover as operators

**Files:**
- Create: `telepathy/tasks/arc/operators.py`
- Modify: `telepathy/tasks/arc/function_search.py` (`writer_candidate` uses `Library.describe`)
- Modify: `telepathy/tasks/arc/introspection.py` (views read the library, not bodies)
- Test: `tests/test_arc_operators.py`

**Interfaces:**
- Consumes: Tasks 2, 4, 5; `regret.needs`, `regret.ranked_matches`, `regret.children`; `program_search.instruction_mutations`, `program_search.conditional_candidates`; `function_search.mutate_conditions`, `mutate_numbers`, `mutate_writes`, `cross_conditions`, `cross_calls`, `read_selected_operation`.
- Produces:

```python
def make_regret(ctx: RunContext) -> Operator
def make_mutation(ctx: RunContext) -> Operator
def make_crossover(ctx: RunContext) -> Operator

@dataclass
class RunContext:
    demo: int
    pair: dict                    # {"input": grid, "output": grid} of the run's own demo
    bank: dict                    # init bank + library directions + this run's fitted directions
    library: Library
    writer: object | None
    cfg: dict                     # resolved settings, Task 9 shape under cfg["run"]
    fit: Callable[[dict, object], dict]   # regret fit, from PuzzleStages.fit_need, per need
```

Regret matches needs against `record["labels"]` and the library's `labels`. When nothing matches, it fits with `ctx.fit`. Mutation: a parent that calls functions uses the `function_search` mutations; otherwise it uses `instruction_mutations`. Crossover: two parents that both call functions use `cross_conditions` and `cross_calls`; otherwise `conditional_candidates`. When `record` generation number % 4 == 0 and the library is not empty, the first crossover child comes from the writer. Every writer reply is linked through `ctx.library.link` before validation. A link error becomes `Child(None, ..., {"error": str(e)})`. Starter is the best survivor; partner comes from `ga.choose_partner` over survivors.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_arc_operators.py
def test_writer_reply_with_unknown_function_is_invalid():
    ctx = context(library_with_one(), writer=FakeWriter('{"parent": "p00001", "index": 0, '
                                                       '"replacement": "fn_ffffffffffff(everywhere, 1.0)"}'))
    children = make_crossover(ctx)(record_at_generation(4), 5, Random(0))
    assert children[0].source is None and "unknown function" in children[0].details["error"]

def test_writer_prompt_shows_descriptions_not_bodies():
    writer = FakeWriter("{}")
    make_crossover(context(library_with_one(), writer=writer))(record_at_generation(4), 5, Random(0))
    assert "def " not in writer.prompts[0] and "write(" not in writer.prompts[0]

def test_regret_has_its_own_budget():
    children = make_regret(context(...))(record_with_wrong_cells(), 2, Random(0))
    assert 0 < len(children) <= 2 and all(c.operator == "regret" for c in children)
```

Define the helpers `context`, `library_with_one`, `FakeWriter` (collects decoded prompts, returns the fixed reply from `generate_batch`), `record_at_generation(n)` and `record_with_wrong_cells()` at the top of the test file. Base them on `tests/test_arc_functions.py::test_writer_selects_a_parent_from_the_shortlist_and_edits_it` and `tests/test_arc_regret.py::test_regret_proposes_a_matching_instruction_then_a_derived_direction`.

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/python -m pytest tests/test_arc_operators.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `operators.py`, and switch writer views to the library**

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass. Fix any writer-view test in `tests/test_arc_functions.py` that asserted a body in the prompt, so that it asserts the description line instead.

- [ ] **Step 5: Commit**

```bash
git add telepathy/tasks/arc/operators.py telepathy/tasks/arc/function_search.py telepathy/tasks/arc/introspection.py tests
git commit -m "Make regret, mutation and crossover operators; writer sees function descriptions"
```

---

### Task 7: Own and transfer evaluation on the model

**Files:**
- Modify: `telepathy/finetune/rollout.py` (`score_target_tokens` adds `exact` to each row)
- Modify: `telepathy/tasks/arc/curriculum_utils.py` (replace `PuzzleStages` with `ArcRunner`)
- Test: `tests/test_arc_runner.py`

**Interfaces:**
- Produces: each row from `score_target_tokens` also has `exact: bool`, which is True when every target token is the most likely token.
- Produces, in `curriculum_utils.py`:

```python
class ArcRunner:
    def __init__(self, name, demos, held_out, prover, writer, fields, cfg, trace, path, save, seed_model, profile)
    def bank(self, library: Library) -> dict
    def baseline(self, demo: int) -> dict                 # unsteered own-demo entry, cached in the trace
    def evaluate_own(self, demo: int, library: Library, folded: list[int]) -> Callable[[list[str]], list[dict]]
    def rollout(self, sources: list[str], task: dict) -> list[dict]   # full generation + target score
    def fit_need(self, demo: int, record: dict, need, settings: dict)  # today's fit_need, keyed by demo
```

`evaluate_own(...)` returns the `evaluate` for Task 4. It runs today's `isolated_rollouts` with the isolated prompt and builds Task 3 entries: `own.gain` is `total_gain`, `own.exact` is `passed`, and `own.cells` is `demonstration_accuracy`. For every child with `own.gain > 0`, it then scores each other folded demo `d` with one forward pass (`evaluation.score_arc_target`). That pass uses a task `{"train": [folded demos except d], "test": [demo d]}`. It fills `transfer[d] = {"gain": total gain vs that demo's unsteered score, "exact": row["exact"]}`. The held-out demo is never in `folded`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_arc_runner.py
def test_transfer_is_scored_only_for_children_that_gain_at_home(fake_runner):
    evaluate = fake_runner.evaluate_own(1, Library({}), folded=[1, 2, 3])
    gaining, losing = evaluate(["gains", "loses"])
    assert set(gaining["transfer"]) == {2, 3} and losing["transfer"] is None
    assert all(4 not in task_demos for task_demos in fake_runner.scored_tasks)

def test_score_rows_report_exact_when_every_target_token_is_the_argmax():
    ...  # uses the tiny model fixture from tests/test_forward.py; target = its greedy output → exact True
```

`fake_runner` is an `ArcRunner` built with `__new__`, with `isolated_rollouts` and `score_arc_target` monkeypatched. Write it in the test file. `scored_tasks` records the demo numbers in every task passed to the transfer scorer.

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/python -m pytest tests/test_arc_runner.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement**

Keep `IsolatedCopyProblem`, `isolated_rollouts`, `reuse_metrics`, `prediction`, `comparisons`, and `run_manifest`. `learn_patterns`, `migrate_patterns`, `evolve_held_out`, and `choose_across_demos` go in Task 8.

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add telepathy/finetune/rollout.py telepathy/tasks/arc/curriculum_utils.py tests/test_arc_runner.py
git commit -m "Score own demo, then transfer to other folded demos for children that gain"
```

---

### Task 8: Folds, across runs, and the eval stage

**Files:**
- Create: `telepathy/tasks/arc/folds.py`, `telepathy/tasks/arc/eval_stage.py`
- Rewrite: `telepathy/tasks/arc/curriculum.py`
- Modify: `telepathy/tasks/arc/curriculum_utils.py` (remove `learn_patterns`, `migrate_patterns`, `evolve_held_out`, `choose_across_demos`, `stage_tasks`, `CurriculumStage`, `flat_optimize_rounds`, `exact_programs`, the explore code; `execute_puzzles` calls the new curriculum)
- Remove: `explore_survivors` and `learning_candidates` from `telepathy/tasks/arc/fitness.py`
- Test: `tests/test_arc_folds.py`, `tests/test_arc_curriculum.py` (rewrite)

**Interfaces:**
- Consumes: Tasks 2–7.
- Produces:

```python
# folds.py
@dataclass(frozen=True)
class Fold:
    runs: tuple[int, ...]         # 1-based demos, in order
    left_out: int | None
@dataclass(frozen=True)
class Layout:
    held_out: int
    folded: tuple[int, ...]
    folds: tuple[Fold, ...]
def layout(demo_count: int) -> Layout
def run_keys(layout: Layout) -> list[tuple[int, ...]]   # distinct run prefixes, first-seen order

# eval_stage.py
def finalists(library: Library, count: int) -> list[str]
def practice(names: list[str], library: Library, rollout_held_out: Callable[[list[str]], list[dict]]) -> dict
def final_test(winner: dict, library: Library, rollout_final: Callable[[list[str]], list[dict]]) -> dict

# curriculum.py
def run_curriculum(puzzle: dict, state: dict, runner: ArcRunner, cfg: dict, *, save, report) -> dict
```

A run's key is its prefix, so `(1, 3)` is the run on demo 3 after the run on demo 1. Its library is the merged library of the runs on its proper prefixes. Each run's record is appended to `trace["problems"]` with id `f"{name}/run-{'-'.join(map(str, key))}"`, so the dashboard lists it. When a run ends, each survivor is promoted with `promote` from `library.py`. Any fitted direction its writes use is copied into `Function.directions` and `direction_labels`. Then every survivor runs fully (`runner.rollout`) on every other folded demo. This fills `gains` and `exact`, and `regret.function_effects` gives the labels. `state["runs"][key]` saves the record id and the run's library. `finalists` ranks by mean gain on folded demos other than `learned_on`; a function with none ranks last. `practice` rolls each finalist out once as `f"{name}(everywhere, 1.0)"`, linked, on the held-out task, with the folded demos as context. It picks by exact, then cell accuracy, then mean transfer gain. `final_test` runs the winner on the puzzle's test input with all demos as context, as today's final step does.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_arc_folds.py
def test_four_demos_hold_out_the_last_and_fold_the_rest():
    lay = layout(4)
    assert lay.held_out == 4 and lay.folded == (1, 2, 3)
    assert [(f.runs, f.left_out) for f in lay.folds] == [((1, 2), 3), ((1, 3), 2), ((2, 3), 1)]
    assert run_keys(lay) == [(1,), (1, 2), (1, 3), (2,), (2, 3)]

def test_small_puzzles():
    assert [(f.runs, f.left_out) for f in layout(3).folds] == [((1,), 2), ((2,), 1)]
    assert [(f.runs, f.left_out) for f in layout(2).folds] == [((1,), None)]
    with pytest.raises(ValueError, match="at least two demonstrations"):
        layout(1)

# tests/test_arc_curriculum.py (rewritten around a FakeRunner)
def test_held_out_output_is_read_only_by_practice(): ...
def test_two_and_three_demo_puzzles_finish(): ...
def test_resume_skips_finished_runs_and_continues_the_open_one(): ...
def test_finalists_rank_by_gain_on_other_demos(): ...
```

`FakeRunner` gives each demo's output a distinct marker color, for example the held-out output `[[7]]`. It records every grid it is handed. It returns entries whose gain depends on the source length. The leak test asserts that the marker appears in no recorded call before the first `practice` rollout. The resume test makes `save` raise once in the middle of run `(1, 3)`, reruns, and asserts that run `(1,)` was evaluated exactly once. Keep `test_identity_control_uses_input_not_the_target_as_its_reference`, `test_round_summary_…` (adjust for no phases), `test_function_tests_…`, and `test_a_reply_is_settled_…`. Delete the tests of explore, migration, and held-out evolution that no longer apply.

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/python -m pytest tests/test_arc_folds.py tests/test_arc_curriculum.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `folds.py`, `eval_stage.py`, and the new `curriculum.py`; remove the old stage code**

`operators_for(n)` gives `[("probe", seed, None)]` for n = 0. After that it gives probe, regret, mutation, and crossover with the Task 9 budgets. `after` is `probe.record_labels`. Set `curriculum_version=9` in `run_manifest`. Set `functions_version=4` in the cache scope.

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add telepathy/tasks/arc tests
git commit -m "Run folds over the visible demos, keep one held-out demo, and choose the winner in the eval stage"
```

---

### Task 9: Config, loader, and adapter

**Files:**
- Modify: `telepathy/config.yaml` (`tasks.arc`)
- Modify: `telepathy/finetune/evolution_config.py` (accept the new blocks)
- Modify: `telepathy/tasks/arc/adapter.py` (`configure` checks the new shape)
- Test: `tests/test_evolution.py`

**Interfaces:**
- Produces: `cfg["run"]`, `cfg["across_runs"]`, `cfg["eval"]` as nested dicts with the spec's keys. `cfg["population"] = run.survivors.population`. `fields["generations"] = run.stop.generations`. Init keys map to today's `instruction_extraction` fields.

The `tasks.arc` block, in this order and with these values:

```yaml
tasks:
  arc:
    problem_selection:
      files: []
    init:
      layers: [6, 12, 18, 24, 27, 30]
      max_cells_per_demo: 64
      color_directions: true
      write_directions: true
    run:
      breed:
        probe:     {budget: 2, strengths: [0.5, 1.0, 2.0, -1.0]}
        regret:    {budget: 2, search: [instructions, functions], derive: fit,
                    fit: {layer: 27, strength: 4.0, programs: 16, steps: 12}}
        mutation:  {budget: 3}
        crossover: {budget: 5, conditional: 3, writer_interval: 4}
      score:
        transfer: true
        transfer_needs_own_gain: true
        parsimony: {measure: instructions, reuse_discount: true}
        crowding: same_grid
      survivors: {population: 10}
      stop: {generations: 10, patience: 3, min_gain: 0.5}
      write_once: true
    across_runs: {held_out: last, folds: leave_one_out}
    eval: {finalists: 10}
    annotation: {...unchanged...}
    introspection: {...unchanged...}
```

Every block gets a one-line comment that names its part of the outline, for example `# Run · breed · probe: unsupervised; labels what each instruction changes.`

- [ ] **Step 1: Write the failing tests**

```python
def test_arc_config_has_the_run_outline():
    _, fields, cfg = resolve_pipeline(None, {"task": "arc"})
    assert list(cfg["run"]["breed"]) == ["probe", "regret", "mutation", "crossover"]
    assert [cfg["run"]["breed"][op]["budget"] for op in cfg["run"]["breed"]] == [2, 2, 3, 5]
    assert cfg["run"]["stop"] == {"generations": 10, "patience": 3, "min_gain": 0.5}
    assert fields["generations"] == 10 and cfg["population"] == 10 and cfg["eval"]["finalists"] == 10

def test_arc_config_rejects_the_old_round_keys(tmp_path):
    config = tmp_path / "old.yaml"
    config.write_text("tasks:\n  arc:\n    fitness_scoring:\n      learn_explore_rounds: 2\n")
    with pytest.raises(ValueError, match="fitness_scoring"):
        resolve_pipeline(config, {"task": "arc"})
```

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/python -m pytest tests/test_evolution.py -k "run_outline or old_round_keys" -v`
Expected: FAIL.

- [ ] **Step 3: Implement**

Lean's config and its resolved `cfg` must not change. `test_bundled_config_opts_into_the_lean_prover` and the other Lean tests must pass unchanged. The adapter's module docstring lists the outline: init, run (breed: probe, regret, mutation, crossover; evaluate; score; keep survivors; stop), across runs, eval stage. `configure` checks each block in that order.

- [ ] **Step 4: Run the full suite, and print the config**

Run: `.venv/bin/python -m pytest -q && telepathy/run.sh arc --print-config | head -60`
Expected: all pass, and the printed config shows the blocks in outline order.

- [ ] **Step 5: Commit**

```bash
git add telepathy/config.yaml telepathy/finetune/evolution_config.py telepathy/tasks/arc/adapter.py tests/test_evolution.py
git commit -m "Shape the ARC config as init, run, across runs, and eval stage"
```

---

### Task 10: README and note in the same outline

**Files:**
- Modify: `README.md` (the "Task adapters" ARC paragraph and the whole "## ARC" section, down to "## Composing functions")
- Modify: `docs/superpowers/specs/2026-12-06-generic-evolution-loop-design.md` (top half only: match any detail the build changed, and mark the status as built)
- Modify: `telepathy/tasks/arc/adapter.py` docstring, if Task 9's wording drifted

The README's ARC section uses the note's headings and order: Init, Run (Breed with Probe, Regret, Mutation, Crossover; Evaluate; Score; Keep survivors; Stopping), Across runs, Eval stage. Each operation names its config key (for example `tasks.arc.run.breed.probe`) and its code (for example `telepathy/tasks/arc/probe.py`). Remove every mention of explore rounds, exploit rounds, migration as a stage, and held-out evolution.

- [ ] **Step 1: Check that the four files use the same names in the same order**

Run: `grep -n -i "explore\|exploit\|migrat\|held-out evolution\|isolated learning" README.md telepathy/config.yaml telepathy/tasks/arc/adapter.py docs/superpowers/specs/2026-12-06-generic-evolution-loop-design.md`
Expected: no hits, except a "Calls I made" line in the note that describes history.

- [ ] **Step 2: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 3: Commit**

```bash
git add README.md docs telepathy/tasks/arc/adapter.py
git commit -m "Describe init, run, across runs, and eval stage the same way in README, config, adapter, and note"
```
