from types import SimpleNamespace

import pytest

from telepathy.finetune.program_cache import ProgramCache
from telepathy.programs.vector import compile_program
from telepathy.tasks.arc.functions import (
    crossover, function_definitions, mutation, promote_function, read_operation, statement_choices,
)


BANK = {"a@0": (0,), "b@0": (0,), "c@0": (0,)}


def test_promoted_program_calls_a_literal_function_and_preserves_writes():
    raw = "weights = [x if x > 0 else 0 for x in read('a@0')]\nwrite('b@0', weights)"
    program = promote_function(raw)
    assert program.startswith("def fn_")
    assert list(function_definitions(program).values())[0]["parameters"] == ["arg0"]
    original, = compile_program(raw, BANK)
    promoted, = compile_program(program, BANK)
    assert promoted.name == original.name
    assert promoted.amount.reads == original.amount.reads


def test_mutation_versions_only_the_changed_function_and_crossover_keeps_bodies():
    a = promote_function("write('a@0', 2)")
    b = promote_function("write('b@0', 3)")
    child = crossover(a, b, [0, 1])
    assert function_definitions(child) == (function_definitions(a) | function_definitions(b))
    patched = child.replace("arg0 * 2", "arg0 * 4")
    changed, renamed = mutation(child, patched, BANK)
    assert len(renamed) == 1
    assert next(iter(function_definitions(b))) in function_definitions(changed)
    assert next(iter(function_definitions(a))) not in function_definitions(changed)
    with pytest.raises(ValueError, match="one"):
        mutation(child, patched.replace("arg0 * 3", "arg0 * 4"), BANK)
    assert {op.name for op in compile_program(changed, BANK)} == {"a@0", "b@0"}


def test_crossover_can_combine_an_unchanged_function_and_a_raw_write():
    a = promote_function("write('a@0', 1)")
    b = "write('b@0', 3)"
    assert len(statement_choices(a, b)) == 2
    combined = crossover(a, b, [0, 1])
    assert function_definitions(combined) == function_definitions(a)
    assert [op.name for op in compile_program(combined, BANK)] == ["a@0", "b@0"]


def test_same_model_response_can_annotate_or_leave_a_function_anonymous(tmp_path):
    raw = promote_function("write('a@0', 2)")
    function, = function_definitions(raw)
    cache = ProgramCache(tmp_path, "puzzle", {})
    cache.publish_functions(function_definitions(raw))
    assert not cache.read_functions()[function].get("notes")
    candidate, note = read_operation(
        '{"calls":[0,1],"note":{"function":"' + function + '","parameter":"arg0","text":"May control strength"}}',
        "crossover", [raw, "write('b@0', 1)"], BANK,
    )
    cache.publish_functions(function_definitions(candidate), [note])
    assert cache.read_functions()[function]["notes"] == [{"parameter": "arg0", "text": "May control strength"}]
    assert read_operation('{"calls":[0,1]}', "crossover", [raw, "write('b@0', 1)"], BANK)[1] is None


def test_input_color_guard_uses_the_current_grid_cell():
    import mlx.core as mx
    import numpy as np

    from telepathy.programs.vector import VectorBatch
    from telepathy.tasks.arc.task import SteeringProblem

    problem = SteeringProblem.__new__(SteeringProblem)
    problem.prefix = ""
    problem.puzzle = {"test": [{"input": [[2, 1]]}, {"input": [[7]]}]}
    assert problem.output_context('{"outputs":[[[3,') == ((0, 1), 1)
    assert problem.output_context('{"outputs":[[[3,4]], [[') == ((0, 0), 7)
    assert problem.output_context('{"outputs":[[[3,4]]], "rule":"') == (None, -1)

    bank = {"a@0": (0, np.array([1.0], dtype=np.float32), 0.0, 1.0, (0, 0))}
    code = "def fn_test(arg0):\n    write('a@0', [arg0 if color == 2 else 0 for color in input_color])\nfn_test(2.0)"
    vector = VectorBatch([code], bank, 4)
    hook = vector.pass_([0], 0, 3, 0, 0, output_cells=[[(0, 0), (0, 0), (0, 1)]],
                        input_colors=[[2, 7, 2]])
    assert hook(0, mx.zeros((1, 3, 1))).reshape(-1).tolist() == [2.0, 0.0, 0.0]


def test_functions_first_appear_at_migration():
    from telepathy.tasks.arc.curriculum import run_curriculum

    state = {}
    pair = {"input": [[2]], "output": [[6]]}
    task = {"train": [], "test": [pair]}
    raw = "write('a@0', 1.0)"
    reports = []

    def learn(_):
        assert not reports
        return {"original": (raw, 0)}

    def prepare(entries):
        assert entries["original"][0] == raw
        reports.append("prepared")
        return {key: (promote_function(source), origin) for key, (source, origin) in entries.items()}

    def evaluate(_, programs, *, likelihood):
        assert reports and all(function_definitions(source) for source in programs if source)
        return [dict(error=None, result=dict(passed=True, state="[[[6]]]", demonstration_accuracy=1.0))
                for _ in programs]

    def evolve(_, programs):
        assert function_definitions(programs[0])
        return {"source": programs[0], "program": "winner"}

    tasks = {"isolated": [task], "visible": [task], "held_out": task, "final": task}
    run_curriculum(tasks, state, learn, evaluate, evolve, lambda: None, prepare_generalization=prepare)
    assert state["final_evaluation"]["program"] == "winner"


def test_writer_is_optional_and_shared_with_an_operator_response(tmp_path):
    from random import Random

    from telepathy.tasks.arc.function_search import breed_functions

    a = promote_function("write('a@0', 2.0)")
    b = promote_function("write('b@0', 1.0)")
    name, = function_definitions(a)
    calls = []

    def generate(*args, **kwargs):
        calls.append(args[0])
        return '{"parents":["0","1"],"calls":[["0",0],["1",0]],"note":{"function":"' + name + '","text":"Observed one write"}}'

    bank = {feature: (0, None, 0.0, 1.0) for feature in BANK}
    records = {str(i): dict(source=source, result={}) for i, source in enumerate((a, b))}
    cache = ProgramCache(tmp_path, "puzzle", {})
    cfg = dict(mutations=1, crossovers=1, function_writer_interval=4, function_generation=2,
               prompts={"function_crossover": "{context}\n{choices}"}, program_tokens=64, temperature=0.5)
    writer = SimpleNamespace(generate=generate)
    options = dict(function_cache=cache, shortlist=["0", "1"], migration_feedback={})
    assert list(breed_functions("0", "1", records, set(), bank, writer, cfg, Random(0), **options))
    assert not calls
    cfg["function_generation"] = 5
    proposals = list(breed_functions("0", "1", records, set(), bank, writer, cfg, Random(0), **options))
    assert len(calls) == 1
    note = next(details["function_note"] for operation, _, _, details in proposals if operation == "crossover")
    assert note["function"] == name


def test_writer_mutation_accepts_an_indented_function_replacement():
    import json
    from textwrap import indent

    parent = promote_function("write('a@0', 2)")
    name, = function_definitions(parent)
    replacement = function_definitions(parent)[name]["source"].replace("arg0 * 2", "arg0 * 3")
    reply = json.dumps({"index": 0, "replacement": indent(replacement, "    "),
                        "note": {"function": name, "text": "Updated strength"}})
    child, note = read_operation(reply, "mutation", [parent], BANK)
    assert name not in function_definitions(child)
    assert note["function"] in function_definitions(child)


def test_automatic_search_does_not_add_input_color_conditions(tmp_path):
    from random import Random

    from telepathy.tasks.arc.curriculum_utils import PuzzleStages
    from telepathy.tasks.arc.function_search import cross_calls, mutate_writes

    raw_a = "write('a@0', 1.0)"
    raw_b = "write('b@0', 2.0)"
    run = PuzzleStages.__new__(PuzzleStages)
    run.bank = {name: (0, None, 0.0, 1.0, (0, 0)) for name in BANK}
    run.generalization_cache = ProgramCache(tmp_path, "puzzle", {})
    run.state = {}
    run.report = lambda *args: None
    migrated = run.prepare_generalization({"one": (raw_a, 0), "two": (raw_b, 1)})
    assert migrated == {"one": (promote_function(raw_a, run.bank), 0),
                        "two": (promote_function(raw_b, run.bank), 1)}
    a, b = [program for program, _ in migrated.values()]
    automatic = list(mutate_writes(a, run.bank, Random(0))) + list(cross_calls(a, b, run.bank, Random(0)))
    assert automatic and all("input_color" not in program for program in automatic)


def test_writer_selects_a_parent_from_the_shortlist_and_edits_it():
    import json

    from telepathy.tasks.arc.function_search import read_selected_operation

    a = promote_function("write('a@0', 1)")
    b = promote_function("write('b@0', 2)")
    shortlist = {"p1": {"source": a}, "p2": {"source": b}}
    replacement = next(iter(function_definitions(b).values()))["source"].replace("arg0 * 2", "arg0 * 3")
    reply = json.dumps({"parent": "p2", "index": 0, "replacement": replacement})
    parents, source, _ = read_selected_operation(reply, "mutation", shortlist, BANK)
    assert parents == ["p2"]
    assert [write.name for write in compile_program(source, BANK)] == ["b@0"]
    with pytest.raises(ValueError, match="shortlist"):
        read_selected_operation(reply.replace('"p2"', '"p3"'), "mutation", shortlist, BANK)


def test_writer_can_select_two_parents_and_keep_their_function_versions():
    from telepathy.tasks.arc.function_search import read_selected_operation

    a, b, c = (promote_function(f"write('{feature}', 1)") for feature in BANK)
    shortlist = {key: {"source": source} for key, source in (("p1", a), ("p2", b), ("p3", c))}
    parents, source, _ = read_selected_operation(
        '{"parents":["p2","p3"],"calls":[["p2",0],["p3",0]]}', "crossover", shortlist, BANK,
    )
    assert parents == ["p2", "p3"]
    assert function_definitions(source) == function_definitions(b) | function_definitions(c)


def test_breeder_receives_the_top_k_by_fitness():
    from random import Random

    from telepathy.finetune.evolution import generation_work

    def entry(source, cells):
        return dict(source=source, fitness=cells, error=None, active_writes=[1],
                    result=dict(passed=False, route="", state=source, demonstration_accuracy=cells))

    individuals = {
        "weak": entry("write('a@0', 1)", 0.1),
        "best": entry("write('b@0', 1)", 0.8),
        "second": entry("write('c@0', 1)", 0.5),
    }
    record = {"id": "demo/held-out", "individuals": individuals, "baseline": entry("", 0),
              "generations": [{"survivors": ["weak"]}]}
    cfg = dict(task="arc", population=2, grid_first=True, prompts={"writer": "prompt"})
    observed = []

    def breed(starter, partner, cache, existing, bank, writer, cfg, rng, *, shortlist):
        observed.extend(shortlist)
        yield "mutation", ["second"], "write('c@0', 2)", {}

    work = generation_work(record, BANK, None, cfg, Random(0), breed=breed)
    assert next(work) == (["write('c@0', 2)"], None)
    assert observed == ["best", "second"]
