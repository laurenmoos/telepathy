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
    assert list(function_definitions(program).values())[0]["parameters"] == ["where", "strength"]
    assert program.endswith("(everywhere, 1.0)")
    original, = compile_program(raw, BANK)
    promoted, = compile_program(program, BANK)
    assert promoted.name == original.name
    assert promoted.amount.reads == original.amount.reads


def test_mutation_versions_only_the_changed_function_and_crossover_keeps_bodies():
    a = promote_function("write('a@0', 2)")
    b = promote_function("write('b@0', 3)")
    child = crossover(a, b, [0, 1])
    assert function_definitions(child) == (function_definitions(a) | function_definitions(b))
    patched = child.replace("strength * 2 if", "strength * 4 if")
    changed, renamed = mutation(child, patched, BANK)
    assert len(renamed) == 1
    assert next(iter(function_definitions(b))) in function_definitions(changed)
    assert next(iter(function_definitions(a))) not in function_definitions(changed)
    with pytest.raises(ValueError, match="one"):
        mutation(child, patched.replace("strength * 3 if", "strength * 5 if"), BANK)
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
        '{"calls":[0,1],"note":{"function":"' + function + '","parameter":"where","text":"Limits where it writes"}}',
        "crossover", [raw, "write('b@0', 1)"], BANK,
    )
    cache.publish_functions(function_definitions(candidate), [note])
    assert cache.read_functions()[function]["notes"] == [{"parameter": "where", "text": "Limits where it writes"}]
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
    replacement = function_definitions(parent)[name]["source"].replace("strength * 2 if", "strength * 3 if")
    reply = json.dumps({"index": 0, "replacement": indent(replacement, "    "),
                        "note": {"function": name, "text": "Updated strength"}})
    child, note = read_operation(reply, "mutation", [parent], BANK)
    assert name not in function_definitions(child)
    assert note["function"] in function_definitions(child)


def test_strength_edits_and_plain_stacking_leave_conditions_alone(tmp_path):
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
    replacement = next(iter(function_definitions(b).values()))["source"].replace("strength * 2 if", "strength * 3 if")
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


def unit_bank(names, site=None):
    import numpy as np

    direction = np.array([1.0], dtype=np.float32)
    return {name: (0, direction, 0.0, 1.0) + ((site,) if site else ()) for name in names}


def run(code, bank, colors, *, ban=True):
    """Steer a zero state for one token per input color and return what was written."""
    import mlx.core as mx

    from telepathy.programs.vector import VectorBatch

    vector = VectorBatch([code], bank, 8, ban_overlapping_writes=ban)
    hook = vector.pass_([0], 0, len(colors), 0, 0, output_cells=[[(0, i) for i in range(len(colors))]],
                        input_colors=[colors])
    output = hook(0, mx.zeros((1, len(colors), 1)))
    return output.reshape(-1).tolist(), hook.finish(output, [{}])[0]


def test_promoted_function_writes_what_the_raw_program_wrote():
    bank = unit_bank(["a@0", "b@0"])
    raw = "write('a@0', [2.0 if color == 8 else 0 for color in input_color])"
    assert run(promote_function(raw, bank), bank, [8, 5, 8]) == run(raw, bank, [8, 5, 8])
    assert run(promote_function("write('b@0', 3)", bank), bank, [8, 5])[0] == [3.0, 3.0]


def test_a_function_holds_several_writes_and_one_condition_moves_them_all():
    from telepathy.tasks.arc.functions import color_conditions, restrict

    bank = unit_bank(["a@0", "b@0"])
    raw = "\n".join([
        "write('a@0', [2.0 if color == 8 else 0 for color in input_color])",
        "write('b@0', [3.0 if color == 5 else 0 for color in input_color])",
    ])
    program = promote_function(raw, bank)
    assert len(function_definitions(program)) == 1 and len(compile_program(program, bank)) == 2
    assert run(program, bank, [8, 5, 1])[0] == [2.0, 3.0, 0.0]
    definition, call_line = program.rsplit("\n", 1)
    only_eight = color_conditions([8])[0]["text"]
    assert run(definition + "\n" + restrict(call_line, only_eight), bank, [8, 5, 1])[0] == [2.0, 0.0, 0.0]


def test_crossover_splits_cells_between_two_functions():
    from random import Random

    from telepathy.programs.vector import overlapping_writes
    from telepathy.tasks.arc.function_search import cross_calls, cross_conditions
    from telepathy.tasks.arc.functions import color_conditions

    bank = unit_bank(["a@0", "b@0"])
    a, b = promote_function("write('a@0', 2)", bank), promote_function("write('b@0', 3)", bank)
    stacked = next(cross_calls(a, b, bank, Random(0)))
    assert overlapping_writes(compile_program(stacked, bank), bank) is not None
    assert run(stacked, bank, [8, 5]) == ([0.0, 0.0], (False, "Overlapping steering writes"))

    children = list(cross_conditions(a, b, bank, Random(0), color_conditions([8])))
    assert len(children) == 2
    outputs = set()
    for child in children:
        assert function_definitions(child) == function_definitions(a) | function_definitions(b)
        assert overlapping_writes(compile_program(child, bank), bank, [-1, 5, 8]) is None
        written, status = run(child, bank, [8, 5])
        assert status == (True, None)
        outputs.add(tuple(written))
    assert outputs == {(2.0, 3.0), (3.0, 2.0)}


def test_write_once_is_decided_before_the_pass_when_conditions_are_known():
    from telepathy.programs.vector import overlapping_writes

    def overlap(code, bank, colors=None):
        return overlapping_writes(compile_program(code, bank), bank, colors)

    bank = unit_bank(["a@0", "b@0"])
    eight = "[1 if color == 8 else 0 for color in input_color]"
    assert overlap("write('a@0', 1)\nwrite('b@0', 1)", bank) == (1, 2)
    assert overlap(f"write('a@0', {eight})\nwrite('b@0', {eight})", bank) == (1, 2)
    assert overlap(f"write('a@0', {eight})\nwrite('b@0', {eight.replace('==', '!=')})", bank) is None
    # Colors that the puzzle never shows cannot collide.
    five = eight.replace("8", "5")
    assert overlap(f"write('a@0', {eight.replace('==', '!=')})\nwrite('b@0', {five.replace('==', '!=')})", bank, [5, 8]) is None
    # A condition on an activation is only known during the pass.
    assert overlap("write('a@0', [1 if x > 0 else 0 for x in read('a@0')])\nwrite('b@0', 1)", bank) is None
    cells = unit_bank(["a@0"], (0, 0)) | unit_bank(["b@0"], (0, 1)) | unit_bank(["c@0"], (0, 0))
    assert overlap("write('a@0', 1)\nwrite('b@0', 1)", cells) is None
    assert overlap("write('a@0', 1)\nwrite('c@0', 1)", cells) == (1, 2)
    layers = unit_bank(["a@0"]) | {"b@1": (1, *unit_bank(["b@1"])["b@1"][1:])}
    assert overlap("write('a@0', 1)\nwrite('b@1', 1)", layers) is None


def test_writer_picks_numbered_conditions_and_the_code_writes_the_syntax():
    import json

    from telepathy.tasks.arc.function_search import read_selected_operation
    from telepathy.tasks.arc.functions import color_conditions

    a, b = promote_function("write('a@0', 1)"), promote_function("write('b@0', 2)")
    shortlist = {"p1": {"source": a}, "p2": {"source": b}}
    conditions = color_conditions([8])
    reply = json.dumps({"parents": ["p1", "p2"], "calls": [["p1", 0, 0], ["p2", 0, 1]]})
    _, source, _ = read_selected_operation(reply, "crossover", shortlist, BANK, conditions)
    assert "([color == 8 for color in input_color], 1.0)" in source
    assert "([color != 8 for color in input_color], 1.0)" in source
    kept = json.dumps({"parents": ["p1", "p2"], "calls": [["p1", 0, 0], ["p2", 0]]})
    assert read_selected_operation(kept, "crossover", shortlist, BANK, conditions)[1].endswith("(everywhere, 1.0)")
    moved = json.dumps({"parent": "p2", "index": 1, "condition": 1})
    _, source, _ = read_selected_operation(moved, "mutation", shortlist, BANK, conditions)
    assert source.endswith("([color != 8 for color in input_color], 1.0)")
    assert function_definitions(source) == function_definitions(b)
    with pytest.raises(ValueError, match="condition number"):
        read_selected_operation(moved.replace('"condition": 1', '"condition": 9'), "mutation", shortlist, BANK, conditions)


def test_breeding_with_write_once_only_proposes_programs_that_keep_addresses_apart(tmp_path):
    import json
    from random import Random

    from telepathy.programs.vector import overlapping_writes
    from telepathy.tasks.arc.function_search import breed_functions

    bank = unit_bank(BANK)
    a, b = promote_function("write('a@0', 2.0)", bank), promote_function("write('b@0', 1.0)", bank)
    records = {str(i): dict(source=source, result={}) for i, source in enumerate((a, b))}
    statement = json.dumps({"train": [], "test": [{"input": [[8, 5]]}]})
    cfg = dict(mutations=4, crossovers=4, function_writer_interval=4, function_generation=2,
               function_statement=statement, ban_overlapping_writes=True)
    options = dict(function_cache=ProgramCache(tmp_path, "puzzle", {}), shortlist=["0", "1"], migration_feedback={})
    proposals = list(breed_functions("0", "1", records, set(), bank, None, cfg, Random(0), **options))
    children = [source for _, _, source, _ in proposals]
    assert len(children) == 8
    assert all(overlapping_writes(compile_program(child, bank), bank, [-1, 5, 8]) is None for child in children)
    crossed = [source for operation, _, source, _ in proposals if operation == "crossover"]
    assert all(len(function_definitions(child)) == 2 and "input_color" in child or "read(" in child
               for child in crossed)
    moved = [source for operation, _, source, _ in proposals if operation == "mutation"
             and function_definitions(source) == function_definitions(a)]
    assert moved and any("(everywhere, 1.0)" not in source for source in moved)


def test_parameters_can_be_of_any_type_and_each_operator_finds_its_own():
    from random import Random

    from telepathy.tasks.arc.function_search import cross_conditions, mutate_conditions, mutate_numbers
    from telepathy.tasks.arc.functions import call_kinds, color_conditions, versioned

    bank = unit_bank(["a@0", "b@0"])
    # A hand-written signature: a number first, then per-cell amounts, then a condition.
    custom, _ = versioned("\n".join([
        "def fn_custom(gain, signal, cells):",
        "    write('a@0', [gain * amount if here else 0 for amount, here in zip(signal, cells)])",
        "fn_custom(2.0, read('b@0'), everywhere)",
    ]))
    name, = function_definitions(custom)
    assert list(call_kinds(custom, bank).values()) == [["number", "amounts", "condition"]]
    promoted = promote_function("write('b@0', 3)", bank)
    assert list(call_kinds(promoted, bank).values()) == [["condition", "number"]]

    conditions = color_conditions([8])
    moved = list(mutate_conditions(custom, bank, Random(0), conditions))
    assert f"{name}(2.0, read('b@0'), [color == 8 for color in input_color])" in "\n".join(moved)
    scaled = {source.rsplit("\n", 1)[1] for source in mutate_numbers(custom, bank, Random(0))}
    assert scaled == {f"{name}({value}, read('b@0'), everywhere)" for value in (1.0, 3.0, -2.0)}
    assert all(function_definitions(source) == function_definitions(custom) for source in moved)

    children = list(cross_conditions(custom, promoted, bank, Random(0), conditions))
    assert children
    for child in children:
        calls = [line for line in child.split("\n") if line.startswith("fn_")]
        assert any(line.startswith(f"{name}(2.0, read('b@0'), [color") for line in calls)
        assert any(line.endswith("for color in input_color], 1.0)") for line in calls)


def test_writer_sees_parameter_types_and_can_note_a_parameter(tmp_path):
    import json
    from types import SimpleNamespace

    from telepathy.tasks.arc.function_search import writer_candidate

    bank = unit_bank(BANK)
    source = promote_function("write('a@0', 2.0)", bank)
    name, = function_definitions(source)
    prompts = []
    writer = SimpleNamespace(generate=lambda messages, **_: prompts.append(messages[0]["content"]) or "{}")
    cfg = dict(prompts={"function_mutation": "{context}"}, program_tokens=8, temperature=0.5)
    writer_candidate("mutation", {"p1": dict(source=source, result={})}, ProgramCache(tmp_path, "puzzle", {}),
                     writer, cfg, {}, (), bank)
    shown = json.loads(prompts[0])["shortlist"][0]["parameter_types"]
    assert shown == {name: {"where": "condition", "strength": "number"}}
    reply = json.dumps({"index": 1, "replacement": f"{name}(everywhere, 0.5)",
                        "note": {"function": name, "parameter": "strength", "text": "Half strength was enough"}})
    child, note = read_operation(reply, "mutation", [source], bank)
    assert child.endswith("(everywhere, 0.5)") and note["parameter"] == "strength"


def test_footprint_names_the_spots_a_function_can_write():
    from telepathy.tasks.arc.functions import describe_footprint, footprint, outside

    bank = {"cell@6": (6, None, 0.0, 1.0, (0, 1)), "color@6": (6, None, 0.0, 1.0), "cell@12": (12, None, 0.0, 1.0, (2, 2))}
    definition = "def fn(where):\n    write('cell@6', [1.0 if here else 0 for here in where])\n    write('cell@12', 1.0)"
    spots = footprint(definition, bank)
    assert spots == {(6, (0, 1)), (12, (2, 2))}
    assert describe_footprint(spots) == ["layer 6, cell (1, 2)", "layer 12, cell (3, 3)"]
    # A direction that is not tied to a cell covers every cell at its layer.
    assert outside(spots, {(6, None), (12, (2, 2))}) == set()
    assert outside({(6, None)}, spots) == {(6, None)}


def test_a_body_edit_must_stay_inside_the_function_footprint():
    import numpy as np
    from telepathy.tasks.arc.functions import mutation

    bank = {"a@6": (6, np.ones(2, dtype=np.float32), 0.0, 1.0, (0, 0)),
            "b@6": (6, np.ones(2, dtype=np.float32), 0.0, 1.0, (0, 1))}
    parent = "def fn(strength):\n    write('a@6', strength)\nfn(1.0)"
    mutation(parent, "def fn(strength):\n    write('a@6', 2 * strength)\nfn(1.0)", bank)
    with pytest.raises(ValueError, match="outside the function's footprint: layer 6, cell \\(1, 2\\)"):
        mutation(parent, "def fn(strength):\n    write('b@6', strength)\nfn(1.0)", bank)
