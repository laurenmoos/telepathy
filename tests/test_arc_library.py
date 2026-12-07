import pytest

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


def test_promoting_a_program_that_matches_a_library_function_finds_it():
    lib, fn = library_with_one()
    again = promote("write('a@0', 1.0)", lib, BANK, learned_on=3)
    assert again.name == fn.name and again.definition == fn.definition and again.calls == []


def test_promoted_call_gets_the_condition_and_scaled_number_and_kinds():
    lib, fn = library_with_one()
    outer = promote(f"{fn.name}([c == 3 for c in input_color], 2.0)", lib, BANK, learned_on=2)
    assert outer.calls == [fn.name]
    assert outer.parameters == [("where", "condition"), ("strength", "number")]
    assert "strength * 2.0" in outer.definition
    assert "[c == 3 for c in input_color]" in outer.definition and "where" in outer.definition.split("\n")[1]
    lib.add(outer)
    wrapper = promote(f"{outer.name}(everywhere, 1.0)", lib, BANK, learned_on=3)
    assert wrapper.parameters == outer.parameters and wrapper.calls == [outer.name]


def test_a_fitted_direction_survives_a_json_round_trip():
    import json

    import numpy as np

    unit = np.array([0.5, -1.0], dtype=np.float32)
    function = Function("fn_a", "def fn_a(where, strength):\n    write('d', strength)", [], [], 1,
                        directions={"d": (27, unit, 0.0, 2.0, (0, 1))}, direction_labels={"d": "fitted"})
    text = json.dumps(Library({"fn_a": function}).to_json(), allow_nan=False)
    layer, restored, mean, norm, site = Library.from_json(json.loads(text)).functions["fn_a"].directions["d"]
    assert (layer, mean, norm, site) == (27, 0.0, 2.0, (0, 1))
    assert restored.dtype == np.float32 and restored.tolist() == unit.tolist()


def test_promote_carries_the_directions_a_function_reads_as_well_as_writes():
    bank = {"a@0": (0, None, 0.0, 1.0, (0, 0)), "b@0": (0, None, 0.0, 1.0, (0, 0)), "c@0": (0, None, 0.0, 1.0, (0, 0))}
    source = "gate = [value <= 0.5 for value in read('b@0')]\nwrite('a@0', [1.0 if flag else 0 for flag in gate])"
    function = promote(source, Library({}), bank, learned_on=1)
    assert set(function.directions) == {"a@0", "b@0"}
