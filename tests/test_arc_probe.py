import json

from telepathy.programs.vector import compile_program
from telepathy.tasks.arc import regret
from telepathy.tasks.arc.library import Library, promote
from telepathy.tasks.arc.probe import label, least_known, make_probe, record_labels, seed_children

import random

BANK = {"demo_1_cell_1_1@6": (6, None, 0, 1, (0, 0)), "demo_1_cell_1_2@6": (6, None, 0, 1, (0, 1))}


def test_least_known_puts_untried_before_tried():
    record = {"labels": {"demo_1_cell_1_1@6@1.0": [{"claims": [], "context": None}]}}
    order = least_known(record, BANK, Library({}), demo=1)
    assert order[0][0] == "demo_1_cell_1_2@6"


def test_least_known_prefers_fewer_strengths_then_disagreement():
    entry = [{"claims": [], "context": None}]
    record = {"labels": {"demo_1_cell_1_1@6@1.0": entry, "demo_1_cell_1_1@6@2.0": entry,
                         "demo_1_cell_1_2@6@1.0": entry}}
    order = least_known(record, BANK, Library({}), demo=1, strengths=(1.0, 2.0))
    assert order[0] == ("demo_1_cell_1_2@6", 2.0)
    disagree = [{"claims": [], "context": None}, {"claims": [[0, 0, 1, 2, [[0, 0, 1, 2]]]], "context": "p00001"}]
    record = {"labels": {"demo_1_cell_1_1@6@1.0": entry, "demo_1_cell_1_2@6@1.0": disagree}}
    assert least_known(record, BANK, Library({}), demo=1)[0][0] == "demo_1_cell_1_2@6"


def test_seed_children_add_one_call_per_library_function():
    bank = {"a@0": (0,)}
    library = Library({})
    fn = promote("write('a@0', 1.0)", library, bank, learned_on=1)
    library.add(fn)
    children = seed_children(bank, 1, [1.0], library)
    last = children[-1]
    assert fn.name in last.source and "(everywhere, 1.0)" in last.source
    assert last.operator == "probe" and last.details == {"probe_key": fn.name}
    assert compile_program(last.source, bank)


def test_seed_children_label_single_writes_only():
    children = seed_children(BANK, 1, [1.0], Library({}))
    assert [c.details.get("probe_key") for c in children] == ["demo_1_cell_1_1@6@1.0", "demo_1_cell_1_2@6@1.0", None]


def test_label_names_what_changed_from_the_parent():
    claims = label([[3, 1]], [[4, 1]], [[3, 1]], generalizing=True)
    assert [regret.describe(regret.claim_from_json(c)) for c in claims] == ["(row 1, col 1, input 3) → 4 · 1 cell"]
    assert label([[3, 1]], None, [[3, 1]], generalizing=True) == []


def entry(grid, source="", parents=()):
    return {"source": source, "result": {"state": json.dumps([grid])}, "parents": list(parents)}


def test_record_labels_compare_to_baseline_then_parent():
    record = {"baseline": entry([[3, 1]]), "individuals": {"p1": entry([[4, 1]]), "p2": entry([[4, 2]])}}
    generation = {"proposals": [
        {"operator": "probe", "parents": [], "status": "evaluated", "child": "p1", "probe_key": "x@6@1.0"},
        {"operator": "probe", "parents": ["p1"], "status": "evaluated", "child": "p2", "probe_key": "y@6@1.0"},
        {"operator": "probe", "parents": [], "status": "cached", "child": "p1", "probe_key": "z"}]}
    record_labels(record, generation, [[3, 1]], generalizing=True)
    assert set(record["labels"]) == {"x@6@1.0", "y@6@1.0"}
    assert record["labels"]["x@6@1.0"][0]["context"] is None
    second = record["labels"]["y@6@1.0"][0]
    assert second["context"] == "p1" and len(second["claims"]) == 1 and second["claims"][0][3] == 2


def test_make_probe_adds_least_known_to_the_best_survivor_and_skips_overlap():
    record = {"labels": {}, "baseline": {}, "individuals": {"p1": {"source": "write('demo_1_cell_1_1@6', 1.0)"}},
              "generations": [{"survivors": ["p1"]}]}
    probe = make_probe(BANK, Library({}), 1, [1.0], [[0, 0]])
    children = probe(record, 2, random.Random(0))
    assert [c.source for c in children] == [
        "write('demo_1_cell_1_1@6', 1.0)\nwrite('demo_1_cell_1_2@6', 1.0)"]
    assert children[0].operator == "probe" and children[0].parents == ["p1"]
    assert children[0].details == {"probe_key": "demo_1_cell_1_2@6@1.0"}
    same = {"labels": {}, "baseline": {}, "individuals": {}, "generations": []}
    two_at_one_site = {"demo_1_a@6": (6, None, 0, 1, (0, 0)), "demo_1_b@6": (6, None, 0, 1, (0, 0))}
    children = make_probe(two_at_one_site, Library({}), 1, [1.0], [[0]])(same, 2, random.Random(0))
    assert [c.source for c in children] == ["write('demo_1_a@6', 1.0)", "write('demo_1_b@6', 1.0)"]


COLORS = {"demo_1_color_3_to_4@12": (12, None, 0, 1), "demo_1_color_5_to_6@12": (12, None, 0, 1)}


def test_color_direction_seed_gets_a_key_and_probe_builds_the_same_program():
    seeds = seed_children(COLORS, 1, [1], Library({}))
    single = [c for c in seeds if "\n" not in c.source]
    assert [c.details["probe_key"] for c in single] == ["demo_1_color_3_to_4@12@1.0", "demo_1_color_5_to_6@12@1.0"][:len(single)]
    assert all(c.details.get("probe_key") for c in single) and single
    probe = make_probe(COLORS, Library({}), 1, [1], [[0]], write_once=False)
    empty = {"labels": {}, "baseline": {}, "individuals": {}, "generations": []}
    built = {c.details["probe_key"]: c.source for c in probe(empty, None, random.Random(0))}
    for child in single:
        assert built[child.details["probe_key"]] == child.source


def test_least_known_lists_a_fitted_direction_by_its_real_name():
    from telepathy.tasks.arc.regret import Claim, fitted_name, is_fitted_name

    need = Claim(0, 0, None, 5, frozenset({(0, 0, 1, 5)}))
    fitted = fitted_name("run1_3", need, 6, (0, 1))
    assert is_fitted_name(fitted)
    assert not is_fitted_name("demo_1_cell_1_1@6") and not is_fitted_name("fn_abc")
    bank = dict(BANK, **{fitted: (6, None, 0, 1, (0, 1)), "demo_2_cell_1_1@6": (6, None, 0, 1, (0, 0))})
    names = {name for name, _ in least_known({}, bank, Library({}), demo=1)}
    assert fitted in names and "demo_2_cell_1_1@6" not in names
    # A fitted direction the run's bank does not hold is never probed.
    assert fitted not in {name for name, _ in least_known({}, BANK, Library({}), demo=1)}


def test_probe_children_have_the_normalized_source():
    import ast

    # A survivor written with double quotes: the probe child must not keep that spelling.
    record = {"labels": {}, "baseline": {}, "individuals": {"p1": {"source": 'write("demo_1_cell_1_1@6", 1.0)'}},
              "generations": [{"survivors": ["p1"]}]}
    children = make_probe(BANK, Library({}), 1, [1.0], [[0, 0]])(record, 2, random.Random(0))
    assert [c.source for c in children] == ["write('demo_1_cell_1_1@6', 1.0)\nwrite('demo_1_cell_1_2@6', 1.0)"]
    seeds = seed_children(BANK, 1, [1.0], Library({}))
    assert all(c.source == ast.unparse(ast.parse(c.source)) for c in [*children, *seeds])
