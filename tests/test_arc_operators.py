import json
from random import Random

import numpy as np

from telepathy.programs.vector import compile_program
from telepathy.tasks.arc import regret
from telepathy.tasks.arc.library import Library, promote
from telepathy.tasks.arc.operators import RunContext, make_crossover, make_mutation, make_regret

BANK = {"a@0": (0,), "b@0": (0,)}
PAIR = {"input": [[3, 1]], "output": [[4, 5]]}
PROMPTS = {"function_crossover": "{context}\n{choices}\n{conditions}",
           "function_mutation": "{context}\n{choices}\n{conditions}"}


def settings(**regret_settings):
    return dict(
        run=dict(breed=dict(
            probe=dict(budget=2, strengths=[1.0]),
            regret=dict(dict(budget=2, search=["instructions", "functions"], derive="fit",
                             fit=dict(layer=0, strength=4.0, programs=16, steps=12)), **regret_settings),
            mutation=dict(budget=3),
            crossover=dict(budget=5, conditional=3, writer_interval=4))),
        prompts=PROMPTS, program_tokens=64, temperature=0.5, ban_overlapping_writes=False)


class FakeWriter:
    """Collects the prompts it is given and always returns one fixed reply."""

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate(self, messages, **_):
        self.prompts.append(messages[0]["content"])
        return self.reply

    def generate_batch(self, prompts, *_, **__):
        self.prompts.extend(prompts)
        return [(self.reply, None) for _ in prompts]


def library_with_one():
    library = Library({})
    function = promote("write('a@0', 1.0)", library, BANK, learned_on=1)
    function.labels, function.gains = ["(row *, col *, input 3) → 4 · 6 cells"], {1: 12.0}
    library.add(function)
    return library


def context(library=None, writer=None, bank=None, fit=None, cfg=None):
    library = library if library is not None else Library({})
    return RunContext(demo=1, pair=PAIR, bank=library.bank(bank if bank is not None else BANK), library=library,
                      writer=writer, cfg=cfg or settings(), fit=fit or (lambda need, record: None))


def entry(source, state="[[[3,1]]]", fitness=1.0):
    return dict(source=source, error=None, result={"state": state, "passed": False},
                own={"gain": fitness, "exact": False, "cells": 0.0}, transfer=None, instructions=1.0,
                fitness=fitness)


def record_with(sources, generations=1, labels=None):
    individuals = {f"p{i:05d}": entry(source, fitness=float(-i)) for i, source in enumerate(sources, 1)}
    history = [dict(number=n, proposals=[], survivors=list(individuals), best_watched=0.0)
               for n in range(generations)]
    return dict(id="demo", baseline=entry(""), individuals=individuals, generations=history, labels=labels or {})


def record_at_generation(n, library=None):
    library = library or library_with_one()
    name, = library.functions
    return record_with([library.link(f"{name}(everywhere, 1.0)"), library.link(f"{name}(everywhere, 2.0)")],
                       generations=n)


def regret_bank():
    unit = np.ones(2, dtype=np.float32)
    return {"a@0": (0, unit, 0.0, 1.0), "fit_x@0": (0, unit, 0.0, 1.0, (0, 1))}


def record_with_wrong_cells():
    claim = regret.Claim(None, None, 3, 4, frozenset({(0, 0, 3, 4)}))
    labels = {"a@0@2.0": [{"claims": [regret.claim_json(claim)], "context": None}]}
    return record_with(["write('a@0', 0.5)"], labels=labels)


def test_writer_reply_with_unknown_function_is_invalid():
    ctx = context(library_with_one(), writer=FakeWriter('{"parent": "p00001", "index": 0, '
                                                       '"replacement": "fn_ffffffffffff(everywhere, 1.0)"}'))
    children = make_crossover(ctx)(record_at_generation(4), 5, Random(0))
    assert children[0].source is None and "unknown function" in children[0].details["error"]


def test_writer_prompt_shows_descriptions_not_bodies():
    writer = FakeWriter("{}")
    library = library_with_one()
    make_crossover(context(library, writer=writer))(record_at_generation(4, library), 5, Random(0))
    assert "def " not in writer.prompts[0] and "write(" not in writer.prompts[0]
    name, = library.functions
    assert json.dumps(library.describe(name), ensure_ascii=False) in writer.prompts[0]


def test_writer_reply_is_linked_into_a_program_that_compiles():
    library = library_with_one()
    name, = library.functions
    reply = '{"parents": ["p00001", "p00002"], "calls": [["p00001", 0, 0], ["p00002", 0, 1]]}'
    ctx = context(library, writer=FakeWriter(reply))
    first = make_crossover(ctx)(record_at_generation(4, library), 5, Random(0))[0]
    assert first.details["writer"] and first.parents == ["p00001", "p00002"]
    assert first.source.count(f"def {name}") == 1
    assert [op.name for op in compile_program(first.source, ctx.bank)] == ["a@0", "a@0"]


def test_writer_waits_for_its_generation_and_a_library():
    writer = FakeWriter("{}")
    make_crossover(context(library_with_one(), writer=writer))(record_at_generation(3), 5, Random(0))
    make_crossover(context(Library({}), writer=writer))(record_with(["write('a@0', 1.0)", "write('b@0', 1.0)"], 4),
                                                        5, Random(0))
    assert writer.prompts == []


def test_crossover_of_two_function_parents_takes_calls_from_both():
    library = library_with_one()
    children = make_crossover(context(library))(record_at_generation(3, library), 5, Random(0))
    assert 0 < len(children) <= 5 and all(child.operator == "crossover" for child in children)
    assert all(child.parents == ["p00001", "p00002"] for child in children)
    assert all(compile_program(child.source, library.bank(BANK)) for child in children)


def test_crossover_of_instruction_parents_is_conditional():
    children = make_crossover(context())(record_with(["write('a@0', 1.0)", "write('b@0', 1.0)"]), 5, Random(0))
    assert 0 < len(children) <= 3 and all(child.details.get("mode") == "conditional" for child in children)


def test_mutation_uses_function_edits_for_a_function_parent():
    library = library_with_one()
    name, = library.functions
    children = make_mutation(context(library))(record_at_generation(1, library), 3, Random(0))
    assert 0 < len(children) <= 3 and all(child.operator == "mutation" for child in children)
    assert all(child.parents == ["p00001"] for child in children)
    record = record_at_generation(1, library)
    assert all(child.source != record["individuals"]["p00001"]["source"] for child in children)


def test_mutation_uses_instruction_edits_for_a_plain_parent():
    children = make_mutation(context())(record_with(["write('a@0', 1.0)"]), 3, Random(0))
    assert len(children) == 3 and all("def " not in child.source for child in children)


def test_operators_without_survivors_propose_nothing():
    record = dict(id="demo", baseline=entry(""), individuals={}, generations=[], labels={})
    ctx = context(library_with_one(), bank=regret_bank())
    assert make_regret(ctx)(record, 2, Random(0)) == []
    assert make_mutation(ctx)(record, 3, Random(0)) == []
    assert make_crossover(ctx)(record, 5, Random(0)) == []


def test_regret_has_its_own_budget():
    fitted = []

    def fit(need, record):
        fitted.append(need)
        return ("fit_x@0",), "fitted under 1 programs", 1.0

    children = make_regret(context(bank=regret_bank(), fit=fit))(record_with_wrong_cells(), 2, Random(0))
    assert 0 < len(children) <= 2 and all(c.operator == "regret" for c in children)
    # The 3 -> 4 need matched the labelled instruction, so only the 1 -> 5 need was fitted.
    assert [need.output for need in fitted] == [5]
    assert [child.details["via"] for child in children] == [
        "a@0 at 2.0 (1 cells)", "fit_x@0 and 0 more at 1.0 (fitted under 1 programs)"]
    assert all({"need", "need_cells", "via"} <= set(child.details) for child in children)
    assert all(child.parents == ["p00001"] for child in children)
    assert len(make_regret(context(bank=regret_bank(), fit=fit))(record_with_wrong_cells(), 1, Random(0))) == 1


def test_crossover_keeps_the_functions_a_chosen_function_calls():
    library = library_with_one()
    inner, = library.functions
    outer = promote(f"{inner}(everywhere, 1.0)\nwrite('b@0', 1.0)", library, BANK, learned_on=2)
    library.add(outer)
    record = record_with([library.link(f"{outer.name}(everywhere, 1.0)"), library.link(f"{outer.name}(everywhere, 2.0)")])
    children = make_crossover(context(library))(record, 5, Random(0))
    assert children and all(f"def {inner}" in child.source for child in children)


def test_function_views_read_the_library():
    writer = FakeWriter("{}")
    library = library_with_one()
    name, = library.functions
    cfg = dict(settings(), introspection={"writer": ["function_tests", "effects"]})
    make_crossover(context(library, writer=writer, cfg=cfg))(record_at_generation(4, library), 5, Random(0))
    shortlist = json.loads(writer.prompts[0].split("\n", 1)[0])["shortlist"]
    assert shortlist[0]["function_tests"] == {name: {"learned_on": 1, "exact_on": [], "gains": {"1": 12.0}}}
    assert shortlist[0]["effects"] == {name: ["(row *, col *, input 3) → 4 · 6 cells"]}


def test_regret_proposes_a_function_whose_label_is_the_only_match():
    library = library_with_one()
    name, = library.functions
    claim = regret.Claim(None, None, 3, 4, frozenset({(0, 0, 3, 4)}))
    record = record_with(["write('a@0', 0.5)"], labels={name: [{"claims": [regret.claim_json(claim)], "context": None}]})
    ctx = context(library, bank=regret_bank(), cfg=settings(derive="none"))
    children = make_regret(ctx)(record, 2, Random(0))
    assert len(children) == 1 and children[0].details["via"] == f"{name} (1 cells)"
    assert f"{name}([color == 3 for color in input_color], 1.0)" in children[0].source
    assert compile_program(children[0].source, ctx.bank)
    # With functions left out of the search, nothing matches.
    ctx.cfg["run"]["breed"]["regret"]["search"] = ["instructions"]
    assert make_regret(ctx)(record, 2, Random(0)) == []


def test_writer_sees_no_body_of_a_function_outside_the_library():
    from telepathy.tasks.arc.functions import function_definitions, promote_function

    writer = FakeWriter("{}")
    library = library_with_one()
    own = promote_function("write('b@0', 1.0)")
    own_name, = function_definitions(own)
    name, = library.functions
    record = record_with([own, library.link(f"{name}(everywhere, 1.0)")], generations=4)
    make_crossover(context(library, writer=writer))(record, 5, Random(0))
    prompt = writer.prompts[0]
    assert "def " not in prompt and "write(" not in prompt
    assert f"{own_name}(where: condition, strength: number) · not in library" in prompt


def test_an_invalid_writer_child_uses_a_crossover_slot():
    library = library_with_one()
    ctx = context(library, writer=FakeWriter("not json"))
    children = make_crossover(ctx)(record_at_generation(4, library), 5, Random(0))
    assert children[0].source is None and len(children) == 5


def test_crossover_of_a_function_parent_and_an_instruction_parent_takes_calls_from_both():
    library = library_with_one()
    name, = library.functions
    record = record_with([library.link(f"{name}(everywhere, 1.0)"), "write('b@0', 1.0)"], generations=3)
    children = make_crossover(context(library))(record, 5, Random(0))
    assert children
    for child in children:
        assert name in child.source and "b@0" in child.source
        compile_program(child.source, library.bank(BANK))
