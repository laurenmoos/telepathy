import json
from types import SimpleNamespace

import pytest

from telepathy.tasks.arc import curriculum_utils, evaluation
from telepathy.tasks.arc.curriculum_utils import ArcRunner
from telepathy.tasks.arc.library import Library


# Each demo's grids carry the demo number, so a scored task tells which demos it holds.
DEMOS = [{"input": [[demo]], "output": [[demo]]} for demo in (1, 2, 3, 4)]
LOGPROB = {None: -2.0, "gains": -1.0, "loses": -3.0}


def logprob(code):
    return LOGPROB.get(code, -3.0)


class FakeProblem:
    def __init__(self, name, puzzle):
        self.name, self.puzzle = name, puzzle

    def verify(self, rows):
        for row in rows:
            row.setdefault("error", None)
            row["result"] = dict(state=json.dumps([[[1]]]), passed=row["code"] == "gains",
                                 demonstration_accuracy=1.0 if row["code"] == "gains" else 0.0, diagnostic="")
        return rows


def demos_in(task):
    return [pair["output"][0][0] for pair in [*task["train"], *task["test"]]]


def score_block(**changes):
    """The bundled run.score block, with `changes` applied. Parsimony changes go in `parsimony`."""
    parsimony = {"measure": "instructions", "reuse_discount": True, **changes.pop("parsimony", {})}
    return dict(dict(transfer=True, transfer_needs_own_gain=True, crowding="same_grid"), parsimony=parsimony,
                **changes)


@pytest.fixture
def fake_runner(monkeypatch, tmp_path):
    runner = ArcRunner.__new__(ArcRunner)
    runner.name, runner.demos, runner.held_out = "toy", DEMOS, 4
    runner.cfg = dict(batch_size=4, run=dict(score=score_block()))
    runner.prover, runner.profile = None, SimpleNamespace(call=lambda label, fn, *args, **kw: fn(*args, **kw))
    runner.state, runner.save = {}, lambda: None
    runner.init_bank, runner.fitted = {}, {}
    runner.path = tmp_path / "evolution.json"
    runner.libraries, runner.transfer_baselines = {}, {}
    runner.isolated = lambda demo: FakeProblem(f"toy/demo-{demo}", {"train": [], "test": [DEMOS[demo - 1]]})
    runner.problem = lambda name, task: FakeProblem(name, task)
    runner.scored_tasks, runner.scored_codes = [], []

    def isolated_rollouts(prover, problem, codes, bank, cfg, scales=None):
        return [dict(code=code, proof="", error=None, write_lines=[],
                     target_score=dict(logprob=logprob(code), tokens=5, error=None, exact=code == "gains"))
                for code in codes]

    def score_arc_target(live, problem, codes, bank, cfg, scales=None):
        runner.scored_tasks.append(demos_in(problem.puzzle))
        runner.scored_codes.append(list(codes))
        return [dict(logprob=logprob(code), tokens=3, error=None, exact=code == "gains", write_lines=[])
                for code in codes]

    monkeypatch.setattr(curriculum_utils, "isolated_rollouts", isolated_rollouts)
    monkeypatch.setattr(evaluation, "score_arc_target", score_arc_target)
    return runner


def test_transfer_is_scored_only_for_children_that_gain_at_home(fake_runner):
    evaluate = fake_runner.evaluate_own(1, Library({}), folded=[1, 2, 3])
    gaining, losing = evaluate(["gains", "loses"])
    assert set(gaining["transfer"]) == {2, 3} and losing["transfer"] is None
    assert all(4 not in task_demos for task_demos in fake_runner.scored_tasks)


def test_own_and_transfer_gains_are_whole_grid_nats_against_the_unsteered_model(fake_runner):
    evaluate = fake_runner.evaluate_own(1, Library({}), folded=[1, 2, 3])
    gaining, losing = evaluate(["gains", "loses"])
    assert gaining["own"] == {"gain": pytest.approx(5.0), "exact": True, "cells": 1.0}
    assert losing["own"] == {"gain": pytest.approx(-5.0), "exact": False, "cells": 0.0}
    assert gaining["transfer"] == {2: {"gain": pytest.approx(3.0), "exact": True},
                                   3: {"gain": pytest.approx(3.0), "exact": True}}
    assert gaining["error"] is None and gaining["source"] == "gains" and gaining["instructions"] == 0.0
    # Each other demo is scored with the remaining folded demos as context, never its own pair.
    assert sorted(map(sorted, fake_runner.scored_tasks)) == [[1, 2, 3], [1, 2, 3]]
    # The unsteered score per demo is cached: a second batch does not score it again.
    assert fake_runner.scored_codes == [[None, "gains"], [None, "gains"]]
    evaluate(["gains"])
    assert fake_runner.scored_codes[2:] == [["gains"], ["gains"]]


def test_baseline_is_cached_in_the_trace_state(fake_runner):
    first = fake_runner.baseline(2)
    assert first["result"]["demonstration_logprob"]["mean"] == -2.0
    assert fake_runner.state["baselines"]["2"] is first
    assert fake_runner.baseline(2) is first


def test_transfer_error_scores_minus_a_billion(fake_runner, monkeypatch):
    def broken(live, problem, codes, bank, cfg, scales=None):
        return [dict(logprob=-2.0 if code is None else float("nan"), tokens=3, error=None, exact=False,
                     write_lines=[]) for code in codes]

    monkeypatch.setattr(evaluation, "score_arc_target", broken)
    gaining, = fake_runner.evaluate_own(1, Library({}), folded=[1, 2])(["gains"])
    assert gaining["transfer"] == {2: {"gain": -1e9, "exact": False}}


def test_held_out_demo_in_folded_is_refused(fake_runner):
    with pytest.raises(ValueError, match="held-out"):
        fake_runner.evaluate_own(1, Library({}), folded=[1, 4])


def test_score_rows_report_exact_when_every_target_token_is_the_argmax():
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    pytest.importorskip("mlx_lm", exc_type=ImportError)
    from telepathy.finetune.rollout import score_target_tokens
    from telepathy.model.forward import forward_batch
    from test_forward import Toy

    mx.random.seed(0)
    prover = SimpleNamespace(model=Toy(), tok=None)
    prompt = [1, 2, 3]
    greedy = list(prompt)
    for _ in range(4):
        greedy.append(int(mx.argmax(forward_batch(prover.model, [greedy])[0, -1]).item()))
    target = greedy[len(prompt):]
    wrong = target[:-1] + [(target[-1] + 1) % 11]
    exact, = score_target_tokens(prover, prompt, target, [None], {}, 0, len(prompt), 1)
    near, = score_target_tokens(prover, prompt, wrong, [None], {}, 0, len(prompt), 1)
    assert exact["exact"] is True and near["exact"] is False


def fit_once(monkeypatch, calls):
    import numpy as np

    def fit(prover, problem, record, need, settings, bank, batch):
        calls.append(problem.name)
        return dict(layer=3, unit=np.ones(4, dtype=np.float32), norm=2.0, sites=[(0, 0)], programs=1, strength=4.0,
                    history=[1.0, 0.5], seconds=0.0)

    monkeypatch.setattr(curriculum_utils, "fit_need_direction", fit)


def need():
    from telepathy.tasks.arc.regret import Claim

    return Claim(0, 0, None, 5, frozenset({(0, 0, 1, 5)}))


def test_a_fitted_direction_joins_only_its_own_runs_bank_and_is_cached_by_run_and_need(fake_runner, monkeypatch):
    calls = []
    fit_once(monkeypatch, calls)
    names, note, strength = fake_runner.fit_need((1,), {}, need(), {})
    assert fake_runner.fit_need((1,), {}, need(), {})[0] == names and calls == ["toy/demo-1"]
    assert all(name.startswith("fit_run1_") for name in names) and strength == 4.0
    assert set(names) <= set(fake_runner.bank(Library({}), (1,)))


def test_a_run_sees_a_fitted_direction_of_another_run_only_through_a_promoted_function(fake_runner, monkeypatch):
    from telepathy.tasks.arc.library import Function

    calls = []
    fit_once(monkeypatch, calls)
    names, _, _ = fake_runner.fit_need((1,), {}, need(), {})
    # Run (2,) has an empty library; run (1, 2) has a library without the fitted direction.
    assert not set(names) & set(fake_runner.bank(Library({}), (2,)))
    assert not set(names) & set(fake_runner.bank(Library({}), (1, 2)))
    own = fake_runner.bank(Library({}), (1,))
    carrier = Function("fn_a", f"def fn_a(where, strength):\n    write({names[0]!r}, strength)", [], [], 1,
                       directions={name: own[name] for name in names})
    assert set(names) <= set(fake_runner.bank(Library({"fn_a": carrier}), (1, 2)))
    # The same need in run (2,) gets a new fit with a different name.
    second, _, _ = fake_runner.fit_need((2,), {}, need(), {})
    assert calls == ["toy/demo-1", "toy/demo-2"] and not set(second) & set(names)


def test_a_resumed_runner_reloads_each_runs_own_fits(fake_runner, monkeypatch):
    calls = []
    fit_once(monkeypatch, calls)
    names, _, _ = fake_runner.fit_need((1,), {}, need(), {})
    fake_runner.fitted = {}           # a new process: nothing in memory but the trace state and the files
    assert set(names) <= set(fake_runner.bank(Library({}), (1,)))
    assert fake_runner.fit_need((1,), {}, need(), {})[0] == names and calls == ["toy/demo-1"]
    assert not set(names) & set(fake_runner.bank(Library({}), (2,)))


def test_instructions_discount_a_function_by_the_other_folded_demos_it_helps(fake_runner):
    from telepathy.tasks.arc.library import Function

    body = "def fn_a(where: Cells):\n    write('d', 1.0)"
    helper = Function("fn_a", body, [("where", "cells")], [], learned_on=2, gains={1: 0.5, 3: 2.0, 4: 9.0})
    source = body + "\nfn_a(everywhere)"
    entry, = fake_runner.evaluate_own(1, Library({"fn_a": helper}), folded=[1, 2, 3])([source])
    # The body's one write is shared by 1 + 2 helped demos (1 and 3); demo 4 is not folded. The call costs 1.
    assert entry["instructions"] == pytest.approx(1 + 1 / 3)


def test_rollout_returns_one_row_per_source_with_gain_against_the_unsteered_model(fake_runner, monkeypatch):
    def generate(prover, problem, codes, bank, cfg, scales=None):
        return [dict(code=code, proof="", error=None, target_score=dict(logprob=logprob(code), tokens=2, error=None))
                for code in codes]

    monkeypatch.setattr(evaluation, "generate_arc_scored_rollouts", generate)
    row, = fake_runner.rollout(["gains"], {"train": DEMOS[:2], "test": [DEMOS[2]]})
    assert row["code"] == "gains" and row["result"]["demonstration_logprob"]["total_gain"] == pytest.approx(2.0)


def test_baseline_and_evaluate_own_refuse_the_held_out_demo(fake_runner):
    with pytest.raises(ValueError, match="held-out"):
        fake_runner.baseline(4)
    with pytest.raises(ValueError, match="held-out"):
        fake_runner.evaluate_own(4, Library({}), folded=[1, 2, 3])


def helped_function_program():
    from telepathy.tasks.arc.library import Function

    body = "def fn_a(where: Cells):\n    write('d', 1.0)"
    helper = Function("fn_a", body, [("where", "cells")], [], learned_on=2, gains={1: 0.5, 3: 2.0, 4: 9.0})
    return Library({"fn_a": helper}), body + "\nfn_a(everywhere)"


def test_parsimony_measure_none_gives_a_size_of_zero(fake_runner):
    library, source = helped_function_program()
    entry, = fake_runner.evaluate_own(1, library, folded=[1, 2, 3],
                                      score=score_block(parsimony=dict(measure="none")))([source])
    assert entry["instructions"] == 0.0


def test_no_reuse_discount_charges_a_function_body_in_full(fake_runner):
    library, source = helped_function_program()
    entry, = fake_runner.evaluate_own(1, library, folded=[1, 2, 3],
                                      score=score_block(parsimony=dict(reuse_discount=False)))([source])
    assert entry["instructions"] == pytest.approx(2.0)


def test_transfer_off_scores_no_transfer(fake_runner):
    gaining, losing = fake_runner.evaluate_own(1, Library({}), folded=[1, 2, 3],
                                               score=score_block(transfer=False))(["gains", "loses"])
    assert gaining["transfer"] is None and losing["transfer"] is None
    assert fake_runner.scored_tasks == []


def test_transfer_without_own_gain_scores_every_child_without_an_error(fake_runner):
    gaining, losing = fake_runner.evaluate_own(1, Library({}), folded=[1, 2, 3],
                                               score=score_block(transfer_needs_own_gain=False))(["gains", "loses"])
    assert set(gaining["transfer"]) == {2, 3} and set(losing["transfer"]) == {2, 3}


class CharTokenizer:
    """One token per character, with the character's code as its id."""

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
        return {"input_ids": [ord(char) for char in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def decode(self, ids):
        return "".join(map(chr, ids))


def loop_entry(source, *, fitness, exact=False, error=None, state="[[[1]]]"):
    """An entry in the shape `own_entry` and the loop make: no active_writes."""
    return dict(source=source, error=error, result=dict(state=state), write_lines=[],
                own=dict(gain=fitness, exact=exact, cells=0.0), transfer=None, instructions=0.0,
                components={"own": fitness}, fitness=fitness)


def test_fit_need_direction_orders_loop_entries_by_the_loops_own_rank(monkeypatch):
    import numpy as np
    from telepathy.instructions import fit

    seen = []

    def states_at(model, batches, hook_for, sequence, layer, positions):
        seen.extend(source for batch in batches for source in batch)
        states = np.zeros((1, len(positions), 4), dtype=np.float32)
        states[:, 0] = 1.0
        return states

    monkeypatch.setattr(fit, "states_at", states_at)
    monkeypatch.setattr(fit, "fit_direction", lambda *args, **kwargs: (np.ones(4, dtype=np.float32), [1.0, 0.5]))
    problem = SimpleNamespace(puzzle={"test": [{"input": [[1, 2]], "output": [[5, 2]]}]}, bare_output=True,
                              ids=[1, 2, 3], first=3, output_context=lambda reply: (None, -1))
    prover = SimpleNamespace(tok=CharTokenizer(), model=None)
    record = {"individuals": {
        "p00001": loop_entry("high", fitness=5.0),
        "p00002": loop_entry("exact", fitness=1.0, exact=True),
        "p00003": loop_entry("broken", fitness=9.0, error="boom"),
        "p00004": loop_entry("middle", fitness=3.0),
    }}
    fitted = curriculum_utils.fit_need_direction(prover, problem, record, need(), {"programs": 16}, {}, 8)
    assert seen == ["exact", "high", "middle"]
    assert fitted["programs"] == 3
