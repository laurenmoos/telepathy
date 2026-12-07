import json
import re
from collections import Counter

import pytest

from telepathy.finetune import evolution
from telepathy.finetune.evolution_config import resolve_pipeline
from telepathy.tasks.arc.curriculum import run_curriculum
from telepathy.tasks.arc.curriculum_utils import IsolatedCopyProblem, is_identity_baseline, isolated_prompt
from telepathy.tasks.arc.eval_stage import finalists, practice
from telepathy.tasks.arc.fitness import genotype_summary
from telepathy.tasks.arc.library import Function, Library
from telepathy.tasks.arc.regret import fitted_name
from telepathy.tasks.arc.reporting import round_summary
from telepathy.tasks.arc.task import grade

HELD_OUT = {"input": [[0]], "output": [[7]]}     # 7 marks the held-out output
TEST = {"input": [[0]], "output": [[9]]}


def puzzle_with(count):
    """Folded demo d outputs [[d]]; the last demo is the held-out one."""
    train = [{"input": [[0]], "output": [[demo]]} for demo in range(1, count)]
    return {"train": [*train, HELD_OUT], "test": [TEST]}


def settings(generations=2):
    _, _, cfg = resolve_pipeline(None, {"task": "arc"})
    run = dict(cfg["run"], stop=dict(generations=generations, patience=3, min_gain=0.5))
    return dict(seed=0, ban_overlapping_writes=False, annotation={}, run=run, eval=cfg["eval"])


class FakeRunner:
    """Scores programs by length and records every grid it is handed, in call order."""

    def __init__(self, puzzle, trace=None):
        self.name, self.demos = "toy", puzzle["train"]
        self.held_out = len(self.demos)
        self.trace = trace if trace is not None else {"problems": []}
        self.writer = None
        self.init_bank = {f"demo_{demo}_cell_1_1@6": (6, None, 0, 1, (0, 0)) for demo in range(1, self.held_out)}
        self.fitted = {}                    # run key -> (bank, labels) of directions fitted in that run
        self.calls = []
        self.reports = []
        self.evaluate_calls = Counter()
        self.batches = Counter()            # run key -> evaluated batches
        self.sources = {}                   # run key -> every source evaluated in that run

    def seen(self, method, pairs):
        self.calls.append((method, json.dumps(pairs)))

    def seed_model(self, seed):
        pass

    def report(self, stage, summary):
        self.reports.append((stage, summary["text"]))

    def fitted_for(self, run):
        return self.fitted.setdefault(tuple(run), ({}, {}))

    def bank(self, library, run=None):
        return library.bank(self.init_bank) | (self.fitted_for(run)[0] if run else {})

    def baseline(self, demo):
        assert demo != self.held_out
        self.seen("baseline", [self.demos[demo - 1]])
        return dict(source=None, error=None, write_lines=[],
                    result=dict(state=json.dumps([[[0]]]), passed=False, demonstration_accuracy=0.0,
                                demonstration_logprob=dict(mean=-2.0, total_gain=0.0)))

    def evaluate_own(self, demo, library, folded, *, run):
        assert demo != self.held_out and self.held_out not in folded and run[-1] == demo
        self.seen("evaluate_own", [self.demos[other - 1] for other in folded])
        self.evaluate_calls[demo] += 1
        others = [other for other in folded if other != demo]

        def evaluate(sources):
            self.batches[run] += 1
            bank = self.bank(library, run)
            entries = []
            for source in sources:
                # As the compiler would: every direction read or written must be in this run's bank.
                assert set(re.findall(r"(?:read|write)\('([^']+)'", source)) <= set(bank), source
                self.sources.setdefault(run, []).append(source)
                gain = len(source) / 10
                entries.append(dict(
                    source=source, error=None, write_lines=[1], instructions=1.0,
                    result=dict(state=json.dumps([[[len(source) % 6]]]), passed=False, demonstration_accuracy=0.0),
                    own=dict(gain=gain, exact=False, cells=0.0),
                    transfer={other: dict(gain=gain / 2, exact=False) for other in others}))
            return entries

        return evaluate

    def fit_need(self, run, record, need, settings):
        bank, labels = self.fitted_for(run)
        name = fitted_name(f"run{'_'.join(map(str, run))}_{len(bank)}", need, 6, (0, 0))
        bank[name], labels[name] = (6, None, 0, 1, (0, 0)), f"fitted in run {run}"
        return (name,), "fitted", 1.0

    def rollout(self, sources, task, library=None, *, include_unsteered=False):
        self.seen("rollout", task)

        def row(source):
            size = len(source) if source else 0
            return dict(source=source, error=None, result=dict(
                state=json.dumps([[[size % 6]]]), passed=False, demonstration_accuracy=(size % 5) / 5,
                demonstration_logprob=dict(total_gain=size / 100)))

        rows = [row(None), *map(row, sources)]
        return rows if include_unsteered else rows[1:]


def run(puzzle, runner, state, save=lambda: None):
    return run_curriculum(puzzle, state, runner, settings(), save=save)


def test_held_out_output_is_read_only_by_practice():
    puzzle = puzzle_with(4)
    runner, state = FakeRunner(puzzle), {}
    run(puzzle, runner, state)
    practice_at = next(i for i, (method, grids) in enumerate(runner.calls)
                       if method == "rollout" and json.loads(grids)["test"] == [HELD_OUT])
    assert all("[[7]]" not in grids for _, grids in runner.calls[:practice_at])
    assert json.loads(runner.calls[practice_at][1])["train"] == puzzle["train"][:3]
    # The final test sees every demo, the held-out one included, as context.
    assert json.loads(runner.calls[-1][1]) == {"train": puzzle["train"], "test": [TEST]}
    assert set(state["runs"]) == {"1", "1-2", "1-3", "2", "2-3"}
    assert {record["id"] for record in runner.trace["problems"]} == {
        "toy/run-1", "toy/run-1-2", "toy/run-1-3", "toy/run-2", "toy/run-2-3"}


def test_two_and_three_demo_puzzles_finish():
    for count, keys in ((2, {"1"}), (3, {"1", "2"})):
        puzzle = puzzle_with(count)
        runner, state = FakeRunner(puzzle), {}
        final = run(puzzle, runner, state)
        assert set(state["runs"]) == keys
        assert final is state["final_evaluation"]
        assert set(final) >= {"program", "baseline", "steered", "summary", "examples"}
        assert final["program"] == state["practice"]["winner"]
        json.dumps(state, allow_nan=False)


def test_a_run_starts_with_the_library_of_its_prefix_runs():
    puzzle = puzzle_with(4)
    runner, state = FakeRunner(puzzle), {}
    run(puzzle, runner, state)
    first = Library.from_json(state["runs"]["1"]["library"])
    assert first.functions and all(function.learned_on == 1 for function in first.functions.values())
    # Each promoted function ran on the other folded demos and carries a gain for each.
    assert all(set(function.gains) == {1, 2, 3} for function in first.functions.values())
    record = next(record for record in runner.trace["problems"] if record["id"] == "toy/run-1-2")
    seeds = [proposal for proposal in record["generations"][0]["proposals"]
             if proposal.get("probe_key") in first.functions]
    assert {proposal["probe_key"] for proposal in seeds} == set(first.functions)
    record = next(record for record in runner.trace["problems"] if record["id"] == "toy/run-2")
    assert not any(proposal.get("probe_key", "").startswith("fn_")
                   for proposal in record["generations"][0]["proposals"])


def test_resume_skips_finished_runs_and_continues_the_open_one():
    puzzle = puzzle_with(4)
    reference, reference_state = FakeRunner(puzzle), {}
    run(puzzle, reference, reference_state)

    runner, state = FakeRunner(puzzle), {}
    disk, failed = {}, []

    def save():
        record = next((record for record in runner.trace["problems"] if record["id"] == "toy/run-1-3"), None)
        # Fail on the save after generation 2 is appended: generations 0 and 1 are on disk.
        if record is not None and len(record["generations"]) == 3 and not failed:
            failed.append(True)
            raise RuntimeError("interrupted")
        disk["saved"] = json.dumps(dict(state=state, trace=runner.trace, fitted={
            "-".join(map(str, key)): value for key, value in runner.fitted.items()}))

    with pytest.raises(RuntimeError, match="interrupted"):
        run(puzzle, runner, state, save)
    saved = json.loads(disk["saved"])
    assert set(saved["state"]["runs"]) == {"1", "1-2"}
    open_record = next(record for record in saved["trace"]["problems"] if record["id"] == "toy/run-1-3")
    assert [generation["number"] for generation in open_record["generations"]] == [0, 1]

    resumed = FakeRunner(puzzle, saved["trace"])
    resumed.fitted = {tuple(map(int, key.split("-"))): tuple(value) for key, value in saved["fitted"].items()}
    run(puzzle, resumed, saved["state"])
    assert runner.evaluate_calls[1] == 1 and resumed.evaluate_calls[1] == 0
    # The open run continues at generation 2: one more batch, and no generation number twice.
    assert resumed.batches[(1, 3)] == 1
    by_id = {record["id"]: record for record in resumed.trace["problems"]}
    expected = {record["id"]: record for record in reference.trace["problems"]}
    assert [generation["number"] for generation in by_id["toy/run-1-3"]["generations"]] == [0, 1, 2]
    assert by_id["toy/run-1-3"]["individuals"].keys() == expected["toy/run-1-3"]["individuals"].keys()
    assert saved["state"]["final_evaluation"]["program"] == reference_state["final_evaluation"]["program"]

    calls = len(resumed.calls)
    run(puzzle, resumed, saved["state"])
    assert len(resumed.calls) == calls


def test_a_direction_fitted_in_one_run_reaches_another_only_through_the_library():
    puzzle = puzzle_with(4)
    runner, state = FakeRunner(puzzle), {}
    cfg = settings()
    # With no labels to match, regret fits a direction for each need.
    cfg["run"]["breed"] = dict(cfg["run"]["breed"], regret=dict(cfg["run"]["breed"]["regret"], search=[]))
    run_curriculum(puzzle, state, runner, cfg, save=lambda: None)
    assert runner.fitted[(1,)][0], "run (1,) fitted no direction, so this test checks nothing"
    library = Library.from_json(state["runs"]["1"]["library"])
    carried = {name for function in library.functions.values() for name in function.directions}
    assert carried and carried <= set(runner.fitted[(1,)][0])
    for key, sources in runner.sources.items():
        written = {name for source in sources for name in re.findall(r"(?:read|write)\('([^']+)'", source)}
        from_run_1 = {name for name in written if re.match(r"fit_run1_\d+_r", name)}
        if key == (1,):
            continue
        if key[0] != 1:
            assert not from_run_1, key            # runs (2,) and (2, 3) never see run (1,)'s fits
        else:
            assert from_run_1 <= carried, key     # runs (1, 2) and (1, 3) see them only through the library
    # Probe labels a fitted direction in a later generation of the run that fitted it.
    labelled = {key.rsplit("@", 1)[0] for record in runner.trace["problems"] for key in record["labels"]}
    assert labelled & set(runner.fitted[(1,)][0])


def test_a_survivor_that_fails_to_promote_is_skipped_and_reported(monkeypatch):
    from telepathy.tasks.arc import curriculum

    real, failed = curriculum.promote, []

    def promote(source, library, bank, *, learned_on):
        if not failed:
            failed.append(source)
            raise ValueError("steering program is too long")
        return real(source, library, bank, learned_on=learned_on)

    monkeypatch.setattr(curriculum, "promote", promote)
    puzzle = puzzle_with(3)
    runner, state = FakeRunner(puzzle), {}
    run(puzzle, runner, state)
    assert "final_evaluation" in state and state["runs"]["1"]["library"]["functions"]
    assert any("steering program is too long" in text for _, text in runner.reports)


def function(name, learned_on, gains):
    return Function(name, f"def {name}(where, strength):\n    write('a', strength)", [], [], learned_on, gains=gains)


def test_finalists_rank_by_gain_on_other_demos():
    library = Library({
        "fn_a": function("fn_a", 1, {1: 100.0, 2: 1.0}),
        "fn_b": function("fn_b", 2, {2: 0.0, 1: 3.0, 3: 1.0}),
        "fn_c": function("fn_c", 1, {1: 5.0}),
        "fn_d": function("fn_d", 1, {2: 2.0}),
    })
    assert finalists(library, 3) == ["fn_b", "fn_d", "fn_a"]
    assert finalists(library, 10) == ["fn_b", "fn_d", "fn_a", "fn_c"]


def test_practice_picks_by_exact_then_cells_then_transfer_gain():
    library = Library({
        "fn_a": function("fn_a", 1, {2: 5.0}),
        "fn_b": function("fn_b", 1, {2: 1.0}),
        "fn_c": function("fn_c", 1, {2: 3.0}),
    })
    results = {"fn_a": (False, 0.5), "fn_b": (False, 0.9), "fn_c": (False, 0.9)}

    def rollout(sources):
        rows = []
        for source in sources:
            name = next(name for name in results if f"{name}(everywhere, 1.0)" in source)
            exact, cells = results[name]
            rows.append(dict(error=None, result=dict(passed=exact, demonstration_accuracy=cells, state="[]")))
        return rows

    chosen = practice(["fn_a", "fn_b", "fn_c"], library, rollout)
    assert chosen["winner"] == "fn_c" and chosen["source"] == library.link("fn_c(everywhere, 1.0)")
    assert [result["name"] for result in chosen["results"]] == ["fn_a", "fn_b", "fn_c"]
    results["fn_a"] = (True, 0.0)
    assert practice(["fn_a", "fn_b", "fn_c"], library, rollout)["winner"] == "fn_a"


def test_identity_control_uses_input_not_the_target_as_its_reference():
    task = {"train": [], "test": [{"input": [[1, 2]], "output": [[3, 4]]}]}
    _, _, cfg = resolve_pipeline(None, {"task": "arc"})
    prompt, grid = isolated_prompt(task, cfg["prompts"]["isolated_copy"])
    assert grid == "[[1,2]]"
    assert prompt.endswith("Input grid:\n[[1,2]]\nOutput grid:")
    assert "[[3,4]]" not in prompt and "Copy" not in prompt
    copied = {"error": None, "result": grade("[[[1,2]]]", task, demonstration_credit=True)}
    solved = {"error": None, "result": grade("[[[3,4]]]", task, demonstration_credit=True)}
    assert is_identity_baseline(copied, task)
    assert not is_identity_baseline(solved, task)
    problem = IsolatedCopyProblem.__new__(IsolatedCopyProblem)
    problem.puzzle, problem.demonstration_credit, problem.measure_cells = task, True, False
    bare, = problem.verify([{"proof": "[[1,2]]", "error": None}])
    assert is_identity_baseline(bare, task)
    assert bare["result"]["output"] == "[[1,2]]"


def test_round_summary_reports_real_scores_and_only_counts_new_grids_once():
    def candidate(state, accuracy):
        return {"error": None, "result": {"state": state, "demonstration_accuracy": accuracy}}

    target = [[1, 2, 3, 4]]
    record = {
        "baseline": candidate("copy", .25),
        "individuals": {
            "previous": candidate("old guess", .5),
            "better": candidate("new guess", .75),
            "same_grid": candidate("new guess", .75),
        },
        "generations": [],
    }
    generation = {"number": 1, "proposals": [
        {"status": "evaluated", "child": "better"},
        {"status": "evaluated", "child": "same_grid"},
        {"status": "cached", "child": "previous"},
    ]}
    # The new-grid count comes from the one diversity count.
    generation["diversity"] = evolution.arc_diversity(record, generation["proposals"])
    score = round_summary(target, record, generation)
    assert score["text"].startswith("Generation 1 · 1 new grids from 2 valid guesses")
    assert (score["new_grids"], score["valid_guesses"], score["duplicates"]) == (1, 2, 1)
    assert (score["round_best_cells"], score["previous_best_cells"], score["unsteered_cells"]) == (3, 2, 1)
    assert "best so far 3/4 vs 1/4 unsteered (+2 cells)" in score["text"]
    assert "up 1 this round" in score["text"]

    generation = {"number": 3, "proposals": [{"status": "cached", "child": "better"}]}
    score = round_summary(target, record, generation)
    assert score["round_best_cells"] is None
    assert score["best_cells"] == 3
    assert "no improvement this round" in score["text"]


def test_genotype_summary_distinguishes_source_changes_from_write_targets():
    entries = [{"source": source, "error": None}
               for source in ["write('a', 1)", "write('a', 2)", "write('b', 1)"]]
    assert genotype_summary(entries, {"a": (6,), "b": (6,)}) == {
        "distinct_programs": 3, "distinct_write_target_sets": 2,
    }


def test_function_tests_report_exact_demos_and_reuse_against_unsteered():
    from telepathy.tasks.arc.curriculum_utils import function_tests

    def demo(number, accuracy, exact=False):
        return dict(demo=number, cell_accuracy=accuracy, exact=exact, error=None)

    unsteered = [demo(1, 0.0), demo(2, 0.3), demo(3, 0.6)]
    feedback = [dict(source="source", demos=[demo(1, 1.0, True), demo(2, 1.0, True), demo(3, 0.3)])]
    # The program was learned on demo 1 (origin 0).
    test, = function_tests(feedback, unsteered, [0])
    assert test == dict(source="source", learned_on=1, exact_on=[1, 2], helps=[2], hurts=[3])


def test_a_reply_is_settled_only_when_more_tokens_cannot_change_its_grade():
    from telepathy.tasks.arc.task import reply_settled

    assert not reply_settled("")
    assert not reply_settled('{"outputs":[[[1,2],')
    assert not reply_settled("[[1,2],[3,4]]")
    assert not reply_settled("[[1,2],[3,4]]\n``")
    assert reply_settled("The answer is")
    assert reply_settled("[[1,2],[3,4]] because")
    assert reply_settled('{"outputs":[[[1]]]} and')


def test_regret_children_get_their_achieved_label_and_a_verdict():
    from telepathy.tasks.arc.curriculum import label_regret

    def entry(grid):
        return {"error": None, "result": {"state": json.dumps([grid])}}

    record = {"individuals": {"p00001": entry([[3, 1]]), "p00002": entry([[4, 1]])}}
    event = {"operator": "regret", "status": "evaluated", "child": "p00002", "parents": ["p00001"],
             "need": "cell 1 → 4", "need_cells": [[0, 0, 3, 4], [0, 1, 1, 4]], "via": "write"}
    lines = label_regret(record, {"proposals": [event]}, [[3, 1]], generalizing=True)
    assert event["verdict"] == "partly" and event["achieved"] == ["(row 1, col 1, input 3) → 4 · 1 cell"]
    assert lines == ["write: meant cell 1 → 4 · did (row 1, col 1, input 3) → 4 · 1 cell · partly"]
