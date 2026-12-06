import json
from types import SimpleNamespace

import pytest

from telepathy.finetune import evolution
from telepathy.tasks.arc.curriculum import run_curriculum
from telepathy.tasks.arc.curriculum_utils import (
    IsolatedCopyProblem, PuzzleStages, cached_winner, is_identity_baseline, isolated_prompt, reuse_metrics, reuse_rank,
    stage_tasks,
)
from telepathy.finetune.evolution import staged_grid_fitness, survivors
from telepathy.finetune.evolution_config import resolve_pipeline
from telepathy.finetune.program_cache import ProgramCache
from telepathy.tasks.arc.fitness import explore_survivors, genotype_summary
from telepathy.tasks.arc.reporting import comparison_summary, migration_summary, round_summary
from telepathy.tasks.arc.profiling import ArcProfile
from telepathy.tasks.arc.task import grade, prompt_input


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


def test_staged_prompts_keep_each_prediction_target_out_of_context():
    demos = [{"input": [[i]], "output": [[i + 4]]} for i in range(1, 5)]
    final = [{"input": [[9]], "output": [[0]]}]
    tasks = stage_tasks({"train": demos, "test": final})

    assert tasks["isolated"] == [{"train": [], "test": [demo]} for demo in demos[:-1]]
    assert tasks["visible"][1] == {"train": [demos[0], demos[2]], "test": [demos[1]]}
    assert '"output":[[6]]' not in prompt_input(tasks["visible"][1])
    assert tasks["held_out"] == {"train": demos[:-1], "test": [demos[-1]]}
    assert '"output":[[8]]' not in prompt_input(tasks["held_out"])
    assert tasks["final"] == {"train": demos, "test": final}
    assert '"output":[[0]]' not in prompt_input(tasks["final"])


def test_visible_selection_prefers_programs_that_solve_more_demos():
    def row(exact, cells, gain):
        return {"error": None, "result": {"passed": exact, "demonstration_accuracy": cells,
                                         "demonstration_logprob": {"gain": gain}}}

    baselines = [row(False, 0, 0), row(False, 0.5, 0), row(False, 0.5, 0)]
    concentrated = [row(True, 1, 9), row(False, 0, 9), row(False, 0.5, 9)]
    reused = [row(False, 0.25, -1), row(False, 0.75, -1), row(False, 0.5, -1)]
    metrics = reuse_metrics(reused, baselines)
    assert (metrics["helped"], metrics["hurt"], metrics["cell_gain"]) == (2, 0, 0.5)
    assert reuse_rank(metrics) > reuse_rank(reuse_metrics(concentrated, baselines))
    assert reuse_rank(reuse_metrics([row(False, 0.5, 0)], baselines[:1])) > reuse_rank(
        reuse_metrics([row(False, 0.5, -1)], baselines[:1]))
    assert migration_summary(reuse_metrics([], []))["text"] == "no other visible demos to score"


def test_round_summary_reports_real_scores_and_only_counts_new_grids_once():
    def candidate(state, accuracy):
        return {"error": None, "result": {"state": state, "demonstration_accuracy": accuracy}}

    problem = SimpleNamespace(name="p/demo-1", puzzle={"test": [{"output": [[1, 2, 3, 4]]}]})
    record = {
        "baseline": candidate("copy", .25),
        "individuals": {
            "previous": candidate("old guess", .5),
            "better": candidate("new guess", .75),
            "same_grid": candidate("new guess", .75),
        },
        "generations": [],
    }
    generation = {"phase": "explore", "number": 1, "proposals": [
        {"status": "evaluated", "child": "better"},
        {"status": "evaluated", "child": "same_grid"},
        {"status": "cached", "child": "previous"},
    ]}
    # The new-grid count comes from the one diversity count.
    generation["diversity"] = evolution.arc_diversity(record, generation["proposals"])
    score = round_summary(problem, record, generation, 2)
    assert (score["new_grids"], score["valid_guesses"], score["duplicates"]) == (1, 2, 1)
    assert (score["round_best_cells"], score["previous_best_cells"], score["unsteered_cells"]) == (3, 2, 1)
    assert "best so far 3/4 vs 1/4 unsteered (+2 cells)" in score["text"]
    assert "up 1 this round" in score["text"]

    generation = {"phase": "exploit", "number": 3, "proposals": [{"status": "cached", "child": "better"}]}
    score = round_summary(problem, record, generation, 2)
    assert score["round_best_cells"] is None
    assert score["best_cells"] == 3
    assert "no improvement this round" in score["text"]


def test_final_score_counts_partial_success_across_test_grids():
    score = comparison_summary({
        "examples": [{"output": [[1]]}, {"output": [[2]]}],
        "steered": {"grids": [[[1]], [[0]]], "error": None, "cell_accuracy": .5},
        "baseline": {"grids": [[[0]], [[0]]], "error": None, "cell_accuracy": 0},
    })
    assert (score["steered_exact"], score["baseline_exact"], score["total_grids"]) == (1, 0, 2)
    assert score["text"].startswith("1/2 grids exact vs 0/2 unsteered")


def test_isolated_selection_keeps_a_distinct_changed_grid_alongside_better_guesses():
    def candidate(grid, accuracy, score, *, active=True):
        return dict(error=None, result=dict(state=grid, passed=False, demonstration_accuracy=accuracy,
                                            demonstration_logprob={"gain": score}),
                    active_writes=[1] if active else [], fitness=score)

    baseline = candidate("baseline", 0, 0, active=False)
    entries = {
        "better": candidate("better", .5, -.5),
        "another_better": candidate("another better", .25, -.2),
        "copy": candidate("baseline", 0, 1),
        "changed": candidate("changed", 0, .1),
        "same_change": candidate("changed", 0, 0),
        "invalid": candidate("", 0, 2),
    }
    for entry in entries.values():
        entry["staged_fitness"] = staged_grid_fitness(entry, baseline)
    assert entries["changed"]["staged_fitness"] == {"changed": True, "cell_gain": 0}
    assert not entries["invalid"]["staged_fitness"]["changed"]
    assert survivors(entries, entries, 2, grid_first=True) == ["better", "another_better"]
    assert survivors(entries, ["copy", "changed"], 1, grid_first=True) == ["changed"]


def test_exploration_prefers_new_grids_even_to_exact_seen_grids():
    def candidate(state, accuracy, changed, *, exact=False):
        return dict(error=None, result=dict(state=state, passed=exact), active_writes=[1], fitness=0.0,
                    staged_fitness=dict(cell_gain=accuracy, changed=changed))

    entries = {
        "elite": candidate("target", .5, True, exact=True),
        "copy": candidate("input", 0, False),
        "different": candidate("new guess", -.25, True),
        "duplicate": candidate("new guess", -.25, True),
    }
    assert explore_survivors(entries, entries, 2, seen={"target", "input"}) == ["different", "elite"]
    assert survivors(entries, entries, 2) == ["elite", "copy"]


def test_genotype_summary_distinguishes_source_changes_from_write_targets():
    entries = [{"source": source, "error": None}
               for source in ["write('a', 1)", "write('a', 2)", "write('b', 1)"]]
    assert genotype_summary(entries, {"a": (6,), "b": (6,)}) == {
        "distinct_programs": 3, "distinct_write_target_sets": 2,
    }


def test_arc_exploration_counts_breeding_rounds_and_exploitation_recovers_archive_winner(monkeypatch):
    run = object.__new__(PuzzleStages)
    run.name = "puzzle"
    run.profile = ArcProfile()
    run.cfg = dict(seed=0, population=2, log_genotype=False)
    run.bank, run.writer, run.path = {}, None, "trace"
    run.seed_model = run.save = lambda *args: None
    exact = dict(error=None, result=dict(state="target", passed=True, demonstration_accuracy=1),
                 active_writes=[1], fitness=0)
    record = {
        "baseline": {"result": {"state": "input", "demonstration_accuracy": 0,
                                "demonstration_logprob": {"mean": -1}}},
        "individuals": {"archived_exact": exact},
        "generations": [],
    }
    calls = []

    def advance(record, bank, writer, evaluate, cfg, rng, *, seeds, select, parent_pool):
        calls.append((cfg["explore"], select is not None, parent_pool))
        generation = {"number": len(record["generations"]), "proposals": [], "survivors": []}
        record["generations"].append(generation)
        return generation

    monkeypatch.setattr(evolution, "advance", advance)
    problem = SimpleNamespace(name="puzzle", puzzle={"test": [{"output": [[1]]}]})
    for _ in range(4):
        run.advance(problem, record, None, explore_rounds=2)

    assert [generation["phase"] for generation in record["generations"]] == [
        "seed", "explore", "explore", "exploit",
    ]
    assert calls == [(True, True, None)] * 3 + [(False, False, ["archived_exact"])]


def test_curriculum_seeds_held_out_evolution_and_tests_its_winner_once():
    demos = [{"input": [[i]], "output": [[i + 4]]} for i in range(1, 5)]
    tasks = stage_tasks({"train": demos, "test": [{"input": [[9]], "output": [[0]]}]})
    state, calls, checkpoints, progress = {}, [], [], []

    def save():
        if "visible_progress" in state:
            progress.append(state["visible_progress"]["completed"])
        else:
            checkpoints.append(list(state)[-1])

    def evaluate(task, codes, *, likelihood):
        color = task["test"][0]["input"][0][0]
        calls.append((color, codes, likelihood))
        if not likelihood:
            assert checkpoints == ["visible_reuse", "held_out_transfer"]
        return [{"error": None, "result": {
            "state": "[[[1]]]", "passed": exact,
            "demonstration_accuracy": float(exact), "demonstration_logprob": {"gain": 0},
        }} for exact in (
            [False, color == 1, color in (2, 3)] if likelihood else [False, False]
        )]

    def learn(isolated):
        assert isolated == tasks["isolated"]
        return {"fits_one": ("code_a", 0), "fits_two": ("code_b", 0)}

    def evolve(task, seeds):
        assert checkpoints == ["visible_reuse"]
        assert task == tasks["held_out"]
        assert seeds == ("code_b", "code_a")
        calls.append("held_out_evolution")
        return {"program": "held_out_winner", "source": "evolved_code"}

    assert run_curriculum(tasks, state, learn, evaluate, evolve, save) == ("code_b", "code_a")
    assert calls == [
        (1, [None, "code_a", "code_b"], True),
        (2, [None, "code_a", "code_b"], True),
        (3, [None, "code_a", "code_b"], True),
        "held_out_evolution",
        (9, [None, "evolved_code"], False),
    ]
    assert state["visible_reuse"]["program"] == "fits_two"
    assert progress == [0, 1, 2, 3]
    assert checkpoints == ["visible_reuse", "held_out_transfer", "final_evaluation"]
    assert state["final_evaluation"]["program"] == "held_out_winner"
    resumed_state = json.loads(json.dumps(state))
    assert run_curriculum(tasks, resumed_state, learn, evaluate, evolve, save) == ("code_b", "code_a")
    assert len(calls) == len(tasks["visible"]) + 2


def test_curriculum_pauses_explicitly_and_rejects_empty_migration():
    tasks = {"isolated": [], "visible": []}
    assert run_curriculum(tasks, {}, lambda _: None, None, None, None) is None
    with pytest.raises(ValueError, match="at least one learned candidate"):
        run_curriculum(tasks, {}, lambda _: {}, None, None, None)
    with pytest.raises(ValueError, match="migration must have at least one candidate"):
        run_curriculum(tasks, {"visible_reuse": {"seeds": []}}, None, None, None, None)


def test_final_candidate_can_come_from_a_previous_held_out_search(tmp_path):
    task = {"train": [], "test": [{"input": [[1]], "output": [[2]]}]}
    cache = ProgramCache(tmp_path, task, {"stage": "held-out"})
    table = tmp_path / "directions.npz"
    table.write_bytes(b"shared directions")
    baseline = {"error": None, "result": {"state": "[[[1]]]", "passed": False}}
    with cache.locked():
        cache.initialize(baseline, table)
    exact = {"error": None, "source": "previous winner", "fitness": 0.2, "active_writes": [1],
             "result": {"state": "[[[2]]]", "passed": True}, "staged_fitness": {"cell_gain": 1, "changed": True}}
    current = dict(exact, source="current winner", fitness=0.8, result=baseline["result"],
                   staged_fitness={"cell_gain": 0, "changed": False})
    cache.publish([exact, current])

    winner = cached_winner(cache, {"id": "p/held-out", "baseline": baseline, "individuals": {"p00001": current}}, task)

    assert winner["source"] == exact["source"]
    assert winner["steered"]["exact"]


def test_flat_optimize_rounds_counts_only_the_latest_rounds_without_gain():
    from telepathy.tasks.arc.curriculum_utils import flat_optimize_rounds

    def generation(phase, best, previous):
        return {"phase": phase, "score_summary": {"best_cells": best, "previous_best_cells": previous}}

    record = {"generations": [
        generation("seed", 3, None),
        generation("explore", 3, 3),
        generation("exploit", 4, 3),
        generation("exploit", 4, 4),
        generation("exploit", 4, 4),
    ]}
    assert flat_optimize_rounds(record) == 2
    record["generations"].append(generation("exploit", 5, 4))
    assert flat_optimize_rounds(record) == 0
    # Explore rounds never count toward the stop.
    assert flat_optimize_rounds({"generations": [generation("explore", 3, 3)] * 3}) == 0


def test_function_tests_report_exact_demos_and_reuse_against_unsteered():
    from telepathy.tasks.arc.curriculum_utils import function_tests

    def demo(number, accuracy, exact=False):
        return dict(demo=number, cell_accuracy=accuracy, exact=exact, error=None)

    unsteered = [demo(1, 0.0), demo(2, 0.3), demo(3, 0.6)]
    feedback = [dict(source="source", demos=[demo(1, 1.0, True), demo(2, 1.0, True), demo(3, 0.3)])]
    # The program was learned on demo 1 (origin 0).
    test, = function_tests(feedback, unsteered, [0])
    assert test == dict(source="source", learned_on=1, exact_on=[1, 2], helps=[2], hurts=[3])
