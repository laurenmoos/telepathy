from telepathy.finetune.arc_staged import (
    IsolatedCopyProblem, continue_stages, is_identity_baseline, isolated_prompt, reuse_metrics, reuse_rank, stage_tasks,
)
from telepathy.finetune.evolution import staged_grid_fitness, survivors
from telepathy.tasks.arc.task import grade, prompt_input


def test_identity_control_uses_input_not_the_target_as_its_reference():
    task = {"train": [], "test": [{"input": [[1, 2]], "output": [[3, 4]]}]}
    prompt, grid = isolated_prompt(task)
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
    assert survivors(entries, entries, 2, grid_first=True, exploration_slots=1) == ["better", "changed"]
    assert survivors(entries, ["copy", "changed"], 1, grid_first=True) == ["changed"]


def test_staged_transfer_uses_frozen_visible_winner_and_is_not_repeated():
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
            assert checkpoints == ["visible_reuse"] or checkpoints == ["visible_reuse", "held_out_transfer"]
        return [{"error": None, "result": {
            "state": "[[[1]]]", "passed": exact,
            "demonstration_accuracy": float(exact), "demonstration_logprob": {"gain": 0},
        }} for exact in (
            [False, color == 1, color in (2, 3)] if likelihood else [False, False]
        )]

    candidates = {"fits_one": "code_a", "fits_two": "code_b"}
    continue_stages(tasks, candidates, state, evaluate, save)
    assert calls == [
        (1, [None, "code_a", "code_b"], True),
        (2, [None, "code_a", "code_b"], True),
        (3, [None, "code_a", "code_b"], True),
        (4, [None, "code_b"], False),
        (9, [None, "code_b"], False),
    ]
    assert state["visible_reuse"]["program"] == "fits_two"
    assert progress == [0, 1, 2, 3]
    assert checkpoints == ["visible_reuse", "held_out_transfer", "final_evaluation"]
    continue_stages(tasks, {}, state, evaluate, lambda: checkpoints.append(list(state)[-1]))
    assert len(calls) == len(tasks["visible"]) + 2
