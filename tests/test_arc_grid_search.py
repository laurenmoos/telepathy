import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from telepathy.finetune import evolution
from telepathy.model import live
from telepathy.tasks.arc import task
from telepathy.tasks.arc import grid_search
from telepathy.tasks.arc.grid_search import evaluate_program, search


def test_fitness_uses_every_demonstration_and_zeroes_shape_mismatches():
    pairs = [
        {"input": [[1, 0]], "output": [[0, 1]]},
        {"input": [[2, 0]], "output": [[0, 0]]},
        {"input": [[3, 0]], "output": [[3], [0]]},
    ]
    result = evaluate_program([["flip", "horizontal"]], pairs)
    assert result["example_scores"] == [1, 0.5, 0]
    assert result["accuracy"] == 0.5
    assert result["passed"] is False


def test_search_ranks_programs_on_demonstrations_then_executes_on_unlabeled_input():
    pairs = [
        {"input": [[1]], "output": [[2]]},
        {"input": [[1, 0]], "output": [[2, 0]]},
    ]
    requests = []

    def propose(prompts):
        requests.extend(prompts)
        return ['[["recolor", 1, 2]]', '[["flip", "horizontal"]]', '[["invalid"]]']

    records, guesses = search({"one": {"train": pairs, "test": [{"input": [[1, 3, 1]]}]}},
                              propose, prompt="{operations}\n{examples}\n{parents}\n{instruction}",
                              generations=0, mutations=2, crossovers=1, population=2)
    assert len(requests) == 3
    assert json.dumps(pairs, separators=(",", ":")) in requests[0]
    assert "[[1,3,1]]" not in requests[0]
    assert guesses["one"] == {"program": "p00001", "program_steps": [["recolor", 1, 2]],
                              "outputs": [[[2, 3, 2]]], "errors": [None]}
    assert records[0]["generations"][0]["proposals"][-1]["status"] == "invalid"


def test_replay_exported_program_reports_the_failed_operation(tmp_path, capsys):
    puzzle = tmp_path / "one.json"
    puzzle.write_text(json.dumps({"train": [{"input": [[3, 1]], "output": [[3, 1]]}],
                                 "test": [{"input": [[1]]}, {"input": [[1, 2]]}]}))
    artifact = tmp_path / "predictions.json"
    steps = [["recolor", 1, 3], ["subgrid", 0, 0, 1, 2]]
    artifact.write_text(json.dumps({"predictions": {"one": {"program": "p00002"}},
                                   "selected": {"one": {"program": steps}}}))
    grid_search.main([str(puzzle), "--artifact", str(artifact)])
    result = json.loads(capsys.readouterr().out)
    assert result == {"program_steps": steps, "outputs": [None, [[3, 2]]],
                      "errors": ["Step 2 (subgrid): subgrid extends outside the input", None]}


@pytest.mark.parametrize("labeled", [True, False])
def test_cli_saves_grids_before_scoring_and_accepts_unlabeled_tests(tmp_path, monkeypatch, labeled):
    mlx = ModuleType("mlx")
    mlx.__path__ = []
    mx = ModuleType("mlx.core")
    mx.random = SimpleNamespace(seed=lambda _: None)
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    test = {"input": [[1, 7]]}
    if labeled:
        test["output"] = [[2, 7]]
    puzzle = tmp_path / "one.json"
    puzzle.write_text(json.dumps({"train": [{"input": [[1]], "output": [[2]]}], "test": [test]}))
    out = tmp_path / "run"
    artifact = out / "predictions-generation-0.json"
    grade = task.grade

    def grade_after_save(reply, problem):
        assert artifact.exists()
        return grade(reply, problem)

    class FakeLive:
        model = SimpleNamespace(freeze=lambda: None, eval=lambda: None)

        def __init__(self, model):
            pass

        def view(self, messages, think):
            return SimpleNamespace(ids=messages[0]["content"])

        def generate_batch(self, prompts, tokens, temperature):
            if temperature == 0:
                assert '"test":[{"input":[[1,7]],"input_size":[1,2]}]' in prompts[0]
                return [('[[[1,7]]]', 8)]
            assert all("[[1,7]]" not in prompt for prompt in prompts)
            return [('[["recolor",1,2]]', 12) for _ in prompts]

    monkeypatch.setattr(live, "Live", FakeLive)
    monkeypatch.setattr(task, "grade", grade_after_save)
    argv = ["--task", "arc", "--arc-mode", "grid_programs", "--problem-file", str(puzzle),
            "--model", str(tmp_path), "--out", str(out), "--generations", "0"]
    evolution.main(argv)
    prediction = json.loads(artifact.read_text())["one"]
    assert prediction["outputs"] == [[[2, 7]]]
    assert prediction["program_steps"] == [["recolor", 1, 2]]
    evaluation = json.loads((out / "evolution.json").read_text())["test_evaluation"]
    assert evaluation["total"] == int(labeled)
    assert evaluation["grid_solved"] == int(labeled)
    assert evaluation["baseline_solved"] == 0
    evolution.main(argv)
