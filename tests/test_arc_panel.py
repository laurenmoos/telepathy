import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml

from telepathy.eval.evolution_dashboard import snapshot
from telepathy.finetune import evolution
from telepathy.model import live


@pytest.mark.parametrize("practice_metric", [False, True])
def test_arc_panel_shares_one_bank_and_one_population_then_freezes_the_winner(tmp_path, monkeypatch, practice_metric):
    mlx = ModuleType("mlx")
    mlx.__path__ = []
    mx = ModuleType("mlx.core")
    mx.random = SimpleNamespace(seed=lambda _: None)
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setattr(evolution, "cache_scope", lambda *_: {})
    bank = {"a": (6, np.eye(2)[0], 0., 1.), "b": (6, np.eye(2)[1], 0., 1.)}
    collected, evaluated, frozen, logged = [], [], [], []

    def discover(_, problems, layers, count):
        collected.append([problem.name for problem in problems])
        assert all(not json.loads(problem.statement)["test"] for problem in problems)
        if practice_metric:
            assert all("[[9]]" not in problem.statement for problem in problems)
        return bank, {"a": "First role", "b": "Second role"}

    from telepathy.tasks.arc import search

    monkeypatch.setattr(search, "discover_grid_role_panel", discover)

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            return dict(input_ids=list(range(len(text))), offset_mapping=[(i, i + 1) for i in range(len(text))])

        def encode(self, text, **kwargs):
            return list(map(ord, text))

    class FakeLive:
        model = SimpleNamespace(freeze=lambda: None, eval=lambda: None)
        tok = Tokenizer()

        def __init__(self, path):
            pass

        def view(self, messages, **kwargs):
            text = messages[0]["content"]
            return SimpleNamespace(text=text, ids=list(range(len(text))),
                                   offsets=[(i, i + 1) for i in range(len(text))])

        def generate_batch(self, prompts, *args):
            return [('write("a", 0.5)', 8), ('write("b", 0.5)', 8)]

    monkeypatch.setattr(live, "Live", FakeLive)

    def trial(_, puzzle, bank, source, limit, **kwargs):
        if puzzle.name == "final":
            assert all("output" not in row for row in puzzle.puzzle["test"])
            frozen.append(source)
        if puzzle.name == "observe":
            assert "[[9]]" not in puzzle.statement
            logged.append(source)
            return dict(error=None, proof=json.dumps([[[0 if source else 9]]]))
        answer = 1 if puzzle.name == "search_a" or source else 0
        return dict(error=None, proof=json.dumps([[[answer]]]))

    def rollouts(prover, puzzle, codes, bank, *args, **kwargs):
        assert kwargs["vectorized"]
        if puzzle.name in {"final", "observe"}:
            return [trial(prover, puzzle, bank, source, *args[:1]) for source in codes]
        evaluated.append((puzzle.name, tuple(codes)))
        return [dict(error=None, write_lines=[1], proof=json.dumps([[[int("'a'" in code)]]]))
                for code in codes]

    monkeypatch.setattr(evolution, "run_proof", trial)
    monkeypatch.setattr(evolution, "generate_rollouts", rollouts)

    def score(_, prompt, target, codes, bank, first, reply_from, batch, scales=None):
        text = "".join(map(chr, prompt))
        assert "[[9]]" not in text
        assert "".join(map(chr, target)) == "[[9]]"
        assert "".join(map(chr, prompt[reply_from:])) == '{"outputs":[\n'
        if codes != [None]:
            evaluated.append(("practice", tuple(codes)))
        return [dict(logprob=-1.0 if code is None else -0.2 if "'a'" in code else -2.0,
                     write_lines=[1] if code else [], error=None) for code in codes]

    monkeypatch.setattr(evolution, "score_target_tokens", score)
    for name, color in zip(("search_a", "search_b", "final", "observe"), (3, 4, 5, 6), strict=True):
        puzzle = {"train": [{"input": [[color]], "output": [[1]]}],
                  "test": [{"input": [[color + 1]], "output": [[1]]}]}
        if practice_metric:
            puzzle["train"].append({"input": [[color + 2]], "output": [[9]]})
        (tmp_path / f"{name}.json").write_text(json.dumps(puzzle))
    out = tmp_path / "run"
    config = tmp_path / "panel.yaml"
    search_names = ["search_a", "search_b", "observe"] if practice_metric else ["search_a", "search_b"]
    config.write_text(yaml.safe_dump({"tasks": {"arc": {
        "problem_selection": {"files": [str(tmp_path / f"{name}.json") for name in search_names],
                              "evaluation_files": [str(tmp_path / "final.json")]},
        "fitness_scoring": {"panel_metric": "practice_logprob" if practice_metric else "grid_matches"},
    }}}))
    argv = ["--task", "arc", "--config", str(config), "--model", str(tmp_path), "--out", str(out),
            "--generations", "0", "--mutations", "1", "--crossovers", "1"]
    evolution.main(argv)
    evolution.main(argv)
    assert collected == [["search_a", "search_b"]]
    assert len(evaluated) == 2 and evaluated[0][1] == evaluated[1][1]
    assert frozen == [None, "write('a', 0.5)"]
    trace = snapshot(out / "evolution.json")
    record, = trace["problems"]
    assert record["generations"][0]["survivors"] == ["p00001", "p00002"]
    if practice_metric:
        assert logged == [None, "write('a', 0.5)"]
        assert record["individuals"]["p00001"]["result"]["panel"]["logprob_gain"] == pytest.approx(0.8)
        assert record["individuals"]["p00002"]["result"]["panel"]["logprob_gain"] == pytest.approx(-1.0)
        assert trace["panel"]["generations"][0]["practice"]["cell_accuracy"] == 0.0
        assert trace["panel"]["practice_baseline"]["cell_accuracy"] == 1.0
    else:
        assert record["individuals"]["p00001"]["result"]["panel"]["net_exact"] == 1
        assert record["individuals"]["p00002"]["result"]["panel"]["net_exact"] == -1
        assert trace["panel"]["generations"][0]["verified"] == 2
    assert trace["test_evaluation"]["steered_solved"] == 1
