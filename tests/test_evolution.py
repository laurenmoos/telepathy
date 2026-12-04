import json
import random
from threading import Event
from types import SimpleNamespace

import pytest

from telepathy.finetune import evolution
from telepathy.finetune.evolution import advance, initial_problem, schedule


def test_scheduler_keeps_gpu_busy_during_lean_and_returns_full_batches_in_order():
    second_submitted = Event()
    received = {}

    def work(name):
        rows = yield [f"{name}-1", f"{name}-2"], None
        received[name] = rows
        return name

    def submit(name, codes, scales):
        assert scales is None
        if name == "b":
            second_submitted.set()
        return codes

    def verify(name, rows):
        if name == "a":
            assert second_submitted.wait(5), "GPU did not submit the second batch while Lean waited"
        return [f"checked {row}" for row in rows]

    finished = list(schedule([(name, work(name)) for name in "ab"], submit, verify, workers=2))
    assert sorted(finished) == [("a", "a"), ("b", "b")]
    assert received == {name: [f"checked {name}-1", f"checked {name}-2"] for name in "ab"}


def test_generation_reuses_cache_and_merges_two_evaluated_parents():
    bank = {"a": (1,), "b": (2,)}
    problem = initial_problem("test", "theorem test : True := by", "features.npz", {})
    problem["feature_labels"] = {"a": "Goal: True"}
    executions = []
    merged = "write('a', 1.0)\nwrite('b', 1.0)"

    def evaluate(sources, scales=None):
        executions.append((sources, scales))
        return [dict(passed=source == merged, family=["tactic:trivial"] if source == merged else [],
                     lean="Proof checked" if source == merged else f"Feedback for {source}", proof="trivial",
                     error=None, error_lines=[], write_lines=list(range(1, len(source.splitlines()) + 1)))
                for source in sources]

    class Writer:
        tok = SimpleNamespace(encode=lambda text, **kwargs: [])

        def view(self, messages, **kwargs):
            content = messages[-1]["content"]
            assert "Program A" in content and "Feedback for write('a', 1.0)" in content
            assert "a (layer 1) — Goal: True" in content
            if "Program B" in content:
                assert "Merge these two programs into one" in content
                assert "Feedback for write('b', 1.0)" in content
            return SimpleNamespace(ids=[1 if "Program B" in content else 0])

        def generate_batch(self, prompts, *args):
            targets = ["write('a', 1.0)", merged, merged, "write('b', 2.0)"]
            return [(target if prompt == [1] else f"write('a', 1.0)\n=======\n{target}\n>>>>>>> REPLACE", 20)
                    for prompt, target in zip(prompts, targets, strict=True)]

    settings = dict(seed_count=2, population=2, mutations=1, crossovers=3, batch_size=4,
                    program_tokens=128, temperature=0.55, robustness=True)
    writer = Writer()
    advance(problem, bank, writer, evaluate, settings, random.Random(1))
    problem = json.loads(json.dumps(problem))  # Simulate restarting the process.
    advance(problem, bank, writer, evaluate, settings, random.Random(2))
    seeded, generation = problem["generations"]
    assert executions == [(["write('a', 1.0)", "write('b', 1.0)"], None),
                          ([merged], None), ([merged, merged], [0.8, 1.2])]
    assert [proposal["status"] for proposal in generation["proposals"]] == ["cached", "evaluated", "cached", "invalid"]
    assert generation["proposals"][-1]["error"] == "The crossover dropped all write targets from one parent."
    child = generation["survivors"][0]
    individual = problem["individuals"][child]
    assert individual["source"] == merged
    assert individual["fitness"] == 1.20
    assert individual["components"]["unchanged_proof"] == -0.05
    proposal = generation["proposals"][1]
    assert proposal["parents"] == seeded["survivors"]
    assert "output" not in proposal
    assert [change["reference"] for change in proposal["changes"]] == seeded["survivors"]
    assert "+write('b', 1.0)" in proposal["changes"][0]["program_diff"]
    assert proposal["changes"][0]["proof_diff"] == ""
    assert proposal["changes"][0]["changed_proof"] is False
    assert proposal["changes"][0]["lean_verified_before"] is False
    assert proposal["changes"][0]["changed_active_writes"] == 1
    assert "edit" not in generation["proposals"][0]
    assert generation["proposals"][3].get("changes") is None
    assert len(problem["individuals"]) == 3


def test_seed_changes_are_measured_against_unsteered_baseline():
    bank = {"a": (1,), "b": (2,)}
    baseline = dict(proof="trivial", passed=True, error=None)
    problem = initial_problem("test", "theorem test : True := by", "features.npz", baseline)

    def evaluate(sources, scales=None):
        return [
            dict(passed=True, family=["tactic:trivial"], lean="", proof=proof,
                 error=None, error_lines=[], write_lines=[1])
            for proof in ("trivial", "exact True.intro")
        ]

    generation = advance(problem, bank, None, evaluate, dict(seed_count=2, population=2, robustness=False),
                         random.Random(1))
    first, second = generation["proposals"]
    assert problem["individuals"][first["child"]]["fitness"] == 0.95
    assert problem["individuals"][second["child"]]["fitness"] == 1.0
    change, = second["changes"]
    assert change["reference"] is None
    assert change["changed_proof"] is True
    assert "-trivial" in change["proof_diff"]
    assert "+exact True.intro" in change["proof_diff"]


def test_config_drives_the_runner_and_flags_override_it(tmp_path, monkeypatch):
    statement = tmp_path / "test.lean"
    statement.write_text("theorem test : True := by\n")
    config = tmp_path / "ga.yaml"
    config.write_text(f"""
pre_training:
  model: mlx-community/Qwen3-8B-4bit
  revision: test-revision
theorem_selection:
  statement_files: [{statement}]
instruction_extraction:
  layers: [6, 12]
  max_spans: 3
mutation:
  mutations: 0
steered_proof_generation:
  proof_tokens: 64
fitness_scoring:
  unchanged_proof_cost: 0.1
trace_and_dashboard:
  record_tokens: true
""")
    captured = []
    monkeypatch.setattr(evolution, "run", lambda *args: captured.append(args))
    evolution.main(["--config", str(config), "--proof-tokens", "96"])
    (args, statements, cfg), = captured
    assert statements == {"test": "theorem test : True := by"}
    assert args.revision == "test-revision"
    assert cfg["layers"] == [6, 12]
    assert cfg["mutations"] == 0
    assert cfg["proof_tokens"] == 96
    assert cfg["unchanged_proof_cost"] == 0.1
    assert cfg["feature_method"] == "theorem_spans"
    assert cfg["max_spans"] == 3
    assert "features_per_layer" not in args.pipeline["instruction_extraction"]
    assert cfg["record_tokens"] is True
    assert args.pipeline["steered_proof_generation"]["proof_tokens"] == 96
    assert len(args.pipeline) == 20


def test_config_rejects_unknown_settings(tmp_path, capsys):
    config = tmp_path / "ga.yaml"
    config.write_text("mutation:\n  mutatons: 4\n")
    with pytest.raises(SystemExit):
        evolution.main(["--config", str(config)])
    assert "mutation.mutatons" in capsys.readouterr().err
