import json
import random
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from telepathy.finetune import evolution
from telepathy.finetune.evolution import advance, initial_problem, schedule
from telepathy.finetune.evolution_config import DEFAULT_PIPELINE, load_yaml, resolve_pipeline


def test_package_entry_point_starts_arc_without_lean_training():
    result = subprocess.run([sys.executable, "-m", "telepathy", "steering", "--print-config"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "demonstration_contrasts" in result.stdout
    assert "training_run" not in result.stdout


def test_arc_command_resolves_puzzle_curriculum():
    result = subprocess.run([sys.executable, "-m", "telepathy", "arc", "--print-config"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "instruction_scope: puzzle" in result.stdout
    assert "learn_explore_rounds: 2" in result.stdout
    assert "held_out_explore_rounds: 2" in result.stdout
    assert "log_genotype: true" in result.stdout
    assert "program_validation:" not in result.stdout
    assert "isolated_copy:" in result.stdout
    assert "baseline: greedy_unsteered" in result.stdout


def test_baseline_config_accepts_scalar_and_legacy_values(tmp_path):
    config = tmp_path / "config.yaml"
    for text in ("baseline: greedy_unsteered\n", "one_shot_baseline:\n  implementation: greedy_unsteered\n"):
        config.write_text(text)
        resolved, _, _ = resolve_pipeline(config, {"task": "arc"})
        assert resolved["baseline"] == "greedy_unsteered"
        assert "one_shot_baseline" not in resolved
    config.write_text("baseline: unsupported\n")
    with pytest.raises(ValueError, match="baseline supports only"):
        resolve_pipeline(config, {"task": "arc"})


def test_runtime_settings_merge_shared_values_task_values_and_cli(tmp_path):
    config = tmp_path / "runtime.yaml"
    config.write_text("""runtime:
  verification:
    verify_workers: 3
  solver_generation:
    batch_size: 5
  tasks:
    arc:
      solver_generation:
        batch_size: 7
""")
    resolved, fields, search = resolve_pipeline(config, {"task": "arc", "verify_workers": 4})
    assert "runtime" not in resolved
    assert fields["verify_workers"] == 4
    assert search["batch_size"] == 7


def test_arc_rejects_legacy_lean_pretraining_config(tmp_path):
    config = tmp_path / "arc.yaml"
    config.write_text("pre_training:\n  model: other-model\n")
    with pytest.raises(ValueError, match="pre_training"):
        resolve_pipeline(config, {"task": "arc"})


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


def test_generation_reserves_a_crossover_for_a_compiled_conditional():
    bank = {"a": (1,), "b": (2,)}
    problem = initial_problem("test", "theorem test : True := by", "features.npz", {})
    settings = dict(seed_count=2, population=2, mutations=0, crossovers=1, conditional_crossovers=1,
                    batch_size=2, robustness=False)

    def evaluate(sources):
        return [
            dict(passed=False, family=[], lean="", proof="skip", error=None, write_lines=[1])
            for source in sources
        ]

    advance(problem, bank, None, evaluate, settings, random.Random(1))
    generation = advance(problem, bank, None, evaluate, settings, random.Random(2))
    proposal, = generation["proposals"]
    assert (proposal["operator"], proposal["mode"], proposal["status"]) == ("crossover", "conditional", "evaluated")
    source = problem["individuals"][proposal["child"]]["source"]
    assert {op.name for op in evolution.compile_program(source, bank)} == {"a", "b"}


def test_rejected_proofs_get_no_points_for_lines_before_an_error():
    row = dict(passed=False, proof="skip\nskip\nfail", error=None, error_lines=[2], write_lines=[])
    assert sum(evolution.fitness_components(row, []).values()) == 0


def test_embedding_novelty_rewards_changed_lean_output_below_verification():
    bank = {"a": (1,), "b": (1,), "c": (1,), "d": (1,)}
    statement = "theorem test : True := by"
    problem = initial_problem("test", statement, "features.npz", dict(proof="simp", passed=False, error=None))
    cfg = dict(seed_count=4, population=4, robustness=False, novelty_weight=0.25)
    vectors = {"simp": np.array([1., 0.]), "rfl": np.array([0., 1.]),
               "exact True.intro": np.array([1., 0.])}

    def evaluate(sources):
        return [
            dict(proof=proof, passed=passed, family=[], lean="", error=None, write_lines=writes)
            for proof, passed, writes in (
                ("simp -- same proof", False, [1]), ("rfl", False, [1]),
                ("exact True.intro", True, [1]), ("rfl", False, []),
            )
        ]

    generation = advance(problem, bank, None, evaluate, cfg, random.Random(1), embed=vectors.__getitem__)
    entries = problem["individuals"]
    same, novel, verified, inactive = (entries[p["child"]] for p in generation["proposals"])
    assert same["fitness"] == -0.05
    assert novel["components"]["proof_novelty"] == 0.25
    assert verified["fitness"] == 1.0
    assert inactive["fitness"] == -0.025
    assert [entries[key]["fitness"] for key in generation["survivors"]] == [1.0, 0.25, -0.025, -0.05]


def test_novelty_uses_the_closest_reference():
    vectors = {
        "candidate": np.array([1., 0.]),
        "baseline": np.array([0., 1.]),
        "parent": np.array([0.8, 0.6]),
    }
    assert evolution.proof_novelty("candidate", ["baseline", "parent"], vectors.__getitem__) == pytest.approx(0.2)


def test_solved_theorem_rewards_a_new_verified_reasoning_route_once():
    bank = {name: (1,) for name in "abcd"}
    baseline = dict(proof="omega", passed=True, error=None, family=["tactic:omega"])
    problem = initial_problem("test", "theorem test : True := by", "features.npz", baseline)
    cfg = dict(seed_count=4, population=4, robustness=False, novelty_weight=0.25,
               reasoning_diversity_weight=0.25)

    def evaluate(sources):
        return [
            dict(proof=proof, passed=passed, family=family, lean="", error=None, write_lines=[1])
            for proof, passed, family in (
                ("have h := 1\nomega", True, ["tactic:have", "tactic:omega"]),
                ("exact True.intro", True, ["tactic:exact", "name:True.intro"]),
                ("apply True.intro", True, ["name:True.intro", "tactic:refine"]),
                ("fail", False, []),
            )
        ]

    def unexpected_embedding(text):
        pytest.fail("A solved theorem should use verified reasoning diversity")

    generation = advance(problem, bank, None, evaluate, cfg, random.Random(1), embed=unexpected_embedding)
    scores = [problem["individuals"][p["child"]]["fitness"] for p in generation["proposals"]]
    assert scores == [1.0, 1.25, 1.0, 0.0]


def test_arc_curiosity_switches_from_grid_states_to_distinct_successful_rules():
    from telepathy.tasks.arc.task import grade

    puzzle = {"test": [{"output": [[2]]}]}
    bank = {name: (1,) for name in "abc"}
    cfg = dict(task="arc", seed_count=17, mutations=1, crossovers=2, population=3, robustness=False, batch_size=3,
               program_tokens=80, temperature=0.55,
               novelty_weight=0.25, reasoning_diversity_weight=1.0)

    def row(grid, rule, writes=()):
        reply = json.dumps({"outputs": [[[grid]]], "rule": rule})
        result = grade(reply, puzzle)
        return dict(result=result, passed=result["passed"], error=None, write_lines=writes)

    def run_generation(baseline, evaluated, embed):
        problem = initial_problem("puzzle", "puzzle input", "features.npz", baseline)
        writer = SimpleNamespace(
            view=lambda *args, **kwargs: SimpleNamespace(ids=[]),
            tok=SimpleNamespace(encode=lambda *args, **kwargs: []),
            generate_batch=lambda *args: [(f"write({name!r}, 0.5)", 8) for name in "abc"],
        )
        def evaluate(codes):
            assert codes == [f"write({name!r}, 0.5)" for name in "abc"]
            return evaluated

        generation = advance(problem, bank, writer, evaluate, cfg, random.Random(0), embed=embed)
        assert [event["operator"] for event in generation["proposals"]] == ["construct"] * 3
        return [entry["components"] for entry in problem["individuals"].values()]

    states = {"[[[0]]]": np.array([1, 0]), "[[[1]]]": np.array([0, 1])}
    before = run_generation(row(0, "Keep input"), [
        row(0, "A different description", [1]), row(1, "Change color", [1]), row(2, "Paint red", [1]),
    ], lambda state: states.get(state, np.array([0, 1])))
    assert [entry.get("state_novelty", 0) for entry in before] == [0, 0.25, 0.25]
    after = run_generation(row(2, "Paint red"), [
        row(2, "Invert colors", [1]), row(2, " invert   colors ", [1]), row(1, "Another rule", [1]),
    ], lambda _: pytest.fail("Solved puzzles should explore reasoning"))
    assert [entry.get("reasoning_diversity", 0) for entry in after] == [1.0, 0, 0]


def test_arc_reuses_invalid_and_duplicate_slots_to_try_unused_instructions():
    _, _, default = resolve_pipeline(None, {"task": "arc"})
    _, _, disabled = resolve_pipeline(None, {"task": "arc", "try_unused_instructions": False})
    assert default["try_unused_instructions"]
    assert not disabled.get("try_unused_instructions")
    bank = {name: (6,) for name in ("already_targeted", "unused_a", "unused_b", "unused_c")}
    baseline = dict(result=dict(passed=False, state="", route="", output=""), passed=False, error=None)
    problem = initial_problem("puzzle", "puzzle input", "instructions.npz", baseline)
    proposal = "write('already_targeted', 0.5)"
    writer = SimpleNamespace(
        view=lambda *args, **kwargs: SimpleNamespace(ids=[]),
        tok=SimpleNamespace(encode=lambda *args, **kwargs: []),
        generate_batch=lambda prompts, *args: [(proposal, 5), (proposal, 5), ("invalid reply", 2)],
    )
    cfg = dict(task="arc", try_unused_instructions=True, mutations=1, crossovers=2, population=3,
               robustness=False, batch_size=3, program_tokens=80, temperature=0.55)

    def evaluate(codes):
        assert codes == [proposal, "write('unused_a', 1.0)", "write('unused_b', 1.0)"]
        return [dict(result=baseline["result"], passed=False, error=None, write_lines=[1]) for _ in codes]

    generation = advance(problem, bank, writer, evaluate, cfg, random.Random(0))
    original, duplicate, invalid, first, second = generation["proposals"]
    assert [original["status"], duplicate["status"], invalid["status"]] == ["evaluated", "cached", "invalid"]
    assert [(event["operator"], event["replaces_proposal"]) for event in (first, second)] == [
        ("instruction_trial", 2), ("instruction_trial", 3),
    ]
    assert {name for entry in problem["individuals"].values() for name in entry["active_features"]} == {
        "already_targeted", "unused_a", "unused_b",
    }


def test_arc_instruction_trials_can_vary_strength_after_all_instructions_are_targeted():
    bank = {"a": (6,)}
    baseline = dict(result=dict(passed=False, state="", route="", output=""), passed=False, error=None)
    problem = initial_problem("puzzle", "puzzle input", "instructions.npz", baseline)
    source = "write('a', 1.0)"
    writer = SimpleNamespace(view=lambda *a, **k: SimpleNamespace(ids=[]),
                             tok=SimpleNamespace(encode=lambda *a, **k: []),
                             generate_batch=lambda *a: [(source, 5)] * 3)
    cfg = dict(task="arc", try_unused_instructions=True, mutations=1, crossovers=2, population=3,
               robustness=False, batch_size=3, program_tokens=80, temperature=0.55)

    def evaluate(codes):
        assert len(codes) == len(set(codes)) == 3
        assert codes[0] == source
        return [dict(result=baseline["result"], passed=False, error=None, write_lines=[1]) for _ in codes]

    generation = advance(problem, bank, writer, evaluate, cfg, random.Random(0))
    assert sum(event["operator"] == "instruction_trial" for event in generation["proposals"]) == 2


def test_arc_fitness_prefers_grid_accuracy_over_novelty():
    def candidate(accuracy, fitness):
        return dict(result=dict(passed=False, demonstration_accuracy=accuracy), fitness=fitness,
                    active_writes=[1], error=None)

    candidates = {"less_accurate": candidate(3 / 9, 0.58), "more_accurate": candidate(4 / 9, 0.44)}
    assert evolution.survivors(candidates, candidates, 2) == ["more_accurate", "less_accurate"]


def test_arc_diversity_warns_after_three_rounds_without_a_new_grid():
    def entry(grid):
        return dict(error=None, result=dict(state=grid))

    problem = dict(individuals={"old": entry("[[[1]]]"), "new": entry("[[[1]]]")},
                   generations=[{"diversity": {"rounds_without_new_grids": 2}}])
    proposals = [{"status": "cached", "child": "old"}, {"status": "evaluated", "child": "new"}]
    diversity = evolution.arc_diversity(problem, proposals)
    assert diversity["new_programs"] == 1
    assert diversity["duplicate_proposals"] == 1
    assert diversity["distinct_grids"] == 1
    assert diversity["new_distinct_grids"] == 0
    assert diversity["rounds_without_new_grids"] == 3
    assert diversity["alerts"] == ["no_new_grids"]

    problem["individuals"]["new"] = entry("[[[2]]]")
    diversity = evolution.arc_diversity(problem, proposals)
    assert diversity["new_distinct_grids"] == 1
    assert diversity["total_distinct_grids"] == 2
    assert diversity["rounds_without_new_grids"] == 0
    assert diversity["alerts"] == []


def test_arc_diversity_counts_failed_candidates_as_no_growth():
    problem = dict(individuals={"bad": {"error": "failed"}, "old": {"error": None, "result": {"state": "[[[1]]]"}}},
                   generations=[{"diversity": {"rounds_without_new_programs": 2}}])
    proposals = [{"status": "error", "child": "bad"}, {"status": "cached", "child": "old"}]
    diversity = evolution.arc_diversity(problem, proposals)
    assert diversity["new_programs"] == 0
    assert diversity["rounds_without_new_programs"] == 3
    assert diversity["alerts"] == ["no_new_programs"]


def test_arc_evolution_mutates_one_write_and_crosses_both_parents_without_writer():
    bank = {"a": (1,), "b": (1,)}
    result = dict(passed=False, output="", state="", route="", diagnostic="",
                  demonstration_accuracy=0.0, demonstration_logprob={"gain": 0.0, "total_gain": 0.0})
    row = dict(result=result, passed=False, write_lines=[1], error=None)
    problem = initial_problem("puzzle", "puzzle input", "instructions.npz", row)
    parents = ["write('a', 1.0)", "write('b', 1.0)"]
    for name, source in zip(("a", "b"), parents, strict=True):
        problem["individuals"][name] = evolution.individual(source, row, bank, False)
    problem["generations"].append({"survivors": ["a", "b"]})
    cfg = dict(task="arc", puzzle_metric="target_logprob_gain", population=2,
               robustness=False, mutations=1, crossovers=1)

    generation = advance(problem, bank, None, lambda codes: [row] * len(codes), cfg, random.Random(0))
    mutation, crossover = generation["proposals"]
    assert (mutation["operator"], mutation["parents"], mutation["status"]) == ("mutation", ["a"], "evaluated")
    mutated = evolution.compile_program(problem["individuals"][mutation["child"]]["source"], bank)
    assert len(mutated) == 1
    assert crossover["operator"] == "crossover"
    assert crossover["parents"] == ["a", "b"]
    child = evolution.compile_program(problem["individuals"][crossover["child"]]["source"], bank)
    assert {op.name for op in child} == {"a", "b"}
    assert all(op.amount.reads for op in child)


def test_arc_grid_first_ranks_match_accuracy_and_then_likelihood():
    _, _, cfg = resolve_pipeline(None, {"task": "arc"})
    assert cfg["puzzle_metric"] == "target_logprob_gain"
    assert cfg["grid_first"]

    def candidate(exact, accuracy, gain):
        return {"result": {"passed": exact, "demonstration_accuracy": accuracy,
                           "demonstration_logprob": {"gain": gain}},
                "fitness": gain, "active_writes": [], "error": None}

    entries = {"wrong": candidate(False, 0, 0.8), "partial_low": candidate(False, 0.5, 0.1),
               "partial_high": candidate(False, 0.5, 0.2), "exact": candidate(True, 1, -0.1)}
    assert evolution.survivors(entries, entries, 4, grid_first=True) == [
        "exact", "partial_high", "partial_low", "wrong"]
    assert evolution.survivors(entries, entries, 4)[0] == "wrong"


def test_arc_instruction_mutation_changes_a_single_compiled_write():
    from telepathy.finetune.program_search import instruction_mutations

    bank = {"a": (1,), "b": (1,), "late": (2,)}
    parent = "gate = read('a')\nwrite('a', [x for x in gate])\nwrite('b', 1)"
    children = list(instruction_mutations(parent, bank, {parent}, random.Random(0), 20))
    assert "gate = read('b')\nwrite('a', [x for x in gate])\nwrite('b', 1)" in children
    assert "gate = read('late')\nwrite('a', [x for x in gate])\nwrite('b', 1)" not in children
    assert all(len(evolution.changed_lines(parent, child, bank)) == 1 for child in children)


def test_arc_partial_credit_uses_a_demonstration_and_requires_the_right_shape():
    from telepathy.tasks.arc.task import demonstration_fold, grade, prompt_input

    puzzle = {"train": [{"input": [[1]], "output": [[2]]},
                        {"input": [[3, 3]], "output": [[4, 4]]}],
              "test": [{"input": [[5]], "output": [[9]]}]}
    fold = demonstration_fold(puzzle)
    assert json.loads(prompt_input(fold)) == {
        "train": [{"input": [[1]], "input_size": [1, 1], "output": [[2]], "output_size": [1, 1]}],
        "test": [{"input": [[3, 3]], "input_size": [1, 2]}],
    }
    match = grade("[[[4,0]]]", fold, demonstration_credit=True)
    assert not match["passed"]
    assert match["demonstration_accuracy"] == 0.5
    row = dict(result=match, passed=False, write_lines=[1], error=None)
    assert evolution.fitness_components(row, [])["demonstration_accuracy"] == 0.5
    assert grade("[[[4]]]", fold, demonstration_credit=True)["demonstration_accuracy"] == 0
    assert "demonstration_accuracy" not in grade("[[[0]]]", puzzle)


def test_arc_test_predictions_are_saved_before_final_grading(tmp_path, monkeypatch):
    from telepathy.tasks.arc import evaluation, task

    puzzle = {"train": [{"input": [[1]], "output": [[2]]}, {"input": [[5]], "output": [[6]]}],
              "test": [{"input": [[3]], "output": [[4]]}]}
    saved = {"p": {"generations": [{"survivors": ["a"]}],
                   "individuals": {"a": {"active_writes": [1], "source": "write('f', 1)"}}}}
    grade = task.grade

    def checked_grade(reply, original):
        assert (tmp_path / "predictions-generation-0.json").exists()
        return grade(reply, original)

    def predict(model, problem, codes, bank, limit, batch, *, vectorized, measure_activations):
        assert problem["test"] == [{"input": [[3]]}]
        assert problem["train"] == puzzle["train"]
        assert codes == [None, "write('f', 1)"]
        assert vectorized and measure_activations
        return [{"proof": "[[[0]]]", "error": None},
                {"proof": "[[[4]]]", "error": None, "activation_coverage": {"changed_vector_pct": 50.0}}]

    monkeypatch.setattr(task, "SteeringProblem", lambda model, name, inputs, *args: inputs)
    monkeypatch.setattr(task, "grade", checked_grade)
    monkeypatch.setattr(evolution, "generate_rollouts", predict)
    cfg = {"prompts": {"prover": "{statement}"}, "reply_prefix": "", "proof_tokens": 32, "batch_size": 2}
    result = evaluation.evaluate_arc_test(None, {"p": puzzle}, saved, {"p": {}}, cfg, tmp_path, 0)
    assert (result["baseline_solved"], result["steered_solved"]) == (0, 1)
    data = json.loads((tmp_path / "predictions-generation-0.json").read_text())
    assert data["p"]["steered"]["activation_coverage"] == {"changed_vector_pct": 50.0}


def test_arc_with_one_survivor_requests_a_new_writer_program():
    result = dict(passed=False, output="[]", state="[]", route="", diagnostic="")
    row = dict(result=result, passed=False, error=None, write_lines=[1])
    problem = initial_problem("p", "puzzle", "features.npz", row)
    bank = {name: (1,) for name in "ab"}
    cfg = dict(task="arc", population=2, robustness=False,
               batch_size=2, program_tokens=80, temperature=0.55, mutations=0, crossovers=2)
    batches = iter([[("write('a', 0.5)", 8), ("no program", 2)],
                    [("write('b', -0.5)", 8), ("no program", 2)]])
    writer = SimpleNamespace(view=lambda *a, **k: SimpleNamespace(ids=[]),
                             tok=SimpleNamespace(encode=lambda *a, **k: []),
                             generate_batch=lambda *a: next(batches))
    advance(problem, bank, writer, lambda codes: [row] * len(codes), cfg, random.Random(0))
    generation = advance(problem, bank, writer, lambda codes: [row] * len(codes), cfg, random.Random(0))
    proposal, rejected = generation["proposals"]
    assert proposal["operator"] == rejected["operator"] == "construct"
    assert problem["individuals"][proposal["child"]]["source"] == "write('b', -0.5)"


@pytest.mark.parametrize("checkpoint_section", ["checkpoints", "pre_training"])
def test_config_drives_the_runner_and_flags_override_it(tmp_path, monkeypatch, checkpoint_section):
    statement = tmp_path / "test.lean"
    statement.write_text("theorem test : True := by\n")
    config = tmp_path / "ga.yaml"
    config.write_text(f"""
{checkpoint_section}:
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
    assert args.prover_adapter is None
    assert args.out.as_posix() == "runs/evolution"


def test_nested_task_settings_apply_lean_inputs_and_prompts(tmp_path):
    config = tmp_path / "ga.yaml"
    config.write_text("""tasks:
  lean:
    problem_selection:
      files: [custom.lean]
    prompts:
      prover: 'Prove this: {statement}'
  arc:
    problem_selection:
      files: [puzzle.json]
    prompts:
      prover: 'Solve this: {statement}'
""")
    pipeline, _, cfg = resolve_pipeline(config, {"task": "lean"})
    assert pipeline["theorem_selection"]["statement_files"] == ["custom.lean"]
    assert cfg["prompts"]["prover"] == "Prove this: {statement}"


def test_arc_cli_resolves_its_config_without_a_model(capsys):
    evolution.main(["--task", "arc", "--print-config"])
    config = capsys.readouterr().out
    assert "ARC-AGI puzzle" in config
    assert "runs/arc-cache" in config
    assert "runs/ft_lean" not in config
    assert "demonstration_contrasts" in config
    assert "program_tokens: 512" in config


def test_default_steering_uses_arc_without_importing_lean():
    script = """
import sys
from telepathy.finetune.evolution import main
main(['--print-config'])
assert not any(name.startswith('telepathy.tasks.lean') for name in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "demonstration_contrasts" in result.stdout


def test_default_arc_loads_labeled_puzzles_and_runs_the_curriculum(tmp_path, monkeypatch):
    from telepathy.tasks.arc import curriculum, curriculum_utils

    puzzle = {
        "train": [{"input": [[1]], "output": [[2]]}, {"input": [[3]], "output": [[4]]}],
        "test": [{"input": [[5]], "output": [[6]]}],
    }
    path = tmp_path / "puzzle.json"
    path.write_text(json.dumps(puzzle))
    calls = []

    def run(puzzles, fields, cfg, *, run_curriculum, profile):
        assert run_curriculum is curriculum.run_curriculum
        assert puzzles == {"puzzle": puzzle}
        assert cfg["staged_arc"] and cfg["grid_first"]
        assert fields["generations"] == 0
        calls.append(profile)

    monkeypatch.setattr(curriculum_utils, "run_puzzles", run)
    evolution.main(["--problem-file", str(path), "--generations", "0"])
    evolution.main(["--task", "arc", "--problem-file", str(path), "--generations", "0", "--profile"])
    assert calls == [False, True]


@pytest.mark.parametrize("flag", ["--arc-mode", "--arc-scope", "--arc-staged", "--baseline-only"])
def test_arc_no_longer_accepts_mode_flags(flag, capsys):
    with pytest.raises(SystemExit) as error:
        evolution.main(["--task", "arc", flag])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_bundled_config_opts_into_the_lean_prover():
    assert "trace_and_dashboard" not in load_yaml(DEFAULT_PIPELINE)
    pipeline, run_fields, cfg = resolve_pipeline(DEFAULT_PIPELINE, {})
    assert run_fields["prover_adapter"].as_posix() == "runs/ft_lean/step-250"
    assert run_fields["writer_adapter"] is None
    assert run_fields["out"].as_posix() == "runs/evolution-lean"
    assert "record_tokens" not in cfg
    assert cfg["robustness"] is False
    assert cfg["reasoning_diversity_weight"] == 1.0
    assert cfg["conditional_crossovers"] == 3
    assert pipeline["instruction_set"] == {"instruction_count": 6}
    assert pipeline["survivor_selection"]["random_state"] == 0
    assert "{statement}" in pipeline["prompts"]["prover"]
    assert "prompts" not in cfg  # The bundled wording matches existing traces.


def test_legacy_instruction_settings_resolve_to_the_current_names(tmp_path):
    config = tmp_path / "ga.yaml"
    config.write_text("program_seeding:\n  seed_count: 3\nsurvivor_selection:\n  seed: 7\n")
    pipeline, _, cfg = resolve_pipeline(config, {})
    assert pipeline["instruction_set"]["instruction_count"] == 3
    assert pipeline["survivor_selection"]["random_state"] == 7
    assert "program_seeding" not in pipeline
    assert "seed" not in pipeline["survivor_selection"]
    assert (cfg["seed_count"], cfg["seed"]) == (3, 7)


def test_prompt_overrides_reach_the_writer_and_prover(tmp_path):
    config = tmp_path / "ga.yaml"
    config.write_text("""prompts:
  prover: 'Prove this: {statement}'
  mutation: 'Make a targeted edit.'
  crossover: 'Combine both programs.'
""")
    _, _, cfg = resolve_pipeline(config, {})
    prompts = cfg["prompts"]
    messages = []

    def view(chat, **kwargs):
        messages.extend(chat)
        return SimpleNamespace(ids=[])

    prime = []
    tok = SimpleNamespace(encode=lambda text, **kwargs: prime.append(text) or [],
                          apply_chat_template=lambda chat, **kwargs: chat[0]["content"])
    writer = SimpleNamespace(view=view, tok=tok)
    statement = "theorem example : True := by"
    parent = dict(source="write('a', 1)", lean=dict(passed=False, proof="skip", diagnostic="unsolved"))
    evolution.prompt_ids(writer, statement, {"a": (1,)}, parent, prompts=prompts)
    evolution.prompt_ids(writer, statement, {"a": (1,)}, parent, parent, prompts=prompts)
    assert messages[0]["content"].endswith("Make a targeted edit.")
    assert "Features: a (layer 1)" in messages[0]["content"]
    assert "Program B:" in messages[1]["content"]
    assert messages[1]["content"].endswith("Combine both programs.")
    assert prime == [evolution.DIFF_PREFIX, "\x60\x60\x60python\n"]

    class CharacterTokenizer:
        apply_chat_template = staticmethod(tok.apply_chat_template)

        def __call__(self, text, **kwargs):
            return dict(input_ids=list(range(len(text))),
                        offset_mapping=[(i, i + 1) for i in range(len(text))])

    prover = SimpleNamespace(tok=CharacterTokenizer())
    problem = evolution.Problem(prover, "example", statement, prompt_template=prompts["prover"])
    assert problem.v.text == f"Prove this: {statement}\x60\x60\x60lean\n"
    assert problem.first == len("Prove this: ")


def test_config_rejects_unknown_prompt_placeholder(tmp_path):
    config = tmp_path / "ga.yaml"
    config.write_text("prompts:\n  prover: 'Prove {statement} with {typo}'\n")
    with pytest.raises(ValueError, match=r"prompts\.prover"):
        resolve_pipeline(config, {})


def test_config_rejects_unknown_settings(tmp_path, capsys):
    config = tmp_path / "ga.yaml"
    config.write_text("mutation:\n  mutatons: 4\n")
    with pytest.raises(SystemExit):
        evolution.main(["--config", str(config)])
    assert "mutation.mutatons" in capsys.readouterr().err


def test_every_read_and_write_pays_the_instruction_cost():
    from telepathy.finetune.evolution import instruction_cost, instruction_count

    gated = ("gate = [value > 0 for value in read('a@6')]\n"
             "write('b@6', [1.0 if flag else 0 for flag in gate])\n"
             "write('c@6', [0 if flag else 1.0 for flag in gate])")
    assert instruction_count(gated) == 3
    # A function body's writes count once, and each call counts 1.
    reused = "def f(x):\n    write('a@6', x)\n    write('b@6', x)\nf(1.0)\nf(2.0)"
    assert instruction_count(reused) == 4
    # A body that helps 3 other demos pays a quarter of its cost.
    assert instruction_count(reused, {"f": 3}) == 2.5
    assert instruction_cost({name: None for name in range(216)}) == pytest.approx(5.375, abs=1e-3)
