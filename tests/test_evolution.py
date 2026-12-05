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
    assert "grid_role_contrasts" in result.stdout
    assert "training_run" not in result.stdout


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
    _, _, default = resolve_pipeline(None, {"task": "arc", "arc_scope": "puzzle"})
    _, _, disabled = resolve_pipeline(None, {"task": "arc", "arc_scope": "puzzle", "try_unused_instructions": False})
    _, _, panel = resolve_pipeline(None, {"task": "arc"})
    assert default["try_unused_instructions"]
    assert not disabled.get("try_unused_instructions") and not panel.get("try_unused_instructions")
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
                  demonstration_accuracy=0.0, demonstration_logprob={"gain": 0.0})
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


def test_arc_grid_first_ranks_match_accuracy_and_then_likelihood(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("fitness_scoring:\n  grid_first: true\n")
    _, _, cfg = resolve_pipeline(config, {"task": "arc", "arc_scope": "puzzle", "statement_files": ["puzzle.json"]})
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
    from telepathy.tasks.arc import search, task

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
    result = search.evaluate_arc_test(None, {"p": puzzle}, saved, {"p": {}}, cfg, tmp_path, 0)
    assert (result["baseline_solved"], result["steered_solved"]) == (0, 1)
    data = json.loads((tmp_path / "predictions-generation-0.json").read_text())
    assert data["p"]["steered"]["activation_coverage"] == {"changed_vector_pct": 50.0}


def test_arc_random_instruction_control_requires_per_task_holdout():
    options = {"task": "arc", "arc_instruction_bank": "random"}
    with pytest.raises(ValueError, match="random instruction bank requires"):
        resolve_pipeline(None, options)
    _, _, cfg = resolve_pipeline(None, dict(options, arc_scope="puzzle"))
    assert cfg["arc_instruction_bank"] == "random"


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
    assert "grid_role_contrasts" in config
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
    assert "grid_role_contrasts" in result.stdout


def test_arc_baseline_hides_expected_outputs_and_checks_each_grid(tmp_path, monkeypatch, capsys):
    from telepathy.model import live
    from telepathy.tasks.arc.task import attempt, load_problem

    path = tmp_path / "puzzle.json"
    path.write_text(json.dumps({
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]], "output": [[4]]}, {"input": [[5]], "output": [[6]]}],
    }))
    problem = load_problem(path)

    def generate(messages, **kwargs):
        prompt = messages[0]["content"]
        assert prompt.startswith("Solve: ")
        assert json.loads(prompt.removeprefix("Solve: "))["test"] == [
            {"input": [[3]], "input_size": [1, 1]}, {"input": [[5]], "input_size": [1, 1]},
        ]
        assert kwargs["max_tokens"] == 4608
        return "[[[4]],[[6]]]"

    config = tmp_path / "arc.yaml"
    config.write_text(f"""checkpoints:
  model: {tmp_path}
tasks:
  arc:
    problem_selection:
      files: [{path}]
    prompts:
      prover: 'Solve: {{statement}}'
    solver_generation:
      tokens: 64
""")
    model = SimpleNamespace(freeze=lambda: None, eval=lambda: None)
    monkeypatch.setattr(live, "Live", lambda path, adapter: SimpleNamespace(model=model, generate=generate))
    evolution.main(["--task", "arc", "--baseline-only", "--config", str(config)])
    assert json.loads(capsys.readouterr().out)["puzzle"]["passed"]
    wrong = SimpleNamespace(generate=lambda *args, **kwargs: "[[[4]],[[0]]]")
    assert not attempt(wrong, problem, "{statement}", 64)["passed"]


@pytest.mark.parametrize("hold_out_demonstration, bank_kind", [(False, "extracted"), (True, "extracted"), (True, "random")])
def test_arc_steering_records_a_solved_puzzle_without_lean(tmp_path, monkeypatch, hold_out_demonstration, bank_kind):
    import sys
    from types import ModuleType

    from telepathy.eval.evolution_dashboard import snapshot
    from telepathy.finetune import rollout
    from telepathy.tasks.lean import proof_execution
    from telepathy.tasks.arc import adapter, features
    from telepathy.tasks.lean import features as lean_features
    from telepathy.model import live

    mlx = ModuleType("mlx")
    mlx.__path__ = []
    mx = ModuleType("mlx.core")
    mx.device_info = dict
    mx.default_device = lambda: "test"
    mx.random = SimpleNamespace(seed=lambda _: None)
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setattr(evolution, "version", lambda _: "test")

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            return dict(input_ids=self.encode(text), offset_mapping=[(i, i + 1) for i in range(len(text))])

        def encode(self, text, **kwargs):
            return list(map(ord, text))

    class FakeLive:
        model = SimpleNamespace(freeze=lambda: None, eval=lambda: None)
        tok = Tokenizer()

        def __init__(self, *args):
            pass

        def embed_text(self, state):
            return np.array([1, 0]) if "0" in state else np.array([0, 1])

        def view(self, messages, **kwargs):
            return SimpleNamespace(ids=self.tok.encode(self.tok.apply_chat_template(messages)))

        def generate_batch(self, prompts, *args, **kwargs):
            import re

            features = re.findall(r"(feature_\d+_\d+@\d+) \(layer", "".join(map(chr, prompts[0])))
            return [(f"write({name!r}, 0.5)", 10) for name in features[:len(prompts)]]

    monkeypatch.setattr(live, "Live", FakeLive)
    monkeypatch.setattr(proof_execution, "check_many", lambda *a, **k: pytest.fail("ARC must not invoke Lean"))
    monkeypatch.setattr(lean_features, "fit_directions", lambda *a, **k: pytest.fail("ARC must not invoke PCA"))

    def baseline(*args, stats, **kwargs):
        stats.update(token_ids=[1, 2], tokens=2)
        return '{"outputs":[[[0]]],"rule":"erase"}', []

    def gather(prover, ids, layers, slots):
        values = np.arange(len(slots), dtype=float)
        return {layer: np.column_stack((values, values % 2)) for layer in layers}, None

    exact_program = None

    def rollouts(prover, ids, codes, bank, first, limit, *, audits, **kwargs):
        nonlocal exact_program
        assert kwargs["measure_activations"]
        for audit in audits:
            audit["writes"] = [1]
            audit["activation_counts"] = {
                6: {"eligible_vectors": 2, "changed_vectors": 1, "eligible_values": 8, "changed_values": 2},
            }
        if hold_out_demonstration and '"test":[{"input":[[7]]' in "".join(map(chr, ids)):
            exact_program = exact_program or codes[0]
            return [(json.dumps({"outputs": [[[2 if source == exact_program else 0]]], "rule": "increment"}), [], {})
                    for source in codes]
        output = 8 if hold_out_demonstration else 2
        return [(json.dumps({"outputs": [[[output]]], "rule": "increment"}), [], {}) for _ in codes]

    def score_grid(prover, prompt, target, codes, bank, first, reply_from, batch, scales):
        assert hold_out_demonstration
        prompt = "".join(map(chr, prompt))
        assert '"input":[[7]]' in prompt
        assert '"input":[[1]]' not in prompt
        assert "".join(map(chr, target)) == "[[2]]"
        return [dict(logprob=-2.0 if source is None else [-2.25, -1.5][min(i, 1)],
                     write_lines=[1] if source else [], error=None) for i, source in enumerate(codes)]

    monkeypatch.setattr(rollout, "generate", baseline)
    monkeypatch.setattr(features, "gather", gather)
    monkeypatch.setattr(rollout, "generate_many", rollouts)
    monkeypatch.setattr(evolution, "score_target_tokens", score_grid)
    extraction_prompts = []
    discover = adapter.discover_grid_roles

    def record_extraction(prover, problem, layers, max_spans, **options):
        extraction_prompts.append(json.loads(problem.statement))
        assert ("control_rng" in options) == (bank_kind == "random")
        return discover(prover, problem, layers, max_spans, **options)

    monkeypatch.setattr(adapter, "discover_grid_roles", record_extraction)
    puzzle = tmp_path / "puzzle.json"
    train = [{"input": [[0]], "output": [[1]]}]
    if hold_out_demonstration:
        train.append({"input": [[7]], "output": [[2]]})
    puzzle.write_text(json.dumps({"train": train, "test": [{"input": [[1]], "output": [[8 if hold_out_demonstration else 2]]}]}))
    out = tmp_path / "out"
    argv = ["--task", "arc", "--arc-scope", "puzzle", "--problem-file", str(puzzle), "--model", str(tmp_path), "--out", str(out),
            "--cache-dir", str(tmp_path / "cache"), "--generations", "0", "--verify-workers", "0",
            "--arc-instruction-bank", bank_kind]
    if not hold_out_demonstration:
        config = tmp_path / "arc.yaml"
        config.write_text("fitness_scoring:\n  puzzle_metric: grid_matches\n")
        argv.extend(["--config", str(config)])
    evolution.main(argv)
    evolution.main(argv)
    trace = json.loads((out / "evolution.json").read_text())
    identity = trace["manifest"]["evaluator"]["evaluation"]
    assert ("random_instruction_seed" in identity) == (bank_kind == "random")
    assert extraction_prompts[0]["test"] == []
    assert [pair["input"] for pair in extraction_prompts[0]["train"]] == [[[0]]]
    assert [pair["output"] for pair in extraction_prompts[0]["train"]] == [[[1]]]
    data = snapshot(out / "evolution.json")
    assert data["panel"]["generations"][0]["newly_cracked"] == ["puzzle"]
    record = data["problems"][0]
    assert not record["baseline"]["passed"]
    query = [[7]] if hold_out_demonstration else [[1]]
    assert json.loads(record["statement"])["test"] == [{"input": query, "input_size": [1, 1]}]
    assert set(record["feature_labels"].values()) == {"Demonstration outputs vs paired inputs"}
    events = record["generations"][0]["proposals"]
    assert [event["operator"] for event in events[:8]] == ["construct"] * 8
    assert [event["operator"] for event in events[8:]] == ["instruction_trial"] * 4
    assert len(record["individuals"]) == 8
    entry = next(iter(record["individuals"].values()))
    assert entry["result"]["route"] == "increment"
    if hold_out_demonstration:
        winner = record["generations"][0]["survivors"][0]
        leader = record["individuals"][winner]
        assert entry["result"]["passed"]
        assert entry["fitness"] == -0.25
        assert leader["result"]["demonstration_accuracy"] == 0.0
        assert leader["components"] == {"target_logprob_gain": 0.5}
        assert leader["result"]["demonstration_logprob"] == {"mean": -1.5, "baseline": -2.0, "gain": 0.5}
        assert trace["test_evaluation"]["steered_solved"] == 1
        predictions = json.loads((out / "predictions-generation-0.json").read_text())
        assert predictions["puzzle"]["program"] == winner
        assert record["generations"][0]["diversity"]["new_programs"] == 8
        assert record["generations"][0]["diversity"]["new_distinct_grids"] == 2
    else:
        assert entry["components"]["state_novelty"] == 0.25
    assert entry["compiled_write_count"] == 1
    assert entry["activation_coverage"]["changed_vector_pct"] == 50.0
    assert entry["activation_coverage"]["changed_value_pct"] == 25.0
    assert entry["activation_coverage"]["layers"]["6"]["changed_vectors"] == 1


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
