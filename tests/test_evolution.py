import json
import random
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from telepathy.finetune import evolution
from telepathy.finetune.evolution import advance, initial_problem, schedule
from telepathy.finetune.evolution_config import DEFAULT_PIPELINE, load_yaml, resolve_pipeline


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
