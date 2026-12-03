from types import SimpleNamespace

from telepathy.finetune import rl


def test_behavior_reward_credits_changed_output_once_even_if_lean_rejects_it():
    rows = [
        dict(proof="simp -- comment", passed=False, error=None, family=()),
        dict(proof="rw [h]", passed=False, error=None, family=()),
        dict(proof="rw [h] -- again", passed=False, error=None, family=()),
        dict(proof="rfl", passed=True, error=None, family=("rfl",)),
        dict(proof="", passed=False, error=None, family=()),
        dict(proof="skip", passed=False, error="runtime error", family=()),
    ]
    for row in rows:
        row["problem"] = "t"
        row["milestones"] = 0  # Historical input must have no bearing on new rewards.
    rl.grade_against_baseline(rows, {"t": dict(proof="simp", passed=False)})
    assert [r["reward"] for r in rows] == [0.0, 0.05, 0.0, 1.55, 0.0, 0.0]


def test_single_rewarded_program_updates_after_duplicates_are_removed():
    rows = [dict(problem="t", reward=1.5)]
    rl.advantages(rows, {"t": None}, anchor_zero=True)
    assert rows[0]["advantage"] == 1.0


def test_retry_prompt_shows_failed_proof_and_lean_error():
    build = getattr(rl, "behavior_messages", None)
    assert build is not None
    pr = SimpleNamespace(messages=lambda table, prior: [{"role": "user", "content": "Base task"}])
    earlier = dict(code="write('simp@6', 1.0)", proof="simp", _verdict=(False, "unsolved goals", [-1]))
    messages = build(pr, {}, [], "seed code", dict(proof="omega", lean="solver failed"), [earlier], 0)
    text = messages[-1]["content"]
    assert all(part in text for part in ("seed code", "omega", "solver failed", "simp", "unsolved goals"))


def test_composition_controls_remove_one_write_at_a_time():
    from telepathy.finetune.compositions import program_variants

    first, second, joint = program_variants("simp@12", "rw@24", gated=True)
    assert joint == first + "\n" + second
    assert first.count("write(") == second.count("write(") == 1
    assert "read('simp@12')" in second
    assert "write('rw@24'" in second


def test_composition_credit_requires_improvement_over_the_controls():
    from telepathy.finetune.compositions import composition_reward

    def proof(text="", family=(), passed=False):
        return dict(proof=text, family=family, passed=passed, error=None)

    controls = [proof("simp"), proof("ring", ("ring",), passed=True)]
    assert composition_reward(proof("ring -- same", ("ring",), passed=True), controls) == (0, 0, 0)
    assert composition_reward(proof("rw", ("rw",), passed=True), controls) == (0.05, 0, 0.5)
    assert composition_reward(proof("rw"), controls) == (0.05, 0, 0)
    assert composition_reward(proof("rw"), controls, {("rw",)}) == (0, 0, 0)
    assert composition_reward(proof("rw", ("rw",), passed=True), [proof("simp")]) == (0.05, 1, 0.5)


def test_growth_adds_then_can_revise_a_grounded_program():
    from telepathy.finetune.growth import Write, legal_edits, render

    state = (Write("simp@12"),)
    table = {name: (layer,) for name, layer in (("simp@12", 12), ("rw@18", 18), ("ring_nf@24", 24))}
    edits = legal_edits(state, table, "rw [h]", min_writes=2)
    assert edits
    assert all(len(candidate) == 2 for _, candidate in edits)
    assert any("read('simp@12')" in render(candidate) for _, candidate in edits)
    extended = next(candidate for _, candidate in edits if candidate[-1].name == "rw@18")
    revisions = legal_edits(extended, table, "ring_nf", min_writes=2)
    assert any(candidate == extended for _, candidate in revisions)
    assert any(len(candidate) == 3 for _, candidate in revisions)
    assert any(candidate is not None and len(candidate) == 2 and candidate != extended
               for _, candidate in revisions)


def test_growth_penalizes_noop_writes_without_penalizing_stop_or_a_changed_proof():
    from telepathy.finetune.growth import Write, noop_edits, redundant_writes

    parent = dict(proof="exact h", passed=True, error=None, write_lines=[1])
    before = (Write("exact@12"),)
    after = before + (Write("rw@24"),)
    inactive = dict(parent, proof="assumption")
    unchanged = dict(parent, write_lines=[1, 2])
    changed = dict(unchanged, proof="assumption")
    assert noop_edits(before, after, parent, inactive) == 1
    assert noop_edits(before, after, parent, unchanged) == 1
    assert noop_edits(before, after, parent, dict(unchanged, proof="exact h -- comment")) == 1
    assert noop_edits(before, after, parent, changed) == 0
    assert noop_edits(before, before, parent, parent) == 0
    assert redundant_writes(unchanged, [changed, parent]) == [2]


def test_evaluation_ungates_writes_without_changing_strength_or_name():
    from telepathy.eval.growth import gate_variants
    from telepathy.finetune.growth import Write, render

    base = Write("simp@12", 1.0)
    first = Write("rw@24", 1.5, "simp@12")
    second = Write("ring_nf@24", 0.5, "simp@12")
    variants = gate_variants(render((base, first, second)))
    assert variants["ungate_line_2"] == render((base, Write("rw@24", 1.5), second))
    assert variants["ungate_all"] == render((base, Write("rw@24", 1.5), Write("ring_nf@24", 0.5)))


def test_gate_replay_recovers_the_original_gpu_lanes():
    from telepathy.eval.growth import original_wave

    def turn(*codes):
        return dict(trials=[dict(result=dict(code=code)) for code in codes])

    case = dict(starter=dict(code="a"), final=dict(code="win"),
                rounds=[turn("a", "b", "b"), turn("b", "new", "win", "extra")])
    assert original_wave(case) == (["new", "win", "extra"], 1)


def test_prompt_shortlist_keeps_a_readable_early_layer_and_distinct_instructions():
    import numpy as np
    from telepathy.instructions.episode import shortlist

    table = {f"{word}@{layer}": (layer, np.array([1.0]), 0.0, 1.0) for
             word, layer in (("simp", 6), ("simp", 24), ("rw", 24), ("ring_nf", 24), ("linarith", 12),
                             ("at", 24), ("h1", 12))}
    scores = {"simp@6": -0.5, "simp@24": 5.0, "rw@24": 4.0, "ring_nf@24": 3.0, "linarith@12": 1.0,
              "at@24": 9.0, "h1@12": 10.0}
    picked = shortlist(table, scores, {}, 3)
    assert picked[0] in {"simp@6", "linarith@12"}
    assert len({name.split("@")[0] for name in picked}) == len(picked) == 3
    assert "rw@24" in picked
    assert not ({"at@24", "h1@12"} & set(picked))


def test_episode_tool_chat_contains_a_structured_call_and_real_result():
    from telepathy.instructions.episode import tool_messages

    messages = tool_messages("Lean task", 6, [{"name": "simp@12", "activation": 1.25}])
    call, result = messages[-2:]
    assert call["tool_calls"][0]["function"] == {"name": "select_instructions", "arguments": {"budget": 6}}
    assert result["role"] == "tool" and "simp@12" in result["content"]


def test_activation_features_are_fit_without_tactic_labels():
    import numpy as np
    from telepathy.instructions.features import fit_directions

    samples = np.array([[3, 0, 2], [-3, 0, 2], [0, 1, 2], [0, -1, 2]], dtype=np.float32)
    features = fit_directions(samples, 12, 2)
    assert list(features) == ["feature_12_00@12", "feature_12_01@12"]
    directions = np.stack([entry[1] for entry in features.values()])
    np.testing.assert_allclose(directions @ directions.T, np.eye(2), atol=1e-5)
    assert all(entry[3] > 0 for entry in features.values())


def test_theorem_features_use_the_exact_prompt_and_its_own_attempt(monkeypatch):
    import numpy as np
    from telepathy.instructions import features

    def gather(prover, ids, layers, slots):
        assert ids == [1, 2, 3, 7, 8]
        assert slots == [1, 2, 3, 4]
        return {layer: np.eye(len(slots), dtype=np.float32) for layer in layers}, None

    monkeypatch.setattr(features, "gather", gather)
    problem = SimpleNamespace(name="theorem", ids=[1, 2, 3], first=1)
    table, scores = features.discover_theorem(object(), problem, [7, 8], [6, 12], 2)
    assert len(table) == len(scores) == 4
    assert all(np.isfinite(value) for value in scores.values())


def test_archive_keeps_an_alternative_and_credits_the_earlier_edit():
    from telepathy.finetune.archive import frontier, training_items
    from telepathy.finetune.growth import Write

    root = (Write("feature_06_00@6"),)
    left = root + (Write("feature_12_00@12"),)
    right = root + (Write("feature_24_00@24"),)
    final = right + (Write("feature_18_00@18"),)
    pending = dict(passed=False, family=(), proof="intro", error=None)
    nodes = {root: pending, left: dict(pending, proof="exact h", passed=True), right: pending}
    assert frontier(nodes, {root}, 2) == [left, right]
    groups = [(root, [4], [1, 2, 3], [(1, left, 0.0), (2, right, 0.0)]),
              (right, [5], [1, 2], [(1, final, 1.0)])]
    examples, _ = training_items(groups)
    assert examples[-1][2][1] > 0 > examples[-1][2][0]
    assert examples[-1][2][2] == 0


def test_checked_replay_keeps_only_groups_with_positive_and_negative_examples():
    from telepathy.finetune.replay_archive import comparisons

    root = dict(code="root", proof="old proof", lean="unsolved goals")
    def trial(code, reward, dense=0):
        return dict(edit=code, rewards=[dense, reward, 0], result=dict(code=code, error=None))

    record = dict(problem="t", statement="theorem t", instruction_tool=[], starter=root, rounds=[
        dict(parent="root", trials=[trial("no-op", 0), trial("old milestone", 0, dense=0.25)]),
        dict(parent="root", trials=[trial("bad edit", 0), trial("useful edit", 1)]),
    ])
    rows = comparisons([("episode", record)])
    assert len(rows) == 1
    assert rows[0]["edits"] == ["bad edit", "useful edit"]
    assert rows[0]["good"] == [1]


def test_output_displacement_grades_magnitude_and_ignores_comments():
    from telepathy.finetune.archive import output_displacement
    from telepathy.programs.grade import proof_key

    parent = proof_key(dict(proof="rw [h] at h2"))
    nearby = ("rw", "[h]", "at", "h3")
    distinct = ("exact", "dvd_refl", "a")
    assert output_displacement(parent, proof_key(dict(proof="rw [h] at h2 -- same proof"))) == 0
    assert 0 < output_displacement(parent, nearby) < output_displacement(parent, distinct) == 1
    assert output_displacement(parent, ()) == 0


def test_robust_diversity_requires_two_reproduced_proof_families():
    from telepathy.finetune.archive import robust_families
    from telepathy.finetune.growth import Write

    left, right = (Write("left"),), (Write("right"),)
    archive = {("left family",): left, ("right family",): right}

    def execute(programs):
        return {program: dict(passed=program[0].name == "left", family=("left family",)) for program in programs}

    winners, count = robust_families(archive, execute)
    assert winners == {left}
    assert count == 4
    assert robust_families({("left family",): left}, None) == (set(), 0)
