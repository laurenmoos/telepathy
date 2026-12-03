from types import SimpleNamespace

def test_composition_credit_requires_improvement_over_the_controls():
    from telepathy.finetune.rollout import composition_reward

    def proof(text="", family=(), passed=False):
        return dict(proof=text, family=family, passed=passed, error=None)

    controls = [proof("simp"), proof("ring", ("ring",), passed=True)]
    assert composition_reward(proof("ring -- same", ("ring",), passed=True), controls) == (0, 0, 0)
    assert composition_reward(proof("rw", ("rw",), passed=True), controls) == (0.05, 0, 0.5)
    assert composition_reward(proof("rw"), controls) == (0.05, 0, 0)
    assert composition_reward(proof("rw"), controls, {("rw",)}) == (0, 0, 0)
    assert composition_reward(proof("rw", ("rw",), passed=True), [proof("simp")]) == (0.05, 1, 0.5)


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


def test_output_displacement_grades_magnitude_and_ignores_comments():
    from telepathy.finetune.archive import output_displacement
    from telepathy.programs.grade import proof_key

    parent = proof_key(dict(proof="rw [h] at h2"))
    nearby = ("rw", "[h]", "at", "h3")
    distinct = ("exact", "dvd_refl", "a")
    assert output_displacement(parent, proof_key(dict(proof="rw [h] at h2 -- same proof"))) == 0
    assert 0 < output_displacement(parent, nearby) < output_displacement(parent, distinct) == 1
    assert output_displacement(parent, ()) == 0
