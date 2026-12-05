from types import SimpleNamespace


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


def test_span_features_use_one_prompt_pass_and_preserve_labels(monkeypatch, tmp_path):
    import numpy as np
    from telepathy.instructions import features
    from telepathy.instructions.table import load_table, save_table

    statement = "theorem t (h : k ∣ n) : k ∣ n ^ 2 := by"
    prompt = "prompt\n" + statement + "\n"
    first = prompt.index(statement)
    problem = SimpleNamespace(
        name="t", thm=statement, first=first, ids=list(range(len(prompt))),
        v=SimpleNamespace(text=prompt, offsets=[(i, i + 1) for i in range(len(prompt))]),
    )
    goal = statement.index("k ∣ n ^ 2")
    binder = statement.index("(h")
    monkeypatch.setattr(features, "statement_spans", lambda _: [
        ("Goal", goal, goal + len("k ∣ n ^ 2")),
        ("Binder", binder, binder + len("(h : k ∣ n)")),
        ("Extra", 0, len("theorem")),
    ])
    calls = []

    def gather(prover, ids, layers, slots):
        assert ids == problem.ids
        assert layers == [6, 12]
        assert slots[0] == first
        assert slots[-1] == first + goal + len("k ∣ n ^ 2") - 1
        calls.append(slots)
        return {layer: np.eye(len(slots), dtype=np.float32) for layer in layers}, None

    monkeypatch.setattr(features, "gather", gather)
    table, labels = features.discover_spans(object(), problem, [6, 12], 2)
    assert len(calls) == 1
    assert list(table) == ["feature_06_00@6", "feature_12_00@12", "feature_06_01@6", "feature_12_01@12"]
    assert labels["feature_06_00@6"] == "Goal: k ∣ n ^ 2"
    assert labels["feature_06_01@6"] == "Binder: (h : k ∣ n)"
    goal_vector = table["feature_06_00@6"][1]
    assert goal_vector[goal] > 0 > goal_vector[0]

    path = tmp_path / "features.npz"
    save_table(table, path, labels=labels)
    restored, restored_labels = load_table(path, with_labels=True)
    assert restored_labels == labels
    assert list(restored) == list(table)
    np.testing.assert_array_equal(restored["feature_06_00@6"][1], goal_vector)

    def gather_with_degenerate_goal(prover, ids, layers, slots):
        states, logits = gather(prover, ids, layers, slots)
        states[12][:] = 0
        states[12][0, 0] = -1
        states[12][binder, 0] = 1
        return states, logits

    monkeypatch.setattr(features, "gather", gather_with_degenerate_goal)
    _, labels = features.discover_spans(object(), problem, [6, 12], 2)
    assert "feature_12_00@12" not in labels
    assert labels["feature_12_01@12"] == "Binder: (h : k ∣ n)"
    assert all("Extra" not in label for label in labels.values())


def test_arc_contrasts_use_prompt_roles_without_test_answers(monkeypatch):
    import numpy as np
    from telepathy.instructions import features
    from telepathy.tasks.arc.task import prompt_input

    puzzle = {"train": [{"input": [[1]], "output": [[2]]}],
              "test": [{"input": [[3]], "output": [[9]]}]}
    statement = prompt_input(puzzle)
    text = "Puzzle: " + statement + "\nAnswer:"
    first = text.index(statement)
    problem = SimpleNamespace(name="arc", statement=statement, first=first, ids=list(range(len(text))),
                              v=SimpleNamespace(text=text, offsets=[(i, i + 1) for i in range(len(text))]))
    grids = [(text.index(f"[[{color}]]"), np.eye(3)[color - 1]) for color in (1, 2, 3)]
    calls = []

    def gather(prover, ids, layers, slots):
        assert ids == problem.ids
        assert slots == [i for start, _ in grids for i in range(start, start + 5)]
        calls.append(slots)
        hidden = np.array([vector for _, vector in grids for _ in range(5)])
        return {layer: hidden for layer in layers}, None

    monkeypatch.setattr(features, "gather", gather)
    table, labels = features.discover_grid_roles(object(), problem, [6], 4)
    assert len(calls) == 1
    assert list(labels.values()) == ["Demonstration outputs vs paired inputs", "Test inputs vs demonstration inputs"]
    directions = np.stack([entry[1] for entry in table.values()])
    np.testing.assert_allclose(directions, np.array([[-1, 1, 0], [-1, 0, 1]]) / np.sqrt(2))
    changed_answer = {**puzzle, "test": [{"input": [[3]], "output": [[8]]}]}
    assert prompt_input(changed_answer) == statement


def test_arc_random_instruction_control_matches_layout_and_recalibrates(monkeypatch):
    import numpy as np
    from telepathy.instructions import features

    hidden = np.array([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.], [0., 0., 4.]])

    def samples(*args):
        for layer in (6, 12):
            yield layer, hidden, [("Usable", np.array([1., 0., 0.])), ("Degenerate", np.zeros(3))]

    monkeypatch.setattr(features, "grid_role_samples", samples)
    real, labels = features.discover_grid_roles(None, None, [6, 12], 2)
    control, control_labels = features.discover_grid_roles(
        None, None, [6, 12], 2, control_rng=np.random.default_rng(9))
    repeat, _ = features.discover_grid_roles(None, None, [6, 12], 2, control_rng=np.random.default_rng(9))
    assert list(real) == list(control)
    assert labels == control_labels
    for name, (layer, direction, center, spread) in control.items():
        assert layer == real[name][0]
        assert not np.allclose(direction, real[name][1])
        np.testing.assert_array_equal(direction, repeat[name][1])
        np.testing.assert_allclose(np.linalg.norm(direction), 1.0)
        np.testing.assert_allclose([center, spread], [(hidden @ direction).mean(), (hidden @ direction).std()])


def test_arc_panel_pools_original_contrasts_with_equal_puzzle_weights(monkeypatch):
    import numpy as np
    from telepathy.instructions import features

    calls = []

    def samples(prover, problem, layers, max_spans):
        calls.append(problem)
        if problem == "a":
            yield 6, np.array([[0., 0.], [2., 0.]]), [("Shared role", np.array([2., 0.]))]
        else:
            yield 6, np.array([[0., 0.], [0., 4.]] * 10), [("Shared role", np.array([0., 4.]))]

    monkeypatch.setattr(features, "grid_role_samples", samples)
    bank, labels = features.discover_grid_role_panel(None, ["a", "b"], [6], 1)
    assert calls == ["a", "b"]
    layer, direction, center, spread = bank["feature_06_00@6"]
    assert layer == 6
    np.testing.assert_allclose(direction, [1 / np.sqrt(5), 2 / np.sqrt(5)])
    np.testing.assert_allclose(center, np.sqrt(5) / 2)
    assert spread > 0
    assert labels == {"feature_06_00@6": "Shared role"}
