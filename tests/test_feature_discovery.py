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
