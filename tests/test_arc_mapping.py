from types import SimpleNamespace


def test_a_baseline_and_last_wave_keep_the_full_batch(monkeypatch):
    from telepathy.finetune.rollout import generate_rollouts

    waves = []

    def mocked(prover, ids, codes, bank, first, limit, **kwargs):
        assert kwargs["fixed_batch"]
        waves.append(codes)
        return [("grid", [], {}) for _ in codes]

    monkeypatch.setattr("telepathy.finetune.rollout.generate_many", mocked)
    problem = SimpleNamespace(name="demo", ids=[1], first=0, prefix="", parse_reply=lambda text: text)
    baseline = generate_rollouts(None, problem, [None], {}, 128, 3, fixed_batch=True)
    candidates = generate_rollouts(None, problem, ["a", "b", "c", "d"], {}, 128, 3, fixed_batch=True)
    assert waves == [[None, None, None], ["a", "b", "c"], ["d", None, None]]
    assert len(baseline) == 1 and len(candidates) == 4
