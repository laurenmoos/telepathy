from types import SimpleNamespace


def test_pilot_batches_variants_and_checks_duplicate_proofs_once(monkeypatch):
    from telepathy.eval import composition

    problem = SimpleNamespace(name="t", thm="theorem t : True := by", ids=[1], first=0, prefix="")
    monkeypatch.setattr(composition, "Problem", lambda *args: problem)
    outputs = [
        ("trivial", [], {"tokens": 2, "applied": False}),
        ("trivial", [], {"tokens": 2, "applied": True}),
        ("exact True.intro", [], {"tokens": 3, "applied": True}),
        ("simp", [], {"tokens": 1, "applied": True}),
    ]
    calls = []

    def generate(prover, ids, codes, table, first, limit, **kwargs):
        calls.append(codes)
        assert sorted(table) == ["rfl@6", "simp@24"]
        return outputs

    def check(items):
        assert [item[2] for item in items] == ["trivial", "exact True.intro", "simp"]
        return {key: (True, "") for key, _, _ in items}

    monkeypatch.setattr(composition, "generate_many", generate)
    monkeypatch.setattr(composition, "check_many", check)
    entry = ("t", problem.thm, "trivial", "simp")
    result = composition.run_case(None, entry, ("rfl@6", "simp@24"),
                                  {"rfl@6": None, "simp@24": None, "unused@12": None}, 16)
    assert len(calls) == 1
    assert calls[0][0] is None
    assert calls[0][3] == calls[0][1] + "\n" + calls[0][2]
    summary = composition.summarize([result])
    assert summary["attempts"] == 4
    assert summary["lean_checks"] == 3
    assert summary["joint_only_solved"] == 0
    assert summary["joint_new_family"] == 1
