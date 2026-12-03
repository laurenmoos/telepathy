def test_gate_compares_against_an_equal_scope_write():
    from telepathy.eval.composition_followup import followup_programs

    reply, gated = followup_programs("intro@6", "simp@24", 2.0)
    assert reply.splitlines()[0] == gated.splitlines()[0]
    env = dict(in_reply=[False, True, True], read=lambda name: [-1.0, -1.0, 1.0])
    for code, expected in ((reply, [0.0, 2.0, 2.0]), (gated, [0.0, 0.0, 2.0])):
        writes = []
        exec(code, dict(env, write=lambda name, value: writes.append((name, value))))
        assert writes == [("intro@6", 2.0), ("simp@24", expected)]


def test_batch_reuses_controls_and_keeps_identical_text_for_different_theorems(monkeypatch):
    from telepathy.eval import composition_followup

    cases = [
        dict(problem=name, statement=f"theorem {name} : True := by",
             controls={"plain": dict(proof="trivial", error=None, passed=True, lean="")},
             arms={"reply_only": dict(proof="trivial", error=None), "gated": dict(proof="simp", error=None)})
        for name in ("a", "b")
    ]

    def check(items):
        assert [item[1:] for item in items] == [
            ("theorem a : True := by", "simp"), ("theorem b : True := by", "simp")]
        return {"0": (True, ""), "1": (False, "failed")}

    monkeypatch.setattr(composition_followup, "check_many", check)
    assert composition_followup.verify_variants(cases) == 2
    assert all(case["arms"]["reply_only"]["passed"] for case in cases)
    assert [case["arms"]["gated"]["passed"] for case in cases] == [True, False]
