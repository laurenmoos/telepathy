from types import SimpleNamespace

from telepathy.finetune.rl import advantages, relabel


def test_advantages_per_group_and_ungraded_left_out():
    rows = [dict(problem="p", reward=1.0), dict(problem="p", reward=3.0), dict(problem="p", reward=None),
            dict(problem="q", reward=2.0), dict(problem="q", reward=2.0)]
    advantages(rows, {"p": None, "q": None})
    assert [r.get("advantage") for r in rows] == [-1.0, 1.0, None, 0.0, 0.0]


def test_relabel_keeps_passing_proofs_unlike_a_and_b():
    pr = SimpleNamespace(thm="theorem t : True := by", A="trivial")
    row = lambda **k: dict(dict(problem="p", passed=True, error=None, sim_b=0.2, sim_a=0.1, proof="simp", reply="r"), **k)
    rows = [row(), row(passed=False), row(sim_b=0.9), row(proof="trivial", sim_a=0.0)]
    got = relabel(rows, {"p": pr}, 0.8, step=3)
    assert [(x["C"], x["A"], x["step"]) for x in got] == [("simp", "trivial", 3)]
