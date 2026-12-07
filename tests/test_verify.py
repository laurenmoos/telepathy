import os
import shutil

import pytest

from telepathy.tasks.lean.judge import ROOT
from telepathy.tasks.lean.verify import check_many

pytestmark = [
    pytest.mark.lean,
    pytest.mark.skipif(not shutil.which("lake") or not os.path.isdir(ROOT),
                       reason="needs lake on PATH and the miniF2F Lean project"),
]


def test_batch_verdicts_are_per_theorem():
    s = "theorem t1 : 71 % 3 = 2 := by"
    got = check_many([("good", s, "norm_num"), ("typo", s, "norm_nm"), ("sorry", s, "sorry")])
    assert got["good"][0] is True
    assert got["typo"][0] is False and "unknown tactic" in got["typo"][1]
    assert got["sorry"][0] is False


def test_unused_simp_arguments_do_not_make_distinct_proof_families():
    from types import SimpleNamespace

    from telepathy.tasks.lean.proof_execution import lean_and_grade

    pre = "theorem t (a : ℤ) : a ∣ a := by"
    problem = SimpleNamespace(thm=pre)
    proofs = ["simp", "simp [div_self]", "simp [\n  div_self, dvd_zero]", "simp only [dvd_refl]"]
    rows = [dict(problem="t", proof=proof, error=None) for proof in proofs]
    lean_and_grade(rows, {"t": problem})
    assert all(row["passed"] for row in rows)
    assert len({row["family"] for row in rows[:3]}) == 1
    assert "name:dvd_refl" in rows[3]["family"]
