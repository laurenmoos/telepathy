from telepathy.finetune.verify import check_many


def test_batch_verdicts_are_per_theorem():
    s = "theorem t1 : 71 % 3 = 2 := by"
    got = check_many([("good", s, "norm_num"), ("typo", s, "norm_nm"), ("sorry", s, "sorry")])
    assert got["good"][0] is True
    assert got["typo"][0] is False and "unknown tactic" in got["typo"][1]
    assert got["sorry"][0] is False


def test_same_theorem_name_twice_is_fine():
    s = "theorem t1 : 1 + 1 = 2 := by"
    got = check_many([("a", s, "rfl"), ("b", s, "norm_num")])
    assert got["a"][0] and got["b"][0]


def test_unknown_lemma_fails_and_others_pass():
    s = "theorem t1 (x : ℝ) (h : x = 2) : x + 1 = 3 := by"
    got = check_many([("ok", s, "subst h\nnorm_num"), ("bad", s, "linarith [foo_bar_baz]")])
    assert got["ok"][0] is True
    assert got["bad"][0] is False


def test_error_lines_point_into_the_proof():
    s = "theorem t2 (x : ℝ) (h : x = 2) : x + 1 = 3 := by"
    got = check_many([("extra", s, "subst h\nnorm_num\nnorm_num"), ("open", s, "subst h")], lines=True)
    assert got["extra"][0] is False and got["extra"][2] == [2]
    assert got["open"][0] is False and all(l < 1 for l in got["open"][2])


def test_unused_simp_arguments_do_not_make_distinct_proof_families():
    from types import SimpleNamespace

    from telepathy.finetune.rl import lean_and_grade

    pre = "theorem t (a : ℤ) : a ∣ a := by"
    problem = SimpleNamespace(thm=pre, names={"A": [], "B": []}, B="")
    proofs = ["simp", "simp [div_self]", "simp [\n  div_self, dvd_zero]", "simp only [dvd_refl]"]
    rows = [dict(problem="t", proof=proof, error=None) for proof in proofs]
    lean_and_grade(rows, {"t": problem})
    assert all(row["passed"] for row in rows)
    assert len({row["family"] for row in rows[:3]}) == 1
    assert "name:dvd_refl" in rows[3]["family"]
    assert sum(row["reward_components"]["new_family"] > 0 for row in rows[:3]) == 1
