from telepathy.programs.grade import names, similarity

STATEMENT = "theorem t (a b : ℝ) (ha : 0 < a) (hab : a < b) : a ^ 2 < b ^ 2 := by"


def test_names_keep_tactics_and_lemmas():
    proof = "have h1 : 0 ≤ (a - b) ^ 2 := sq_nonneg (a - b)\nnlinarith [h1, ha, hab, mul_pos ha ha]"
    assert [n for n, _, _ in names(proof, STATEMENT)] == ["have", "sq_nonneg", "nlinarith", "mul_pos"]


def test_names_drop_syntax_and_dotted_kept():
    proof = "simp only [Nat.add_comm] at h ⊢\nexact this"
    assert [n for n, _, _ in names(proof)] == ["simp", "Nat.add_comm", "exact"]


def test_similarity():
    assert similarity(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert similarity([], ["a"]) == 0.0
    assert similarity(["a", "x", "c"], ["a", "c"]) == 0.8
