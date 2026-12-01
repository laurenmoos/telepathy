from telepathy.programs.grade import names, similarity, validity, grade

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


def test_validity():
    proof = "constructor\nlinarith\nnorm_num\nsimp"
    assert validity(True, [], proof) == 1.0
    assert validity(False, [2, 3], proof) == 0.5            # two of four lines ran before the error
    assert validity(False, [-1], proof) == 0.8               # every line ran, goals left open
    assert validity(False, [], "") == 0.0                    # no proof


def test_grade():
    assert grade(0.0, 1.0, 1.0, 0.0, 0.0) == 1.0              # valid, follows B
    assert grade(0.0, 1.0, 0.0, 1.0, 0.0) == 0.0              # valid, follows A
    assert grade(0.0, 0.5, 0.5, 0.5, 0.0) == 0.25
    assert grade(8.0, 0.0, 0.0, 0.0, 0.5) == 0.5              # first-tactic signal, clipped
