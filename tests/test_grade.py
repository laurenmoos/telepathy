from telepathy.programs.grade import similarity

STATEMENT = "theorem t (a b : ℝ) (ha : 0 < a) (hab : a < b) : a ^ 2 < b ^ 2 := by"


def test_similarity():
    assert similarity(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert similarity([], ["a"]) == 0.0
    assert similarity(["a", "x", "c"], ["a", "c"]) == 0.8
