from telepathy.finetune import rl
from telepathy.programs import grade


def test_training_counts_each_reward_component_separately():
    rows = [
        dict(problem="a", code="first", passed=True, error=None, proof_changed=True, family=("rfl",), follows_target=True),
        dict(problem="a", code="again", passed=True, error=None, family=("rfl",), follows_target=False),
        dict(problem="a", code="bad", passed=False, error="failed", proof_changed=True, family=(), follows_target=False),
        dict(problem="b", code="target", passed=True, error=None, family=("simp",), follows_target=True),
    ]
    grade.portfolio_rewards(rows[:3], targeted=False)
    grade.portfolio_rewards(rows[3:], targeted=True)
    summarize = getattr(rl, "reward_metrics", None)
    assert summarize is not None
    result = summarize(rows)
    assert result["triggers"] == dict(proof_change=1, complete_proof=3, target_match=1, new_family=1)
    assert result["runtime_errors"] == 1
    assert result["zero_reward"] == 1


def test_one_proof_is_checked_once_per_theorem(monkeypatch):
    def check(items, lines):
        assert [key for key, _, _ in items] == ["1", "3"]
        return {"1": (True, "", []), "3": (False, "bad", [0])}

    monkeypatch.setattr(rl, "check_many", check)
    unique = getattr(rl, "check_unique", None)
    assert unique is not None
    assert unique([("1", "a", "rfl"), ("2", "a", "rfl"), ("3", "b", "rfl")]) == {
        "1": (True, "", []), "2": (True, "", []), "3": (False, "bad", [0])}
