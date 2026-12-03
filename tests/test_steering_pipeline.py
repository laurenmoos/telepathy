from types import SimpleNamespace

from telepathy.finetune import verify
from telepathy.programs import grade


def test_failed_lean_process_cannot_pass_without_diagnostics(monkeypatch, tmp_path):
    monkeypatch.setattr(verify, "ROOT", str(tmp_path))
    monkeypatch.setattr(verify.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="tool failed"))
    assert verify.check_many([("p", "theorem t : True := by", "trivial")])["p"][0] is False


def test_successful_process_without_a_theorem_certificate_cannot_pass(monkeypatch):
    monkeypatch.setattr(verify.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""))
    assert not verify.check_many([("p", "theorem t : True := by", "trivial")])["p"][0]


def test_verified_reward_beats_output_change_and_only_one_duplicate_gets_bonus():
    reward = getattr(grade, "portfolio_rewards", None)
    assert reward is not None
    rows = [
        dict(passed=False, error=None, proof_changed=True, family=()),
        dict(passed=True, error=None, family=("rfl",)),
        dict(passed=True, error=None, family=("rfl",)),
        dict(passed=True, error=None, family=("simp",)),
    ]
    reward(rows, targeted=False)
    assert [r["reward"] for r in rows] == [0.05, 1.5, 1.0, 1.5]


def test_budget_charges_program_tokens_and_failed_attempts():
    from telepathy.eval import steering
    seen = []

    def attempt(limit, previous):
        seen.append((limit, len(previous)))
        return dict(tokens=4, passed=len(previous) > 0, family=("rfl",), error=None)

    report = steering.evaluate_budget(attempt, tokens=10, checks=3, min_tokens=4)
    assert seen == [(10, 0), (6, 1)]
    assert (report["tokens"], report["attempts"], report["families"]) == (8, 2, 1)


def test_aliases_cannot_cross_instruction_and_rollout_splits():
    from telepathy.programs import tokens
    split = getattr(tokens, "split_pairs", None)
    assert split is not None
    items = [
        ("a", "theorem a : True := by", ["trivial"]),
        ("renamed", "theorem renamed : True := by", ["trivial"]),
        ("b", "theorem b : False → True := by", ["trivial"]),
        ("c", "theorem c : 1 = 1 := by", ["rfl"]),
    ]
    construction, training = split(items, 1)
    assert [row[0] for row in construction] == ["a"]
    assert [row[0] for row in training] == ["b", "c"]


def test_audit_distinguishes_unobserved_and_redundant_code():
    from telepathy.eval import steering
    audit = getattr(steering, "audit_program", None)
    assert audit is not None
    code = 'if False:\n    write("b@2", 3)\nwrite("a@1", 1)'

    def probe(program, trace=None):
        if trace is not None:
            trace.update(lines={1, 3}, writes={3})
        return dict(passed=True, error=None, family=("rfl",))

    findings = audit(code, probe, 10)
    assert ["branch", 2] in findings["unobserved"]
    assert ["write", 3] in findings["redundant"]


def test_inert_program_cannot_receive_credit_for_plain_proof(monkeypatch):
    from telepathy.finetune import rl
    pr = SimpleNamespace(name="p", ids=[1], first=0, prefix="")

    def generate(*args, stats, **kwargs):
        stats.update(tokens=3, applied=False)
        return "trivial", []

    monkeypatch.setattr(rl, "generate", generate)
    assert rl.run_proof(None, pr, {}, "x = 1", 10)["error"]
    assert rl.run_proof(None, pr, {}, None, 10)["error"] is None


def test_family_ignores_comments_and_local_claim_names():
    from telepathy.finetune.rl import family_of

    statement = "theorem t : True := by"
    a = "have firstClaim : True := by trivial\nexact firstClaim"
    b = "-- unrelated omega\nhave secondClaim : True := by trivial\nexact secondClaim"
    assert family_of(a, statement) == family_of(b, statement)
