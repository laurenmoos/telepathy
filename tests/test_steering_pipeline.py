from types import SimpleNamespace

from telepathy.finetune import verify


def test_failed_lean_process_cannot_pass_without_diagnostics(monkeypatch, tmp_path):
    monkeypatch.setattr(verify, "ROOT", str(tmp_path))
    monkeypatch.setattr(verify.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="tool failed"))
    assert verify.check_many([("p", "theorem t : True := by", "trivial")])["p"][0] is False


def test_successful_process_without_a_theorem_certificate_cannot_pass(monkeypatch):
    monkeypatch.setattr(verify.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""))
    assert not verify.check_many([("p", "theorem t : True := by", "trivial")])["p"][0]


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


def test_inert_program_cannot_receive_credit_for_plain_proof(monkeypatch):
    from telepathy.finetune import proof_execution
    pr = SimpleNamespace(name="p", ids=[1], first=0, prefix="")

    def generate(*args, stats, **kwargs):
        stats.update(tokens=3, applied=False)
        return "trivial", []

    monkeypatch.setattr(proof_execution, "generate", generate)
    assert proof_execution.run_proof(None, pr, {}, "x = 1", 10)["error"]
    assert proof_execution.run_proof(None, pr, {}, None, 10)["error"] is None


def test_family_ignores_comments_and_local_claim_names():
    from telepathy.finetune.proof_execution import family_of

    statement = "theorem t : True := by"
    a = "have firstClaim : True := by trivial\nexact firstClaim"
    b = "-- unrelated omega\nhave secondClaim : True := by trivial\nexact secondClaim"
    assert family_of(a, statement) == family_of(b, statement)
